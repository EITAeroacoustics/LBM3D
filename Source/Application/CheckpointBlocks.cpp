#include "CheckpointBlocks.H"
#include "NativeCheckpoint.H"
#include <algorithm>
#include <utility>
#include <span>
#include <OddBoundaryLinks.H>
#include <limits>
#include <optional>
#include <ArrayCapacity.H>
#include <BlockArchive.H>
#include <LBM3D.H>
#include <AMReX_Print.H>
#include <AMReX_BLProfiler.H>
#include <cmath>
#include <cstring>
#include <string_view>

namespace lbm3d::checkpoint_blocks {
namespace {
// On odd completed steps an incoming population at a physical boundary
// may have no valid slot in its owning FAB. In particular x extrapolation
// precedes fine-to-coarse restriction. Replaying it with the restricted
// donor would change the trajectory. Preserve only these off-box links.
struct Segment {
  amrex::Box box;
  int component;
  amrex::Long offset;
};
// Archive sizing needs only the population count. Materialize segments
// solely when packing or restoring the payload, in the same traversal order.
amrex::Long BoundaryCount(amrex::Box const& box, amrex::Geometry const& geom,
                          int step, std::vector<Segment>* segments = nullptr,
                          std::size_t* segment_count = nullptr) {
  amrex::Long count = 0;
  if (step % 2 != 0)
    detail::VisitOddBoundaryLinks(
        box, geom, [&](amrex::Box const& region, int slot) {
          if (segment_count)
            ++*segment_count;
          if (segments)
            segments->push_back({region, slot, count});
          auto const n = region.numPts();
          auto const limit = std::numeric_limits<amrex::Long>::max();
          count = n > limit - count ? limit : count + n;
        });
  return count;
}
struct BoundaryLinks {
  int id;
  std::vector<Segment> segments;
  amrex::Long count;
  case_io::HostBuffer<char> data = case_io::HostStorage<char>();
  BoundaryLinks(int index, amrex::Box const& box, amrex::Geometry const& geom,
                int step, bool exact)
      : id(index) {
    if (exact && step % 2 != 0) {
      std::size_t n = 0;
      BoundaryCount(box, geom, step, nullptr, &n);
      segments.reserve(n);
    }
    count = BoundaryCount(box, geom, step, &segments);
  }
  void Apply(DistributionFab& state, Population* incoming) const {
    amrex::Gpu::htod_memcpy(incoming, data.data(), data.size());
    auto& fab = state[id];
    for (auto const& segment : segments)
      fab.copyFromMem<amrex::RunOn::Device>(segment.box, segment.component, 1,
                                            incoming + segment.offset);
    amrex::Gpu::streamSynchronize();
  }
};
// One level, one archive operation. CaseIO sizes every local block before
// its first transfer. Borrow the scratch only until the synchronous copy
// (write) or stream fence (read). Never retain the largest FAB across steps.
struct Workspace {
  amrex::Gpu::DeviceVector<Population> packed;
  enum class Operation { Read, Write };
  bool native = false;
  Operation operation;
  std::size_t device_limit = ArrayCapacity::limit;
  explicit Workspace(Operation mode) : operation(mode) {
#ifdef AMREX_USE_GPU
    if (!amrex::The_Arena()->isHostAccessible())
      device_limit = std::min(
          device_limit, std::size_t(amrex::Gpu::Device::totalGlobalMem()));
#endif
  }
  amrex::Long max_values = 0, max_links = 0;
  std::size_t tail_bytes = 0, tail_blocks = 0;

  // The after-halo buffer is allocated only after packed is gone.
  std::size_t DevicePeakBytes() const {
    return ArrayCapacity::VectorBytes(std::max(max_values, max_links),
                                      sizeof(Population));
  }

  case_io::BlockBytes Sizes(DistributionFab const& state,
                            amrex::Geometry const& geom, int step) {
    return [this, &state, &geom, step](int id) -> std::uint64_t {
      auto box = state.boxArray()[id];
      std::size_t segments = 0;
      auto links = BoundaryCount(box, geom, step, nullptr, &segments);
      auto cells = box.numPts();
      constexpr auto limit = std::numeric_limits<amrex::Long>::max() /
                             amrex::Long(sizeof(Population));
      // Zero is rejected collectively by CaseIO after local sizing.
      if (links > limit || cells <= 0 || cells > (limit - links) / d3q19::ndir)
        return 0;
      using A = ArrayCapacity;
      // A successful native save must be restorable on the same partition.
      if ((native || operation == Operation::Read) && links) {
        ++tail_blocks;
        tail_bytes = A::Sum(
            tail_bytes, A::Sum(sizeof(BoundaryLinks),
                               A::Sum(A::Bytes(segments, sizeof(Segment)),
                                      A::Bytes(links, sizeof(Population)))));
        if (native && tail_bytes > native_aa::HardLimit)
          throw std::runtime_error(
              "Native AA: pending boundary capacity exceeded bytes=" +
              std::to_string(tail_bytes) +
              " limit=" + std::to_string(native_aa::HardLimit));
        if (tail_bytes > A::limit)
          return 0;
      }
      auto n = cells * d3q19::ndir;
      max_values =
          std::max(max_values, operation == Operation::Read ? n : n + links);
      if (operation == Operation::Read)
        max_links = std::max(max_links, links);
      if (DevicePeakBytes() > device_limit)
        return 0;
      return (n + links) * sizeof(Population);
    };
  }
  Population* Borrow(amrex::Long size) {
    if (packed.empty())
      packed.resize(max_values, amrex::GrowthStrategy::Exact);
    AMREX_ALWAYS_ASSERT(std::size_t(size) <= packed.size());
    return packed.data();
  }
  void Report(char const* phase, int level, int step,
              std::size_t host_bytes) const {
    amrex::AllPrint() << "LBM_CHECKPOINT_BUFFER phase=" << phase
                      << " rank=" << amrex::ParallelDescriptor::MyProc()
                      << " level=" << level << " step=" << step
                      << " device_bytes="
                      << packed.capacity() * sizeof(Population)
                      << " host_aux_bytes=" << host_bytes
                      << " deferred_device_bytes="
                      << max_links * sizeof(Population)
                      << " tail_payload_bytes=" << tail_bytes
                      << " device_peak_plan_bytes=" << DevicePeakBytes()
                      << '\n';
  }
};
void CheckRaw(std::span<char const> data) {
  for (std::size_t offset = 0; offset < data.size();
       offset += sizeof(Population)) {
    Population value;
    std::memcpy(&value, data.data() + offset, sizeof(value));
    if (!std::isfinite(value))
      throw std::runtime_error("Nonfinite raw AA checkpoint slot");
  }
}
} // namespace
case_io::StateStorage Storage() {
  return sizeof(Population) == sizeof(float)
             ? case_io::StateStorage::Hdf5Float
             : case_io::StateStorage::Hdf5Double;
}
std::function<void()> Restore(std::uint64_t identity, DistributionFab& state,
                              std::string const& path,
                              amrex::Geometry const& geom, int step,
                              case_io::Driver driver,
                              std::optional<int> report_level, bool native) {
  BL_PROFILE("LBM.CheckpointRead");
  double start = amrex::second();
  std::vector<BoundaryLinks> pending;
  Workspace work(Workspace::Operation::Read);
  work.native = native;
  auto const sizes = work.Sizes(state, geom, step);
  auto const unpack = [&](int id, std::string_view data) {
    auto box = state.boxArray()[id];
    BoundaryLinks links(id, box, geom, step, native);
    auto count = box.numPts() * d3q19::ndir;
    CheckRaw({data.data(), data.size()});
    auto* packed = work.Borrow(count);
    amrex::Gpu::htod_memcpy(packed, data.data(), count * sizeof(Population));
    state[id].copyFromMem<amrex::RunOn::Device>(box, 0, d3q19::ndir, packed);
    amrex::Gpu::streamSynchronize();
    if (links.count) {
      if (pending.empty())
        pending.reserve(work.tail_blocks);
      // The odd boundary tail alone survives this borrowed batch.
      auto const tail = data.substr(count * sizeof(Population));
      links.data.resize(tail.size(), amrex::GrowthStrategy::Exact);
      std::memcpy(links.data.data(), tail.data(), tail.size());
      pending.push_back(std::move(links));
    }
  };
#if LBM_NATIVE_AA_CHECKPOINT
  if (native)
    native_aa::Read(path, state, geom, step, identity, sizes, unpack);
  else
#endif
    case_io::ReadStateViews(Storage(), identity, path, state, sizes, unpack,
                            driver);
  amrex::Print() << "LBM_RESTART_LEVEL path=" << path
                 << " seconds=" << amrex::second() - start << '\n';
  if (report_level) {
    auto bytes = CapacityBytes(pending);
    for (auto const& links : pending)
      bytes =
          ArrayCapacity::Sum(bytes, CapacityBytes(links.segments, links.data));
    work.Report("read", *report_level, step, bytes);
  }
  return [&state, pending = std::move(pending), capacity = work.max_links,
          level = native ? report_level.value_or(-1) : -1, step]() {
    auto start = level >= 0 ? amrex::second() : 0;
    amrex::Gpu::DeviceVector<Population> incoming;
    incoming.resize(capacity, amrex::GrowthStrategy::Exact);
    for (auto const& links : pending)
      links.Apply(state, incoming.data());
    if (level >= 0)
      amrex::AllPrint() << "LBM_NATIVE_TAIL rank="
                        << amrex::ParallelDescriptor::MyProc()
                        << " level=" << level << " step=" << step
                        << " blocks=" << pending.size()
                        << " seconds=" << amrex::second() - start << '\n';
  };
}
std::uint64_t Write(LBM3D const& level, std::string const& path,
                    amrex::Long& extra_bytes, case_io::HostBuffer<char>& buffer,
                    case_io::Driver driver, std::optional<int> report_level,
                    std::future<bool>* persistence, bool native) {
  auto const& state = level.DistributionState();
  Workspace work(Workspace::Operation::Write);
  work.native = native;
  std::vector<Segment> segments;
  auto const sizes = work.Sizes(state, level.DomainGeometry(), level.Step());
  case_io::StatePacking source{
      buffer,
      [&](int id, std::span<char> data) {
        auto box = state.boxArray()[id];
        segments.clear();
        auto links =
            BoundaryCount(box, level.DomainGeometry(), level.Step(), &segments);
        auto count = box.numPts() * d3q19::ndir;
        auto* packed = work.Borrow(count + links);
        auto const& fab = state[id];
        fab.copyToMem<amrex::RunOn::Device>(box, 0, d3q19::ndir, packed);
        for (auto const& segment : segments)
          fab.copyToMem<amrex::RunOn::Device>(segment.box, segment.component, 1,
                                              packed + count + segment.offset);
        extra_bytes += links * sizeof(Population);
        AMREX_ALWAYS_ASSERT(data.size() ==
                            (count + links) * sizeof(Population));
        amrex::Gpu::dtoh_memcpy(data.data(), packed, data.size());
        CheckRaw(data);
      },
      persistence};
  std::uint64_t identity;
#if LBM_NATIVE_AA_CHECKPOINT
  if (native)
    identity = native_aa::Write(path, state, level.DomainGeometry(),
                                level.Step(), sizes, source);
  else
#endif
    identity = case_io::WritePackedState(Storage(), path, state, sizes, source,
                                         driver);
  if (report_level)
    work.Report("write", *report_level, level.Step(),
                CapacityBytes(segments, buffer));
  return identity;
}
} // namespace lbm3d::checkpoint_blocks

#if LBM_NATIVE_AA_CHECKPOINT
lbm3d::native_aa::Word lbm3d::native_aa::BlockSize(amrex::Box const& box,
                                                   amrex::Geometry const& geom,
                                                   int step) {
  static_assert(sizeof(Population) == sizeof(int) && sizeof(int) == 4);
  // Reject implausible extents before multiplying three lengths (numPts)
  // or visiting any boundary links, even with a malformed mesh.
  constexpr Word max = HardLimit / sizeof(Population);
  Word cells = 1;
  for (int d = 0; d < AMREX_SPACEDIM; ++d) {
    auto width = amrex::Long(box.bigEnd(d)) - box.smallEnd(d) + 1;
    if (width <= 0 || Word(width) > max / d3q19::ndir / cells)
      throw std::runtime_error("AA checkpoint block exceeds native capacity");
    cells *= Word(width);
  }
  auto const links = checkpoint_blocks::BoundaryCount(box, geom, step);
  if (Word(links) > max - cells * d3q19::ndir)
    throw std::runtime_error("AA checkpoint block exceeds native capacity");
  return (cells * d3q19::ndir + Word(links)) * sizeof(Population);
}
#endif
