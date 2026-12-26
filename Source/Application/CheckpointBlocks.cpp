#include "CheckpointBlocks.H"
#include <algorithm>
#include <utility>
#include <span>
#include <OddBoundaryLinks.H>
#include <limits>
#include <optional>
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
                          int step, std::vector<Segment>* segments = nullptr) {
  amrex::Long count = 0;
  if (step % 2 != 0)
    detail::VisitOddBoundaryLinks(
        box, geom, [&](amrex::Box const& region, int slot) {
          if (segments)
            segments->push_back({region, slot, count});
          count += region.numPts();
        });
  return count;
}
struct BoundaryLinks {
  int id;
  std::vector<Segment> segments;
  amrex::Long count;
  std::string data;
  BoundaryLinks(int index, amrex::Box const& box, amrex::Geometry const& geom,
                int step)
      : id(index), count(BoundaryCount(box, geom, step, &segments)) {}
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
  Operation operation;
  explicit Workspace(Operation mode) : operation(mode) {}
  amrex::Long max_values = 0, max_links = 0;

  case_io::BlockBytes Sizes(DistributionFab const& state,
                            amrex::Geometry const& geom, int step) {
    return [this, &state, &geom, step](int id) {
      auto box = state.boxArray()[id];
      auto links = BoundaryCount(box, geom, step);
      auto cells = box.numPts();
      constexpr auto limit = std::numeric_limits<amrex::Long>::max() /
                             amrex::Long(sizeof(Population));
      AMREX_ALWAYS_ASSERT(cells <= (limit - links) / d3q19::ndir);
      auto n = cells * d3q19::ndir;
      max_values =
          std::max(max_values, operation == Operation::Read ? n : n + links);
      if (operation == Operation::Read)
        max_links = std::max(max_links, links);
      return (n + links) * sizeof(Population);
    };
  }
  Population* Borrow(amrex::Long size) {
    if (packed.empty())
      packed = amrex::Gpu::DeviceVector<Population>(max_values);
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
                      << max_links * sizeof(Population) << '\n';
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
                              std::optional<int> report_level) {
  BL_PROFILE("LBM.CheckpointRead");
  double start = amrex::second();
  std::vector<BoundaryLinks> pending;
  Workspace work(Workspace::Operation::Read);
  case_io::ReadStateViews(
      Storage(), identity, path, state, work.Sizes(state, geom, step),
      [&](int id, std::string_view data) {
        auto box = state.boxArray()[id];
        BoundaryLinks links(id, box, geom, step);
        auto count = box.numPts() * d3q19::ndir;
        CheckRaw({data.data(), data.size()});
        auto* packed = work.Borrow(count);
        amrex::Gpu::htod_memcpy(packed, data.data(),
                                count * sizeof(Population));
        state[id].copyFromMem<amrex::RunOn::Device>(box, 0, d3q19::ndir,
                                                    packed);
        amrex::Gpu::streamSynchronize();
        if (links.count) {
          // The odd boundary tail alone survives this borrowed batch.
          links.data = data.substr(count * sizeof(Population));
          pending.push_back(std::move(links));
        }
      },
      driver);
  amrex::Print() << "LBM_RESTART_LEVEL path=" << path
                 << " seconds=" << amrex::second() - start << '\n';
  if (report_level) {
    auto bytes = pending.capacity() * sizeof(BoundaryLinks);
    for (auto const& links : pending)
      bytes +=
          links.segments.capacity() * sizeof(Segment) + links.data.capacity();
    work.Report("read", *report_level, step, bytes);
  }
  return [&state, pending = std::move(pending), capacity = work.max_links]() {
    amrex::Gpu::DeviceVector<Population> incoming(capacity);
    for (auto const& links : pending)
      links.Apply(state, incoming.data());
  };
}
std::uint64_t Write(LBM3D const& level, std::string const& path,
                    amrex::Long& extra_bytes, std::vector<char>& buffer,
                    case_io::Driver driver, std::optional<int> report_level,
                    std::future<bool>* persistence, bool writeback) {
  auto const& state = level.DistributionState();
  Workspace work(Workspace::Operation::Write);
  std::vector<Segment> segments;
  auto identity = case_io::WritePackedState(
      Storage(), path, state,
      work.Sizes(state, level.DomainGeometry(), level.Step()),
      {buffer,
       [&](int id, std::span<char> data) {
         auto box = state.boxArray()[id];
         segments.clear();
         auto links = BoundaryCount(box, level.DomainGeometry(), level.Step(),
                                    &segments);
         auto count = box.numPts() * d3q19::ndir;
         auto* packed = work.Borrow(count + links);
         auto const& fab = state[id];
         fab.copyToMem<amrex::RunOn::Device>(box, 0, d3q19::ndir, packed);
         for (auto const& segment : segments)
           fab.copyToMem<amrex::RunOn::Device>(segment.box, segment.component,
                                               1,
                                               packed + count + segment.offset);
         extra_bytes += links * sizeof(Population);
         AMREX_ALWAYS_ASSERT(data.size() ==
                             (count + links) * sizeof(Population));
         amrex::Gpu::dtoh_memcpy(data.data(), packed, data.size());
         CheckRaw(data);
       },
       persistence, writeback},
      driver);
  if (report_level)
    work.Report("write", *report_level, level.Step(),
                segments.capacity() * sizeof(Segment) + buffer.capacity());
  return identity;
}
} // namespace lbm3d::checkpoint_blocks
