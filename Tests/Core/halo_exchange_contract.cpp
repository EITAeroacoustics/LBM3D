#include <D3Q19.H>
#include <Distribution.H>
#include <HaloExchange.H>

#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParmParse.H>

#include <limits>
#include <string>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <AMReX_Vector.H>

namespace {

using lbm3d::detail::AAStreamLayout;

constexpr bool ValidStreamLayouts() {
  for (int available = 1; available <= 16; ++available) {
    for (bool split : {false, true}) {
      auto const plan = AAStreamLayout::Plan(available, split);
      if ((plan.interior_count > 0) != (split && available > 1) ||
          plan.receive < 0 || plan.receive >= available ||
          (plan.receive > 0) != (available > plan.interior_count + 1))
        return false;
      for (int i = 0; i < plan.interior_count; ++i)
        if (plan.Interior(i) <= 0 || plan.Interior(i) >= available ||
            plan.Interior(i) == plan.receive)
          return false;
    }
  }
  return true;
}
static_assert(ValidStreamLayouts());

constexpr int domain_cells = 16;
constexpr int box_cells = 8;

AMREX_GPU_HOST_DEVICE int EncodedValue(int q, int i, int j, int k) noexcept {
  return q * 100000 + i * 1000 + j * 40 + k;
}

int Wrap(int coordinate) {
  if (coordinate < 0) {
    return coordinate + domain_cells;
  }
  return coordinate >= domain_cells ? coordinate - domain_cells : coordinate;
}

int SourceBox(amrex::BoxArray const& boxes, int i, int j, int k) {
  amrex::IntVect const cell(i, j, k);
  for (int box = 0; box < boxes.size(); ++box) {
    if (boxes[box].contains(cell)) {
      return box;
    }
  }
  amrex::Abort("Halo test source cell is outside the grid.");
  return -1;
}

bool InRegions(amrex::BoxList const& regions, amrex::IntVect const& cell) {
  for (amrex::Box const& region : regions) {
    if (region.contains(cell)) {
      return true;
    }
  }
  return false;
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    // Complementary maxima belong to one owner, even across levels.
    lbm3d::detail::PopulationStaging owner, borrower;
    owner.Define(0, 0, nullptr);
    auto& buffers = owner.Active();
    auto const max_count = std::numeric_limits<amrex::Long>::max();
    AMREX_ALWAYS_ASSERT(!buffers.Fits(-1, 0) && !buffers.Fits(0, -1));
    AMREX_ALWAYS_ASSERT(!buffers.Fits(max_count, 0));
    AMREX_ALWAYS_ASSERT(!buffers.Fits(0, max_count));
#ifndef AMREX_USE_GPU
    // Each role fits separately, but all three buffers occupy host memory.
    constexpr auto half =
        lbm3d::ArrayCapacity::limit / sizeof(lbm3d::Population) / 2;
    AMREX_ALWAYS_ASSERT(!buffers.Fits(half, half));
#endif
    AMREX_ALWAYS_ASSERT(!owner.Capacity().device && !owner.Capacity().pinned);
    owner.Define(3, 0, nullptr);
    borrower.Define(1, 257, &owner);
    AMREX_ALWAYS_ASSERT(&buffers == &borrower.Active());
    AMREX_ALWAYS_ASSERT(!borrower.Capacity().device &&
                        !borrower.Capacity().pinned);
    constexpr auto width = sizeof(lbm3d::Population);
    AMREX_ALWAYS_ASSERT(owner.DeviceBytes() == 257 * width);
    AMREX_ALWAYS_ASSERT(owner.PinnedBytes() == 260 * width);
    auto const retained = owner.Capacity();
    AMREX_ALWAYS_ASSERT(retained.device == buffers.device.capacity() * width);
    AMREX_ALWAYS_ASSERT(retained.pinned ==
                        (buffers.send.capacity() + buffers.receive.capacity()) *
                            width);
    owner.Define(1, 1, nullptr);
    AMREX_ALWAYS_ASSERT(owner.Capacity().pinned == retained.pinned &&
                        owner.Capacity().device == retained.device);

    // Count-only plans exercise MPI int boundaries without allocating payloads.
    lbm3d::detail::PopulationMessages messages;
    constexpr amrex::Long limit = std::numeric_limits<int>::max();
    messages.Add(0, 0, 0);
    AMREX_ALWAYS_ASSERT(messages.Size() == 0 && messages.Peers() == 0);
    messages.Add(0, 0, limit);
    AMREX_ALWAYS_ASSERT(messages.Size() == 1 && messages.Peers() == 1);
    messages.Add(1, limit, limit + 1);
    AMREX_ALWAYS_ASSERT(messages.Size() == 3 && messages.Peers() == 2);

    amrex::BoxArray boxes(
        amrex::Box(amrex::IntVect(0), amrex::IntVect(domain_cells - 1)));
    std::string layout = "regular";
    amrex::ParmParse("test").query("layout", layout);
    int const ranks = amrex::ParallelDescriptor::NProcs();
    int const active = layout == "idle" ? ranks - 1 : ranks;
    AMREX_ALWAYS_ASSERT(active > 0 &&
                        (layout == "regular" || layout == "irregular" ||
                         layout == "wide" || layout == "idle"));
    if (layout == "irregular") {
      boxes.maxSize(amrex::IntVect(7, 6, 8));
      AMREX_ALWAYS_ASSERT(boxes.size() % ranks != 0);
    } else if (layout == "wide") {
      // The x-normal diagonals span 15 x 16 entries. A group can start
      // in the middle of a strided row, including on the periodic seam.
      boxes.maxSize(amrex::IntVect(6, domain_cells, domain_cells));
    } else {
      boxes.maxSize(box_cells);
    }
    amrex::Vector<int> owners(boxes.size());
    for (int box = 0; box < boxes.size(); ++box) {
      owners[box] = box % active;
    }
    amrex::DistributionMapping mapping(owners);
    lbm3d::DistributionFab populations(boxes, mapping, lbm3d::d3q19::ndir, 1);
    populations.setVal(lbm3d::Population(-1), 0, lbm3d::d3q19::ndir, 1);

    amrex::GpuArray<int, lbm3d::d3q19::ndir> cx{}, cy{}, cz{};
    for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
      cx[q] = lbm3d::d3q19::cx[q];
      cy[q] = lbm3d::d3q19::cy[q];
      cz[q] = lbm3d::d3q19::cz[q];
    }
    for (amrex::MFIter mfi(populations); mfi.isValid(); ++mfi) {
      auto const values = populations.array(mfi);
      amrex::ParallelFor(
          mfi.validbox(), lbm3d::d3q19::ndir,
          [=] AMREX_GPU_DEVICE(int i, int j, int k, int q) noexcept {
            values(i, j, k, q) =
                static_cast<lbm3d::Population>(EncodedValue(q, i, j, k));
          });
    }
    amrex::Gpu::streamSynchronize();

    amrex::Long face_links = 0;
    amrex::Long edge_links = 0;
    amrex::Long remote_face_links = 0;
    amrex::Long remote_edge_links = 0;
    for (int box = 0; box < boxes.size(); ++box) {
      if (owners[box] != amrex::ParallelDescriptor::MyProc()) {
        continue;
      }
      auto const& valid = boxes[box];
      for (int k = valid.smallEnd(2); k <= valid.bigEnd(2); ++k) {
        for (int j = valid.smallEnd(1); j <= valid.bigEnd(1); ++j) {
          for (int i = valid.smallEnd(0); i <= valid.bigEnd(0); ++i) {
            for (int q = 1; q < lbm3d::d3q19::ndir; ++q) {
              int const ni = i + cx[q];
              int const nj = j + cy[q];
              int const nk = k + cz[q];
              if (valid.contains(amrex::IntVect(ni, nj, nk))) {
                continue;
              }
              int const source = SourceBox(boxes, Wrap(ni), Wrap(nj), Wrap(nk));
              bool const edge =
                  cx[q] * cx[q] + cy[q] * cy[q] + cz[q] * cz[q] == 2;
              if (edge) {
                ++edge_links;
                remote_edge_links += owners[source] != owners[box];
              } else {
                ++face_links;
                remote_face_links += owners[source] != owners[box];
              }
            }
          }
        }
      }
    }
    amrex::Print() << "HALO_REQUIRED rank0_local_values="
                   << face_links + edge_links - remote_face_links -
                          remote_edge_links
                   << " rank0_remote_values="
                   << remote_face_links + remote_edge_links << '\n';

    lbm3d::HaloExchange halo(populations,
                             amrex::Periodicity(amrex::IntVect(domain_cells)));
    // Each remote link has a unique opposite link, including periodic edges.
    auto const bytes =
        (remote_face_links + remote_edge_links) * sizeof(lbm3d::Population);
    AMREX_ALWAYS_ASSERT(halo.DeviceBytes() == bytes);
    AMREX_ALWAYS_ASSERT(halo.PinnedBytes() == 2 * bytes);
    bool const idle = amrex::ParallelDescriptor::MyProc() >= active;
    AMREX_ALWAYS_ASSERT(populations.IndexArray().empty() == idle);
    AMREX_ALWAYS_ASSERT(halo.HasRemoteExchange() == (!idle && active > 1));
    amrex::Print() << "HALO_LAYOUT layout=" << layout << " active=" << active
                   << " boxes=" << boxes.size() << '\n';
    amrex::Long dependency_mismatches = 0;
    // D3Q19 has opposite direction pairs, so a cell touches a remote FAB
    // exactly when either AA parity must collide it before sending.
    for (bool even : {true, false}) {
      auto const& dependencies = halo.Dependencies(even);
      for (int box = 0; box < boxes.size(); ++box) {
        if (owners[box] != amrex::ParallelDescriptor::MyProc()) {
          continue;
        }
        auto const& valid = boxes[box];
        auto const& regions = dependencies[populations.localindex(box)];
        for (int k = valid.smallEnd(2); k <= valid.bigEnd(2); ++k) {
          for (int j = valid.smallEnd(1); j <= valid.bigEnd(1); ++j) {
            for (int i = valid.smallEnd(0); i <= valid.bigEnd(0); ++i) {
              bool remote_producer = false;
              for (int q = 1; q < lbm3d::d3q19::ndir; ++q) {
                int const neighbor = SourceBox(
                    boxes, Wrap(i + cx[q]), Wrap(j + cy[q]), Wrap(k + cz[q]));
                remote_producer |= owners[neighbor] != owners[box];
              }
              amrex::IntVect const cell(i, j, k);
              bool const planned_remote =
                  InRegions(regions.remote_send_producers, cell);
              bool const planned_after =
                  InRegions(regions.after_remote_cells, cell);
              dependency_mismatches += planned_remote != remote_producer ||
                                       planned_after == remote_producer;
            }
          }
        }
      }
    }
    amrex::ParallelDescriptor::ReduceLongSum(dependency_mismatches);
    amrex::Print() << "HALO_DEPENDENCIES ranks="
                   << amrex::ParallelDescriptor::NProcs()
                   << " mismatches=" << dependency_mismatches << '\n';
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        dependency_mismatches == 0,
        "AA remote producers must match the remote interface cells.");
    halo.BeginFill();
    halo.Finish();
    auto const arrays = populations.const_arrays();
    amrex::Long mismatches = amrex::ParReduce(
        amrex::TypeList<amrex::ReduceOpSum>{}, amrex::TypeList<amrex::Long>{},
        populations, amrex::IntVect(0),
        [=] AMREX_GPU_DEVICE(int box, int i, int j,
                             int k) noexcept -> amrex::GpuTuple<amrex::Long> {
          amrex::Long count = 0;
          for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
            int const ni = (i + cx[q] + domain_cells) % domain_cells;
            int const nj = (j + cy[q] + domain_cells) % domain_cells;
            int const nk = (k + cz[q] + domain_cells) % domain_cells;
            auto const expected =
                static_cast<lbm3d::Population>(EncodedValue(q, ni, nj, nk));
            if (arrays[box](i + cx[q], j + cy[q], k + cz[q], q) != expected) {
              ++count;
            }
          }
          return {count};
        });
    amrex::ParallelDescriptor::ReduceLongSum(mismatches);
    amrex::ParallelDescriptor::ReduceLongSum(face_links);
    amrex::ParallelDescriptor::ReduceLongSum(edge_links);
    amrex::ParallelDescriptor::ReduceLongSum(remote_face_links);
    amrex::ParallelDescriptor::ReduceLongSum(remote_edge_links);
    amrex::Print() << "HALO_CONTRACT ranks="
                   << amrex::ParallelDescriptor::NProcs()
                   << " face_links=" << face_links
                   << " edge_links=" << edge_links
                   << " remote_face_links=" << remote_face_links
                   << " remote_edge_links=" << remote_edge_links
                   << " mismatches=" << mismatches << '\n';
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        mismatches == 0, "D3Q19 Halo reads must match source cells.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(face_links > 0 && edge_links > 0,
                                     "Halo test must cover faces and edges.");
    if (active > 1) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          remote_face_links > 0 && remote_edge_links > 0,
          "Halo test must cover remote faces and edges.");
    }

    for (amrex::MFIter mfi(populations); mfi.isValid(); ++mfi) {
      auto const values = populations.array(mfi);
      auto const& valid = mfi.validbox();
      int const ilo = valid.smallEnd(0);
      int const ihi = valid.bigEnd(0);
      int const jlo = valid.smallEnd(1);
      int const jhi = valid.bigEnd(1);
      int const klo = valid.smallEnd(2);
      int const khi = valid.bigEnd(2);
      amrex::ParallelFor(
          amrex::grow(valid, 1), lbm3d::d3q19::ndir,
          [=] AMREX_GPU_DEVICE(int i, int j, int k, int q) noexcept {
            bool const inside = i >= ilo && i <= ihi && j >= jlo && j <= jhi &&
                                k >= klo && k <= khi;
            int const wi = (i + domain_cells) % domain_cells;
            int const wj = (j + domain_cells) % domain_cells;
            int const wk = (k + domain_cells) % domain_cells;
            values(i, j, k, q) = inside ? lbm3d::Population(-1)
                                        : static_cast<lbm3d::Population>(
                                              EncodedValue(q, wi, wj, wk));
          });
    }
    amrex::Gpu::streamSynchronize();
    halo.BeginScatterAA();
    halo.Finish();
    auto const reverse_arrays = populations.const_arrays();
    auto const reverse_counts = amrex::ParReduce(
        amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum>{},
        amrex::TypeList<amrex::Long, amrex::Long>{}, populations,
        amrex::IntVect(0),
        [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
            -> amrex::GpuTuple<amrex::Long, amrex::Long> {
          auto const& values = reverse_arrays[box];
          // The fixture has one ghost layer and a fully periodic domain.
          // Only slots whose odd AA producer lies outside this valid box
          // belong to reverse exchange. All others must retain the sentinel.
          auto const lo = amrex::lbound(values);
          auto const hi = amrex::ubound(values);
          amrex::Long mismatched = 0;
          amrex::Long written = 0;
          for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
            int const x = i - cx[q];
            int const y = j - cy[q];
            int const z = k - cz[q];
            bool const incoming = x == lo.x || x == hi.x || y == lo.y ||
                                  y == hi.y || z == lo.z || z == hi.z;
            auto const expected =
                incoming
                    ? static_cast<lbm3d::Population>(EncodedValue(q, i, j, k))
                    : lbm3d::Population(-1);
            auto const actual = values(i, j, k, q);
            mismatched += actual != expected;
            written += actual != lbm3d::Population(-1);
          }
          return {mismatched, written};
        });
    auto reverse_mismatches = amrex::get<0>(reverse_counts);
    auto reverse_written = amrex::get<1>(reverse_counts);
    amrex::ParallelDescriptor::ReduceLongSum(reverse_mismatches);
    amrex::ParallelDescriptor::ReduceLongSum(reverse_written);
    amrex::Print() << "HALO_REVERSE ranks="
                   << amrex::ParallelDescriptor::NProcs()
                   << " expected_writes=" << face_links + edge_links
                   << " actual_writes=" << reverse_written
                   << " mismatches=" << reverse_mismatches << '\n';
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        reverse_written == face_links + edge_links && reverse_mismatches == 0,
        "AA reverse Halo must write every neighboring valid population once.");
  }
  amrex::Finalize();
}
