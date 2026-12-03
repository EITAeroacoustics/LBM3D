#include "CoarseFineBoundary.H"

#include <D3Q19.H>
#include <Distribution.H>
#include <Equilibrium.H>
#include <HaloExchange.H>
#include "VolumetricTransfer.H"

#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>
#include <AMReX_Math.H>

using namespace amrex;

namespace lbm3d {

namespace {

AMREX_GPU_DEVICE AMREX_FORCE_INLINE void InterpolateIncoming(
    int i, int j, int k, Real alpha, Array4<Population const> const& old_state,
    Array4<Population const> const& new_state,
    PhysicalPopulationReader const& old_reader,
    PhysicalPopulationReader const& new_reader, Real nonequilibrium_scale,
    Real const* weights, int const* cx, int const* cy, int const* cz,
    Real* populations) noexcept {
  int const fine_cell[3]{i, j, k};
  int coarse_lo[3];
  Real fraction[3];
  for (int d = 0; d < 3; ++d) {
    Real const coarse_position = Real(fine_cell[d]) * 0.5 - 0.25;
    coarse_lo[d] = static_cast<int>(amrex::Math::floor(coarse_position));
    fraction[d] = coarse_position - Real(coarse_lo[d]);
  }
  Real rho = 0.0;
  Real ux = 0.0;
  Real uy = 0.0;
  Real uz = 0.0;
  Real nonequilibrium[d3q19::ndir]{};
  for (int oz = 0; oz < 2; ++oz) {
    for (int oy = 0; oy < 2; ++oy) {
      for (int ox = 0; ox < 2; ++ox) {
        Real const spatial_weight = (ox ? fraction[0] : 1.0 - fraction[0]) *
                                    (oy ? fraction[1] : 1.0 - fraction[1]) *
                                    (oz ? fraction[2] : 1.0 - fraction[2]);
        int const x = coarse_lo[0] + ox;
        int const y = coarse_lo[1] + oy;
        int const z = coarse_lo[2] + oz;
        Real old_values[d3q19::ndir];
        Real new_values[d3q19::ndir];
        old_reader.ReadCell(old_state, x, y, z, old_values);
        new_reader.ReadCell(new_state, x, y, z, new_values);
        auto const old_moments = old_reader.MomentsFrom(old_values);
        auto const new_moments = new_reader.MomentsFrom(new_values);
        Real const old_weight = spatial_weight * (1.0 - alpha);
        Real const new_weight = spatial_weight * alpha;
        rho += old_weight * old_moments.rho + new_weight * new_moments.rho;
        ux += old_weight * old_moments.ux + new_weight * new_moments.ux;
        uy += old_weight * old_moments.uy + new_weight * new_moments.uy;
        uz += old_weight * old_moments.uz + new_weight * new_moments.uz;
        for (int q = 0; q < d3q19::ndir; ++q) {
          Real const old_equilibrium =
              Equilibrium(weights[q], cx[q], cy[q], cz[q], old_moments.rho,
                          old_moments.ux, old_moments.uy, old_moments.uz);
          Real const new_equilibrium =
              Equilibrium(weights[q], cx[q], cy[q], cz[q], new_moments.rho,
                          new_moments.ux, new_moments.uy, new_moments.uz);
          nonequilibrium[q] += old_weight * (old_values[q] - old_equilibrium) +
                               new_weight * (new_values[q] - new_equilibrium);
        }
      }
    }
  }
  for (int q = 0; q < d3q19::ndir; ++q) {
    populations[q] =
        Equilibrium(weights[q], cx[q], cy[q], cz[q], rho, ux, uy, uz) +
        nonequilibrium_scale * nonequilibrium[q];
  }
}

} // namespace

CoarseFineBoundary::CoarseFineBoundary(LBM3D& coarse, LBM3D& fine,
                                       Box const& coarse_region)
    : m_coarse(coarse), m_fine(fine),
      m_fine_region(amrex::refine(coarse_region, 2)) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      coarse.m_initialized && fine.m_initialized &&
          fine.m_distribution.boxArray().minimalBox() == m_fine_region &&
          fine.m_distribution.boxArray().numPts() == m_fine_region.numPts() &&
          fine.m_dt * 2.0 == coarse.m_dt && !coarse.m_has_body_force &&
          !fine.m_has_body_force,
      "CoarseFineBoundary requires initialized, unforced, aligned 2:1 AA "
      "levels.");
  BoxArray source_boxes = fine.m_distribution.boxArray();
  source_boxes.coarsen(2);
  auto const& mapping = fine.m_distribution.DistributionMap();
  m_coarse_old.define(source_boxes, mapping, d3q19::ndir, 2);
  m_coarse_new.define(source_boxes, mapping, d3q19::ndir, 2);

  auto const& boxes = fine.m_distribution.boxArray();
  m_ghost_regions.resize(boxes.size());
  m_border_regions.resize(boxes.size());
  BoxList fine_coverage;
  fine_coverage.push_back(m_fine_region);
  BoxList fine_interior;
  fine_interior.push_back(amrex::grow(m_fine_region, -1));
  for (int index = 0; index < boxes.size(); ++index) {
    m_ghost_regions[index].complementIn(amrex::grow(boxes[index], 1),
                                        fine_coverage);
    m_border_regions[index].complementIn(boxes[index], fine_interior);
  }
}

void CoarseFineBoundary::SaveCoarseOld() {
  m_old_reader = m_coarse.MakePhysicalPopulationReader();
  m_coarse_old.ParallelCopy(m_coarse.m_distribution, 0, 0, d3q19::ndir, 0, 2);
}

void CoarseFineBoundary::SaveCoarseNew() {
  m_new_reader = m_coarse.MakePhysicalPopulationReader();
  m_coarse_new.ParallelCopy(m_coarse.m_distribution, 0, 0, d3q19::ndir, 0, 2);
}

void CoarseFineBoundary::FillFineHalfStep() {
  AMREX_ALWAYS_ASSERT(m_old_reader && m_new_reader && m_fine.Step() % 2 == 1);
  auto const old_reader = *m_old_reader;
  auto const new_reader = *m_new_reader;
  Real const scale = m_fine.m_tau / (2.0 * m_coarse.m_tau);
  Real const* weights = m_fine.m_weights_device.data();
  int const* cx = m_fine.m_cx_device.data();
  int const* cy = m_fine.m_cy_device.data();
  int const* cz = m_fine.m_cz_device.data();
  auto const opposite = m_fine.m_opposite;
  for (MFIter mfi(m_fine.m_distribution, false); mfi.isValid(); ++mfi) {
    auto const fine_state = m_fine.m_distribution.array(mfi);
    auto const old_state = m_coarse_old.const_array(mfi);
    auto const new_state = m_coarse_new.const_array(mfi);
    for (Box const& box : m_ghost_regions[mfi.index()]) {
      ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        Real incoming[d3q19::ndir];
        InterpolateIncoming(i, j, k, 0.5, old_state, new_state, old_reader,
                            new_reader, scale, weights, cx, cy, cz, incoming);
        for (int q = 0; q < d3q19::ndir; ++q) {
          fine_state(i, j, k, opposite[q]) =
              EncodePopulation(incoming[q], weights[q]);
        }
      });
    }
  }
  Gpu::streamSynchronize();
}

void CoarseFineBoundary::FillFineFullStep() {
  AMREX_ALWAYS_ASSERT(m_old_reader && m_new_reader && m_fine.Step() % 2 == 0);
  auto const old_reader = *m_old_reader;
  auto const new_reader = *m_new_reader;
  Real const scale = m_fine.m_tau / (2.0 * m_coarse.m_tau);
  Real const* weights = m_fine.m_weights_device.data();
  int const* cx = m_fine.m_cx_device.data();
  int const* cy = m_fine.m_cy_device.data();
  int const* cz = m_fine.m_cz_device.data();
  auto const fine_region = m_fine_region;
  for (MFIter mfi(m_fine.m_distribution, false); mfi.isValid(); ++mfi) {
    auto const fine_state = m_fine.m_distribution.array(mfi);
    auto const old_state = m_coarse_old.const_array(mfi);
    auto const new_state = m_coarse_new.const_array(mfi);
    for (Box const& box : m_border_regions[mfi.index()]) {
      ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        for (int q = 0; q < d3q19::ndir; ++q) {
          IntVect const source(AMREX_D_DECL(i - cx[q], j - cy[q], k - cz[q]));
          if (fine_region.contains(source)) {
            continue;
          }
          Real incoming[d3q19::ndir];
          InterpolateIncoming(source[0], source[1], source[2], 1.0, old_state,
                              new_state, old_reader, new_reader, scale, weights,
                              cx, cy, cz, incoming);
          fine_state(i, j, k, q) = EncodePopulation(incoming[q], weights[q]);
        }
      });
    }
  }
  Gpu::streamSynchronize();
}

void CoarseFineBoundary::RestrictFineToCoarse() {
  AMREX_ALWAYS_ASSERT(m_fine.Step() % 2 == 0 &&
                      m_fine.Time() == m_coarse.Time());
  auto const& fine_mapping = m_fine.m_distribution.DistributionMap();
  bool const coarse_odd = (m_coarse.Step() % 2) != 0;
  Real const* weights = m_fine.m_weights_device.data();
  for (int q = 0; q < d3q19::ndir; ++q) {
    BoxArray source_boxes = m_fine.m_distribution.boxArray();
    source_boxes.coarsen(2);
    IntVect shift(0);
    if (coarse_odd) {
      shift =
          IntVect(AMREX_D_DECL(-d3q19::cx[q], -d3q19::cy[q], -d3q19::cz[q]));
      source_boxes.shift(shift);
    }
    DistributionFab source(source_boxes, fine_mapping, 1, 0);
    for (MFIter mfi(source, false); mfi.isValid(); ++mfi) {
      auto const output = source.array(mfi);
      auto const fine_state = m_fine.m_distribution.const_array(mfi.index());
      int const direction = q;
      Box const box = mfi.validbox();
      ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        int const x = i - shift[0];
        int const y = j - shift[1];
        int const z = k - shift[2];
        Real children[8];
        for (int oz = 0; oz < 2; ++oz) {
          for (int oy = 0; oy < 2; ++oy) {
            for (int ox = 0; ox < 2; ++ox) {
              int const child = (oz * 2 + oy) * 2 + ox;
              children[child] = DecodePopulation(
                  fine_state(2 * x + ox, 2 * y + oy, 2 * z + oz, direction),
                  weights[direction]);
            }
          }
        }
        output(i, j, k, 0) = EncodePopulation(volumetric::Coalesce(children),
                                              weights[direction]);
      });
    }
    Gpu::streamSynchronize();
    int const coarse_component = coarse_odd ? m_coarse.m_opposite[q] : q;
    m_coarse.m_distribution.ParallelCopy(source, 0, coarse_component, 1, 0, 0);
  }
  if (coarse_odd) {
    m_coarse.m_halo_exchange->BeginFill();
    m_coarse.m_halo_exchange->Finish();
  }
}

} // namespace lbm3d
