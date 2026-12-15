#include "ChannelWall.H"
#include "PhysicalPopulations.H"
#include "WallLaw.H"

#include <AMReX_BoxList.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>
#include <cmath>

using namespace amrex;

namespace lbm3d {
namespace {
struct WallLink {
  int q, opposite, x, z;
};
} // namespace

ChannelWall::ChannelWall(int layer, Real nu) : m_layer(layer), m_nu(nu) {}

void ChannelWall::Define(DistributionFab& state, Box const& domain, Real dx) {
  m_distance = (m_layer - 0.5) * dx;
  m_low = domain.smallEnd(1);
  auto const& boxes = state.boxArray();
  auto const& owners = state.DistributionMap();
  BoxList patches;
  Vector<int> sources, targets, source_boxes, target_boxes;
  for (int side : {1, -1}) {
    int const wall = side > 0 ? m_low : domain.bigEnd(1);
    int const offset = side * (m_layer - 1);
    Box plane = domain;
    plane.setRange(1, wall);
    for (auto const& [target, surface] : boxes.intersections(plane)) {
      Box sampled = surface;
      sampled.shift(1, offset);
      for (auto const& [source, overlap] : boxes.intersections(sampled)) {
        Box patch = overlap;
        patch.shift(1, -offset);
        patches.push_back(patch);
        source_boxes.push_back(source);
        target_boxes.push_back(target);
        sources.push_back(owners[source]);
        targets.push_back(owners[target]);
        m_remote |= owners[source] != owners[target];
      }
    }
  }
  BoxArray const faces(std::move(patches));
  m_stress.define(faces, DistributionMapping(sources), 2, 0);
  if (m_remote)
    m_received.define(faces, DistributionMapping(targets), 2, 0);
  // The two face layouts may have different local orderings. Keep only
  // the corresponding local distribution index for each owned face.
  auto map_faces = [&](MultiFab const& surface, Vector<int> const& indices,
                       Gpu::DeviceVector<int>& mapping) {
    Vector<int> local;
    for (int index : surface.IndexArray()) {
      int const box = state.localindex(indices[index]);
      AMREX_ALWAYS_ASSERT(box >= 0);
      local.push_back(box);
    }
    mapping.resize(local.size());
    if (!local.empty())
      Gpu::copy(Gpu::hostToDevice, local.begin(), local.end(), mapping.begin());
  };
  map_faces(m_stress, source_boxes, m_source);
  map_faces(m_remote ? m_received : m_stress, target_boxes, m_target);
  m_failure.resize(1);
  int const clear = 0;
  Gpu::copy(Gpu::hostToDevice, &clear, &clear + 1, m_failure.begin());
}

void ChannelWall::Sample(DistributionFab const& state,
                         PhysicalPopulationReader const& reader) {
  auto const arrays = state.const_arrays();
  auto const nu = m_nu, distance = m_distance;
  auto* failed = m_failure.data();
  int const rank = ParallelDescriptor::MyProc();
  auto const* sources = m_source.data();
  auto const stresses = m_stress.arrays();
  int const low = m_low, offset_cells = m_layer - 1;
  ParallelFor(m_stress, [=] AMREX_GPU_DEVICE(int face, int i, int j,
                                             int k) noexcept {
    int const local = sources[face];
    auto const& input = arrays[local];
    auto const& stress = stresses[face];
    int const offset = j == low ? offset_cells : -offset_cells;
    auto const value = reader.ReadFixedMoments(input, local, i, j + offset, k);
    Real const speed = std::sqrt(value.ux * value.ux + value.uz * value.uz);
    auto const shear = PlanarWallLaw::Solve(speed, distance, nu, value.rho);
    if (!shear.converged || !std::isfinite(value.uy)) {
      if (Gpu::Atomic::CAS(failed, 0, 1) == 0)
        printf("Spalding solve failed rank=%d sample=(%d,%d,%d) rho=%g "
               "speed=%g y=%g nu=%g\n",
               rank, i, j + offset, k, value.rho, speed, distance, nu);
    }
    // A dt / V = 1 in lattice units. These are fluid impulses.
    Real const scale = speed > 0 ? -shear.stress_magnitude / speed : 0;
    stress(i, j, k, 0) = scale * value.ux;
    stress(i, j, k, 1) = scale * value.uz;
  });
  // AA may start on several streams and immediately overwrite old samples.
  Gpu::streamSynchronize();
  if (m_remote)
    m_received.ParallelCopy(m_stress, 0, 0, 2);
}

void ChannelWall::Apply(DistributionFab& state, bool old_step_even) {
  auto const arrays = state.arrays();
  auto const& stresses = m_remote ? m_received : m_stress;
  auto* failed = m_failure.data();
  int const rank = ParallelDescriptor::MyProc();
  auto const* targets = m_target.data();
  auto const values = stresses.const_arrays();
  int const low = m_low;
  GpuArray<WallLink, 10> links{};
  for (int index = 0; index < 10; ++index) {
    int const q = d3q19::outgoing_face_directions[2 + index / 5][index % 5];
    links[index] = {q, d3q19::opposite[q], d3q19::cx[q], d3q19::cz[q]};
  }
  ParallelFor(stresses, [=] AMREX_GPU_DEVICE(int face, int i, int j,
                                             int k) noexcept {
    auto const& output = arrays[targets[face]];
    auto const& stress = values[face];
    int const normal = j == low ? -1 : 1;
    Real outgoing[5];
    Real bx = stress(i, j, k, 0), bz = stress(i, j, k, 1);
    for (int link = 0; link < 5; ++link) {
      auto const dir = links[link + (normal < 0 ? 0 : 5)];
      auto const stored = old_step_even
                              ? output(i, j, k, dir.opposite)
                              : output(i + dir.x, j + normal, k + dir.z, dir.q);
      outgoing[link] = DecodePopulation(stored, link == 0 ? 1. / 18 : 1. / 36);
      // Bounce-back gives the fluid -2 sum(f_out c_t).
      bx += 2 * dir.x * outgoing[link];
      bz += 2 * dir.z * outgoing[link];
    }
    for (int link = 0; link < 5; ++link) {
      auto const dir = links[link + (normal < 0 ? 0 : 5)];
      // Incoming tangents are opposite to the outgoing ones. The two
      // links per tangent split the residual with opposite signs.
      Real const value = outgoing[link] - 0.5 * (dir.x * bx + dir.z * bz);
      Real const weight = link == 0 ? 1. / 18 : 1. / 36;
      auto const stored = EncodePopulation(value, weight);
      if (!(DecodePopulation(stored, weight) > 0 && std::isfinite(stored))) {
        if (Gpu::Atomic::CAS(failed, 0, 1) == 0)
          printf("Invalid Spalding population rank=%d wall=(%d,%d,%d) q=%d "
                 "f=%g even=%d\n",
                 rank, i, j, k, dir.opposite, value, int(old_step_even));
        return;
      }
      if (old_step_even)
        output(i + dir.x, j + normal, k + dir.z, dir.q) = stored;
      else
        output(i, j, k, dir.opposite) = stored;
    }
  });
  int failure = 0;
  Gpu::copy(Gpu::deviceToHost, m_failure.begin(), m_failure.end(), &failure);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !failure, "Spalding wall update failed. See GPU location and inputs.");
}
} // namespace lbm3d
