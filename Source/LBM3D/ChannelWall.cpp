#include "ChannelWall.H"
#include "PhysicalPopulations.H"
#include "WallLaw.H"
#include "WallEdge.H"

#include <AMReX_BoxList.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>
#include <array>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

using namespace amrex;

namespace lbm3d {
namespace {
using wall_edge::edge_words;
using wall_edge::population_words;
using wall_edge::Unpack;
struct WallLink {
  int q, opposite, x, z;
};

// For an incoming population opposite q, the supplying outgoing link
// retains q's normal and reverses only its tangential components.
constexpr std::array<WallLink, 10> WallLinks(bool source) {
  std::array<WallLink, 10> links{};
  for (int index = 0; index < 10; ++index) {
    int const direction =
        d3q19::outgoing_face_directions[2 + index / 5][index % 5];
    int const q =
        source ? d3q19::specular_directions[1][d3q19::opposite[direction]]
               : direction;
    links[index] = {q, d3q19::opposite[q], d3q19::cx[q], d3q19::cz[q]};
  }
  return links;
}
AMREX_GPU_DEVICE AMREX_FORCE_INLINE bool
StoreWallLink(Array4<Population> const& output, int i, int j, int k,
              WallLink dir, int normal, Real weight, Real value,
              bool old_step_even, int* failed, int rank) noexcept {
  auto const stored = EncodePopulation(value, weight);
  if (!(DecodePopulation(stored, weight) > 0 && std::isfinite(stored))) {
    if (Gpu::Atomic::CAS(failed, 0, 1) == 0)
      printf("Invalid wall population rank=%d wall=(%d,%d,%d) q=%d "
             "f=%g even=%d\n",
             rank, i, j, k, dir.opposite, value, int(old_step_even));
    return false;
  }
  if (old_step_even)
    output(i + dir.x, j + normal, k + dir.z, dir.q) = stored;
  else
    output(i, j, k, dir.opposite) = stored;
  return true;
}
} // namespace

ChannelWall::ChannelWall(int layer, Real nu, WallLawParameters law,
                         WallReflection reflection)
    : m_centered(reflection == WallReflection::ShiftedCentered), m_law(law),
      m_layer(layer), m_nu(nu) {}

void ChannelWall::Define(DistributionFab& state, Geometry const& geometry,
                         Real dx) {
  auto const& domain = geometry.Domain();
  m_distance = (m_layer - 0.5) * dx;
  m_low = domain.smallEnd(1);
  auto const& boxes = state.boxArray();
  auto const& owners = state.DistributionMap();
  BoxList patches, remote_patches;
  Vector<int> remote_owners, remote_boxes, targets, source_boxes, target_boxes;
  std::vector<std::pair<int, Box>> samples;
  for (int side : {0, 1}) {
    int const offset = (side == 0 ? 1 : -1) * (m_layer - 1);
    auto const plane = detail::BoundaryFace(domain, 2 + side);
    for (auto const& [target, surface] : boxes.intersections(plane)) {
      Box sampled = surface;
      sampled.shift(1, offset);
      samples.clear();
      if (offset == 0 || boxes[target].contains(sampled))
        samples.emplace_back(target, sampled);
      else
        boxes.intersections(sampled, samples);
      for (auto const& [source, overlap] : samples) {
        Box patch = overlap;
        patch.shift(1, -offset);
        patches.push_back(patch);
        target_boxes.push_back(target);
        targets.push_back(owners[target]);
        // Only a sample in a different box needs a separate source map.
        // Its preceding patches all use their target boxes.
        if (source_boxes.empty()) {
          if (source == target)
            continue;
          source_boxes.assign(target_boxes.begin(), target_boxes.end() - 1);
        }
        if (owners[source] == owners[target]) {
          source_boxes.push_back(source);
        } else {
          source_boxes.push_back(-1);
          remote_patches.push_back(patch);
          remote_owners.push_back(owners[source]);
          remote_boxes.push_back(source);
        }
      }
    }
  }
  BoxArray const faces(std::move(patches));
  // Colocated patches write directly to the final wall. Only remote
  // patches need a separate source field before the sparse ParallelCopy.
  DistributionMapping const target_map(std::move(targets));
  m_stress.define(faces, target_map, 2, 0);
  m_remote = !remote_boxes.empty();
  if (m_remote)
    m_outgoing.define(BoxArray(std::move(remote_patches)),
                      DistributionMapping(std::move(remote_owners)), 2, 0);
  // The two face layouts may have different local orderings. Keep only
  // the corresponding local distribution index for each owned face.
  auto map_faces = [&](MultiFab const& surface, Vector<int> const& indices,
                       detail::BoundaryPlan<int>& mapping) {
    std::vector<int> local;
    local.reserve(surface.local_size());
    for (int index : surface.IndexArray()) {
      if (indices[index] < 0) {
        local.push_back(-1);
        continue;
      }
      int const box = state.localindex(indices[index]);
      AMREX_ALWAYS_ASSERT(box >= 0);
      local.push_back(box);
    }
    mapping.Upload(local);
  };
  map_faces(m_stress, target_boxes, m_target);
  if (!source_boxes.empty())
    map_faces(m_stress, source_boxes, m_source);
  if (m_remote)
    map_faces(m_outgoing, remote_boxes, m_remote_source);
  if (m_centered) {
    // Each tangential direction gets one lane per wall. The lane is a
    // communication label, not a physical y index. Shift sender boxes into
    // receiver coordinates so ParallelCopy can route periodic edge strips.
    m_high = domain.bigEnd(1);
    m_period = geometry.periodicity();
    BoxList send, receive;
    Vector<int> edge_owners;
    for (int face = 0; face < faces.size(); ++face) {
      int const side = faces[face].smallEnd(1) == m_low ? 0 : 1;
      for (int lane = 0; lane < 4; ++lane) {
        int const q = d3q19::outgoing_face_directions[2 + side][lane + 1];
        int const axis = d3q19::cx[q] == 0 ? 2 : 0;
        int const delta = d3q19::cx[q] + d3q19::cz[q];
        Box edge = faces[face];
        edge.setRange(1, 4 * side + lane);
        int const lo = edge.smallEnd(axis), hi = edge.bigEnd(axis);
        edge.setRange(axis, delta > 0 ? hi : lo);
        receive.push_back(edge);
        edge.setRange(axis, delta > 0 ? lo - 1 : hi + 1);
        send.push_back(edge);
        edge_owners.push_back(target_map[face]);
      }
    }
    DistributionMapping const edge_map(std::move(edge_owners));
    m_send.define(BoxArray(std::move(send)), edge_map, edge_words, 0);
    m_arrival.define(BoxArray(std::move(receive)), edge_map, edge_words, 0);
    auto const& local_faces = m_stress.IndexArray();
    for (int edge = 0; edge < m_send.local_size(); ++edge) {
      AMREX_ALWAYS_ASSERT(m_send.IndexArray()[edge] ==
                          4 * local_faces[edge / 4] + edge % 4);
      AMREX_ALWAYS_ASSERT(m_arrival.IndexArray()[edge] ==
                          m_send.IndexArray()[edge]);
    }
  }
  m_failure.resize(1, amrex::GrowthStrategy::Exact);
  int const clear = 0;
  Gpu::copy(Gpu::hostToDevice, &clear, &clear + 1, m_failure.begin());
}

void ChannelWall::Sample(DistributionFab const& state,
                         PhysicalPopulationReader const& reader) {
  auto const arrays = state.const_arrays();
  m_sampled = true;
  PlanarWallLaw const law{m_law};
  auto const nu = m_nu, distance = m_distance;
  auto* failed = m_failure.data();
  int const rank = ParallelDescriptor::MyProc();

  int const low = m_low, offset_cells = m_layer - 1;
  auto sample = [&](MultiFab& field, int const* sources) {
    auto const stresses = field.arrays();
    ParallelFor(field, [=] AMREX_GPU_DEVICE(int face, int i, int j,
                                            int k) noexcept {
      int const local = sources[face];
      if (local < 0)
        return;
      auto const& input = arrays[local];
      auto const& stress = stresses[face];
      int const offset = j == low ? offset_cells : -offset_cells;
      auto const value =
          reader.ReadFixedMoments(input, local, i, j + offset, k);
      Real const speed = std::sqrt(value.ux * value.ux + value.uz * value.uz);
      auto const shear = law.Solve(speed, distance, nu, value.rho);
      if (!shear.converged || !std::isfinite(value.uy)) {
        if (Gpu::Atomic::CAS(failed, 0, 1) == 0)
          printf("Wall law solve failed rank=%d sample=(%d,%d,%d) rho=%g "
                 "speed=%g y=%g nu=%g\n",
                 rank, i, j + offset, k, value.rho, speed, distance, nu);
      }
      // A dt / V = 1 in lattice units. These are fluid impulses.
      Real const scale = speed > 0 ? -shear.stress_magnitude / speed : 0;
      stress(i, j, k, 0) = scale * value.ux;
      stress(i, j, k, 1) = scale * value.uz;
    });
  };
  sample(m_stress, m_source.empty() ? m_target.data() : m_source.data());
  if (m_remote)
    sample(m_outgoing, m_remote_source.data());
  // AA may start on several streams and immediately overwrite old samples.
  Gpu::streamSynchronize();
  if (m_remote)
    m_stress.ParallelCopy(m_outgoing, 0, 0, 2);
}

void ChannelWall::Apply(DistributionFab& state, bool old_step_even) {
  auto const arrays = state.arrays();
  auto const& stresses = m_stress;
  auto* failed = m_failure.data();
  int const rank = ParallelDescriptor::MyProc();
  auto const* targets = m_target.data();
  auto const values = stresses.const_arrays();
  int const low = m_low;
  constexpr auto links = WallLinks(false);
  if (!m_centered) {
    ParallelFor(
        stresses, [=] AMREX_GPU_DEVICE(int face, int i, int j, int k) noexcept {
          auto const& output = arrays[targets[face]];
          auto const& stress = values[face];
          int const normal = j == low ? -1 : 1;
          Real outgoing[5];
          Real bx = stress(i, j, k, 0), bz = stress(i, j, k, 1);
          for (int link = 0; link < 5; ++link) {
            auto const dir = links[link + (normal < 0 ? 0 : 5)];
            auto const stored =
                old_step_even ? output(i, j, k, dir.opposite)
                              : output(i + dir.x, j + normal, k + dir.z, dir.q);
            outgoing[link] =
                DecodePopulation(stored, link == 0 ? 1. / 18 : 1. / 36);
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
            if (!StoreWallLink(output, i, j, k, dir, normal, weight, value,
                               old_step_even, failed, rank))
              return;
          }
        });
  } else {
    constexpr auto reflected = WallLinks(true);
    int const high = m_high;
    auto const send = m_send.arrays();
    ParallelFor(m_send, [=] AMREX_GPU_DEVICE(int edge, int i, int lane,
                                             int k) noexcept {
      int const normal = lane < 4 ? -1 : 1;
      int const j = lane < 4 ? low : high;
      auto const src = reflected[(lane < 4 ? 0 : 5) + lane % 4 + 1];
      auto const& output = arrays[targets[edge / 4]];
      Population const outgoing =
          old_step_even ? output(i - src.x, j, k - src.z, src.opposite)
                        : output(i, j + normal, k, src.q);
      Real const shear =
          values[edge / 4](i - src.x, j, k - src.z, src.x == 0 ? 1 : 0);
      int words[edge_words];
      memcpy(words, &outgoing, sizeof(outgoing));
      memcpy(words + population_words, &shear, sizeof(shear));
      for (int c = 0; c < edge_words; ++c)
        send[edge](i, lane, k, c) = words[c];
    });
    Gpu::streamSynchronize();
    m_arrival.ParallelCopy(m_send, 0, 0, edge_words, 0, 0, m_period);
    auto const arrived = m_arrival.const_arrays();
    ParallelFor(
        stresses, [=] AMREX_GPU_DEVICE(int face, int i, int j, int k) noexcept {
          auto const& output = arrays[targets[face]];
          auto const& stress = values[face];
          int const normal = j == low ? -1 : 1;
          int const side = j == low ? 0 : 1;
          auto const shear =
              wall_edge::CenteredStress(stress, arrived, face, side, i, j, k);
          Real const tx = shear[0], tz = shear[1];
          for (int link = 0; link < 5; ++link) {
            auto const dir = links[link + 5 * side];
            auto const src = reflected[link + 5 * side];
            int const x = i + dir.x, z = k + dir.z;
            // Outgoing slots and returned slots are disjoint on both AA
            // parities. A face-local source needs no staging, even across CUDA
            // thread blocks.
            Population const outgoing =
                stress.contains(x, j, z)
                    ? (old_step_even ? output(x, j, z, src.opposite)
                                     : output(i, j + normal, k, src.q))
                    : Unpack<Population>(arrived[4 * face + link - 1], i,
                                         4 * side + link - 1, k, 0);
            Real const weight = link == 0 ? 1. / 18 : 1. / 36;
            Real const value = DecodePopulation(outgoing, weight) -
                               0.5 * (dir.x * tx + dir.z * tz);
            if (!StoreWallLink(output, i, j, k, dir, normal, weight, value,
                               old_step_even, failed, rank))
              return;
          }
        });
  }
  int failure = 0;
  Gpu::copy(Gpu::deviceToHost, m_failure.begin(), m_failure.end(), &failure);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !failure, std::string(PlanarWallLaw::name) +
                    " wall update failed. See GPU location and inputs.");
}
} // namespace lbm3d
