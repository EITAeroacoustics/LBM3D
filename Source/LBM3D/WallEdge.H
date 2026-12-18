#ifndef LBM3D_WALL_EDGE_H_
#define LBM3D_WALL_EDGE_H_
#include "Distribution.H"
#include "D3Q19.H"
#include <cstring>

namespace lbm3d::wall_edge {
// One message per neighbor, with no padding between the stored AA
// population and the matching tangential FP64 stress component.
static_assert(sizeof(int) == 4 && sizeof(amrex::Real) == 8);
inline constexpr int population_words = sizeof(Population) / sizeof(int);
inline constexpr int edge_words =
    population_words + sizeof(amrex::Real) / sizeof(int);

template <class T>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE T Unpack(
    amrex::Array4<int const> const& strip, int i, int lane, int k, int start) {
  constexpr int count = sizeof(T) / sizeof(int);
  int words[count];
  for (int c = 0; c < count; ++c)
    words[c] = strip(i, lane, k, start + c);
  T result;
  memcpy(&result, words, sizeof(T));
  return result;
}

// Interpolate at the two adjacent faces and average back to the receiver.
// Same fixed order for local and remote data, independent of the block map.
template <class Edges>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE amrex::GpuArray<amrex::Real, 2>
CenteredStress(amrex::Array4<amrex::Real const> const& stress,
               Edges const& arrived, int face, int side, int i, int j,
               int k) noexcept {
  constexpr auto dirs = d3q19::outgoing_face_directions;
  constexpr auto cx = d3q19::cx;
  constexpr auto cz = d3q19::cz;
  amrex::Real neighbor[4]{};
  for (int a = 0; a < 4; ++a) {
    int const q = dirs[2 + side][a + 1];
    int const x = i + cx[q], z = k + cz[q];
    int const axis = cx[q] == 0 ? 1 : 0;
    int const slot = 2 * axis + (cx[q] + cz[q] > 0);
    neighbor[slot] =
        stress.contains(x, j, z)
            ? stress(x, j, z, axis)
            : Unpack<amrex::Real>(arrived[4 * face + a], i, 4 * side + a, k,
                                  population_words);
  }
  return {0.25 * (neighbor[0] + 2 * stress(i, j, k, 0) + neighbor[1]),
          0.25 * (neighbor[2] + 2 * stress(i, j, k, 1) + neighbor[3])};
}
} // namespace lbm3d::wall_edge
#endif
