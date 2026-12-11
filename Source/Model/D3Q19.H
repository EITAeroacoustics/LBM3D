#ifndef LBM3D_D3Q19_H_
#define LBM3D_D3Q19_H_

#include <array>

namespace lbm3d::d3q19 {

constexpr int ndir = 19;
constexpr int weight_denominator = 36;
constexpr std::array<int, ndir> weight_numerators{12, 2, 2, 2, 2, 2, 2, 1, 1, 1,
                                                  1,  1, 1, 1, 1, 1, 1, 1, 1};
constexpr std::array<int, ndir> cx{0,  1, -1, 0, 0,  0, 0, 1, -1, 1,
                                   -1, 1, -1, 1, -1, 0, 0, 0, 0};
constexpr std::array<int, ndir> cy{0, 0, 0, 1, -1, 0, 0,  1, -1, -1,
                                   1, 0, 0, 0, 0,  1, -1, 1, -1};
constexpr std::array<int, ndir> cz{0, 0, 0,  0,  0, 1, -1, 0,  0, 0,
                                   0, 1, -1, -1, 1, 1, -1, -1, 1};
constexpr std::array<int, ndir> opposite{0, 2,  1,  4,  3,  6,  5,  8,  7, 10,
                                         9, 12, 11, 14, 13, 16, 15, 18, 17};
constexpr int tangential_directions_per_face = 4;

// For one outward face, return its axial direction followed by its four
// tangential diagonals in stencil order. An invalid stencil leaves -1 slots.
// For example, the y-min face returns {4, 8, 9, 16, 18}.
constexpr std::array<int, 1 + tangential_directions_per_face>
OutgoingFaceDirections(int normal_axis, int normal_sign) {
  std::array<int, 1 + tangential_directions_per_face> directions{};
  for (int& direction : directions) {
    direction = -1;
  }
  auto const invalid_directions = directions;
  int tangential_count = 0;
  for (int q = 0; q < ndir; ++q) {
    int const normal_velocity = normal_axis == 0   ? cx[q]
                                : normal_axis == 1 ? cy[q]
                                                   : cz[q];
    if (normal_velocity != normal_sign) {
      continue;
    }
    int const speed_squared = cx[q] * cx[q] + cy[q] * cy[q] + cz[q] * cz[q];
    if (speed_squared == 1) {
      directions[0] = q;
    } else if (speed_squared == 2) {
      if (tangential_count >= tangential_directions_per_face) {
        return invalid_directions;
      }
      directions[1 + tangential_count] = q;
      ++tangential_count;
    }
  }
  if (tangential_count != tangential_directions_per_face) {
    return invalid_directions;
  }
  return directions;
}

// Face order: x-min, x-max, y-min, y-max, z-min, z-max.
constexpr auto outgoing_face_directions = [] {
  std::array<std::array<int, 1 + tangential_directions_per_face>, 6> faces{};
  for (int axis = 0; axis < 3; ++axis) {
    faces[2 * axis] = OutgoingFaceDirections(axis, -1);
    faces[2 * axis + 1] = OutgoingFaceDirections(axis, 1);
  }
  return faces;
}();

constexpr bool ValidOutgoingFaceDirections() {
  for (auto const& face : outgoing_face_directions) {
    for (int direction : face) {
      if (direction < 0) {
        return false;
      }
    }
  }
  return true;
}

// Mirror one velocity component across a face. normal_axis is 0, 1 or 2;
// q is a D3Q19 direction index.
constexpr int SpecularDirection(int normal_axis, int q) {
  int const mirrored_x = normal_axis == 0 ? -cx[q] : cx[q];
  int const mirrored_y = normal_axis == 1 ? -cy[q] : cy[q];
  int const mirrored_z = normal_axis == 2 ? -cz[q] : cz[q];
  for (int p = 0; p < ndir; ++p) {
    if (cx[p] == mirrored_x && cy[p] == mirrored_y && cz[p] == mirrored_z) {
      return p;
    }
  }
  return -1;
}

constexpr auto specular_directions = [] {
  std::array<std::array<int, ndir>, 3> directions{};
  for (int axis = 0; axis < 3; ++axis) {
    for (int q = 0; q < ndir; ++q) {
      directions[axis][q] = SpecularDirection(axis, q);
    }
  }
  return directions;
}();

constexpr bool ValidSpecularDirections() {
  for (int axis = 0; axis < 3; ++axis) {
    for (int q = 0; q < ndir; ++q) {
      int const mirrored = specular_directions[axis][q];
      if (mirrored < 0 || specular_directions[axis][mirrored] != q ||
          weight_numerators[mirrored] != weight_numerators[q]) {
        return false;
      }
    }
  }
  return true;
}

constexpr bool ValidStencil() {
  int weight_sum = 0;
  for (int q = 0; q < ndir; ++q) {
    int const other = opposite[q];
    if (other < 0 || other >= ndir || opposite[other] != q ||
        cx[other] != -cx[q] || cy[other] != -cy[q] || cz[other] != -cz[q] ||
        weight_numerators[other] != weight_numerators[q] ||
        weight_numerators[q] <= 0) {
      return false;
    }
    int const speed_squared = cx[q] * cx[q] + cy[q] * cy[q] + cz[q] * cz[q];
    if ((q == 0 && speed_squared != 0) ||
        (q != 0 && (speed_squared == 0 || speed_squared > 2))) {
      return false;
    }
    int const expected_weight =
        speed_squared == 0 ? 12 : (speed_squared == 1 ? 2 : 1);
    if (weight_numerators[q] != expected_weight) {
      return false;
    }
    for (int p = 0; p < q; ++p) {
      if (cx[p] == cx[q] && cy[p] == cy[q] && cz[p] == cz[q]) {
        return false;
      }
    }
    weight_sum += weight_numerators[q];
  }
  return weight_sum == weight_denominator;
}
static_assert(ValidStencil(), "AA requires a valid D3Q19 stencil");
static_assert(ValidSpecularDirections(),
              "D3Q19 specular reflection must map every direction");
static_assert(ValidOutgoingFaceDirections(),
              "D3Q19 reflecting faces need one normal and four diagonals");

} // namespace lbm3d::d3q19

#endif
