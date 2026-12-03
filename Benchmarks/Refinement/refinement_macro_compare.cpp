#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int coarse_width = 64;
constexpr int reference_width = 512;
constexpr int components = 4;
constexpr int level_count = 4;
constexpr int interface_band = 16;
constexpr double initial_density_signal_rms =
    3.0 * 0.02 * 0.02 / 16.0 * 2.1213203435596425732;
constexpr std::size_t patch_cells =
    std::size_t(coarse_width) * coarse_width * coarse_width;
constexpr std::array<int, level_count> patch_origins{0, 32, 96, 224};

struct Bounds {
  int lower;
  int upper;
};

constexpr std::array<Bounds, 3> finest_regions{
    Bounds{128, 383}, Bounds{192, 319}, Bounds{224, 287}};

struct Patch {
  int origin;
  std::vector<double> values;

  explicit Patch(int patch_origin)
      : origin(patch_origin), values(components * patch_cells, 0.0) {}

  double Get(int component, int x, int y, int z) const {
    int const i = x - origin;
    int const j = y - origin;
    int const k = z - origin;
    if (i < 0 || i >= coarse_width || j < 0 || j >= coarse_width || k < 0 ||
        k >= coarse_width) {
      throw std::runtime_error("Composite lookup lies outside a level patch");
    }
    std::size_t const index =
        (std::size_t(k) * coarse_width + j) * coarse_width + i;
    return values[component * patch_cells + index];
  }
};

void ReadExact(std::FILE* stream, void* destination, std::size_t bytes) {
  if (std::fread(destination, 1, bytes, stream) != bytes) {
    throw std::runtime_error("Macro FIFO ended before the expected field data");
  }
}

Patch ReadPatch(std::FILE* stream, int origin) {
  Patch patch(origin);
  std::vector<unsigned char> seen(patch_cells, 0);
  int box_count = 0;
  ReadExact(stream, &box_count, sizeof(box_count));
  if (box_count <= 0 || box_count > 4096) {
    throw std::runtime_error("Invalid patch box count in macro FIFO");
  }
  std::size_t visited = 0;
  for (int box = 0; box < box_count; ++box) {
    std::array<int, 6> bounds{};
    ReadExact(stream, bounds.data(), sizeof(bounds));
    int const nx = bounds[3] - bounds[0] + 1;
    int const ny = bounds[4] - bounds[1] + 1;
    int const nz = bounds[5] - bounds[2] + 1;
    if (nx <= 0 || ny <= 0 || nz <= 0 || bounds[0] < origin ||
        bounds[1] < origin || bounds[2] < origin ||
        bounds[3] >= origin + coarse_width ||
        bounds[4] >= origin + coarse_width ||
        bounds[5] >= origin + coarse_width) {
      throw std::runtime_error("Patch box exceeds its expected 64-cell region");
    }
    std::size_t const cells = std::size_t(nx) * ny * nz;
    std::vector<double> packed(components * cells);
    ReadExact(stream, packed.data(), packed.size() * sizeof(double));
    for (int z = bounds[2]; z <= bounds[5]; ++z) {
      for (int y = bounds[1]; y <= bounds[4]; ++y) {
        for (int x = bounds[0]; x <= bounds[3]; ++x) {
          std::size_t const local =
              (std::size_t(z - origin) * coarse_width + y - origin) *
                  coarse_width +
              x - origin;
          std::size_t const box_local =
              (std::size_t(z - bounds[2]) * ny + y - bounds[1]) * nx + x -
              bounds[0];
          if (seen[local] != 0) {
            throw std::runtime_error("Overlapping patch boxes in macro FIFO");
          }
          seen[local] = 1;
          for (int component = 0; component < components; ++component) {
            patch.values[component * patch_cells + local] =
                packed[component * cells + box_local];
          }
        }
      }
    }
    visited += cells;
  }
  if (visited != patch_cells) {
    throw std::runtime_error("Macro FIFO does not cover the 64-cell patch");
  }
  return patch;
}

bool OnInterface(int x, int y, int z, Bounds bounds) {
  int const lo = bounds.lower;
  int const hi = bounds.upper;
  if (x < lo - interface_band || x > hi + interface_band ||
      y < lo - interface_band || y > hi + interface_band ||
      z < lo - interface_band || z > hi + interface_band) {
    return false;
  }
  bool const inside =
      x >= lo && x <= hi && y >= lo && y <= hi && z >= lo && z <= hi;
  if (!inside) {
    return true;
  }
  int const depth = std::min({x - lo, hi - x, y - lo, hi - y, z - lo, hi - z});
  return depth < interface_band;
}

struct ErrorSums {
  std::size_t cells = 0;
  long double density_refined_squared = 0.0;
  long double density_coarse_squared = 0.0;
  long double density_signal_squared = 0.0;
  long double velocity_refined_squared = 0.0;
  long double velocity_coarse_squared = 0.0;
  long double velocity_signal_squared = 0.0;

  void Add(std::array<double, components> const& refined,
           std::array<double, components> const& coarse,
           std::array<double, components> const& reference) {
    ++cells;
    double const refined_density_error = refined[0] - reference[0];
    double const coarse_density_error = coarse[0] - reference[0];
    double const density_signal = reference[0] - 1.0;
    density_refined_squared += refined_density_error * refined_density_error;
    density_coarse_squared += coarse_density_error * coarse_density_error;
    density_signal_squared += density_signal * density_signal;
    for (int component = 1; component < components; ++component) {
      double const refined_error = refined[component] - reference[component];
      double const coarse_error = coarse[component] - reference[component];
      velocity_refined_squared += refined_error * refined_error;
      velocity_coarse_squared += coarse_error * coarse_error;
      velocity_signal_squared += reference[component] * reference[component];
    }
  }

  void Write(std::ostream& output) const {
    if (cells == 0 || density_coarse_squared <= 0.0 ||
        velocity_coarse_squared <= 0.0 || density_signal_squared <= 0.0 ||
        velocity_signal_squared <= 0.0) {
      throw std::runtime_error("An error zone has no reference signal");
    }
    auto const rms = [this](long double squared) {
      return std::sqrt(static_cast<double>(squared / cells));
    };
    double const density_rms = rms(density_refined_squared);
    double const coarse_density_rms = rms(density_coarse_squared);
    double const density_signal_rms = rms(density_signal_squared);
    double const velocity_rms = rms(velocity_refined_squared);
    double const coarse_velocity_rms = rms(velocity_coarse_squared);
    double const velocity_signal_rms = rms(velocity_signal_squared);
    output << "{\"cells\":" << cells << ",\"density_rms\":" << density_rms
           << ",\"baseline_density_rms\":" << coarse_density_rms
           << ",\"density_ratio_to_coarse\":"
           << density_rms / coarse_density_rms
           << ",\"density_signal_rms\":" << density_signal_rms
           << ",\"density_relative_to_signal\":"
           << density_rms / density_signal_rms
           << ",\"density_relative_to_initial_signal\":"
           << density_rms / initial_density_signal_rms
           << ",\"velocity_rms\":" << velocity_rms
           << ",\"baseline_velocity_rms\":" << coarse_velocity_rms
           << ",\"velocity_ratio_to_coarse\":"
           << velocity_rms / coarse_velocity_rms
           << ",\"velocity_signal_rms\":" << velocity_signal_rms
           << ",\"velocity_relative_to_signal\":"
           << velocity_rms / velocity_signal_rms << '}';
  }
};

std::array<ErrorSums, 4>
CompareReference(std::FILE* stream,
                 std::array<Patch, level_count> const& levels,
                 Patch const& coarse) {
  int box_count = 0;
  ReadExact(stream, &box_count, sizeof(box_count));
  if (box_count <= 0 || box_count > 4096) {
    throw std::runtime_error("Invalid full-fine box count");
  }
  std::array<int, reference_width> axis_level{};
  for (int coordinate = 0; coordinate < reference_width; ++coordinate) {
    for (int level = 1; level < level_count; ++level) {
      auto const region = finest_regions[level - 1];
      if (coordinate >= region.lower && coordinate <= region.upper) {
        axis_level[coordinate] = level;
      } else {
        break;
      }
    }
  }
  std::array<ErrorSums, 4> sums{};
  std::size_t visited = 0;
  for (int box = 0; box < box_count; ++box) {
    std::array<int, 6> bounds{};
    ReadExact(stream, bounds.data(), sizeof(bounds));
    int const nx = bounds[3] - bounds[0] + 1;
    int const ny = bounds[4] - bounds[1] + 1;
    int const nz = bounds[5] - bounds[2] + 1;
    if (nx <= 0 || ny <= 0 || nz <= 0 || bounds[0] < 0 || bounds[1] < 0 ||
        bounds[2] < 0 || bounds[3] >= reference_width ||
        bounds[4] >= reference_width || bounds[5] >= reference_width) {
      throw std::runtime_error("Full-fine box exceeds the 512-cell domain");
    }
    std::size_t const cells = std::size_t(nx) * ny * nz;
    std::vector<double> packed(components * cells);
    ReadExact(stream, packed.data(), packed.size() * sizeof(double));
    for (int z = bounds[2]; z <= bounds[5]; ++z) {
      for (int y = bounds[1]; y <= bounds[4]; ++y) {
        for (int x = bounds[0]; x <= bounds[3]; ++x) {
          std::size_t const box_local =
              (std::size_t(z - bounds[2]) * ny + y - bounds[1]) * nx + x -
              bounds[0];
          std::array<double, components> reference{};
          std::array<double, components> refined{};
          std::array<double, components> baseline{};
          int const active_level =
              std::min({axis_level[x], axis_level[y], axis_level[z]});
          int const factor = 8 >> active_level;
          for (int component = 0; component < components; ++component) {
            reference[component] = packed[component * cells + box_local];
            refined[component] = levels[active_level].Get(
                component, x / factor, y / factor, z / factor);
            baseline[component] = coarse.Get(component, x / 8, y / 8, z / 8);
            if (!std::isfinite(reference[component]) ||
                !std::isfinite(refined[component]) ||
                !std::isfinite(baseline[component])) {
              throw std::runtime_error("Non-finite macro field in comparison");
            }
          }
          if (reference[0] <= 0.0 || refined[0] <= 0.0 || baseline[0] <= 0.0) {
            throw std::runtime_error("Nonpositive density in macro comparison");
          }
          sums[0].Add(refined, baseline, reference);
          for (int interface = 1; interface < 4; ++interface) {
            if (OnInterface(x, y, z, finest_regions[interface - 1])) {
              sums[interface].Add(refined, baseline, reference);
            }
          }
        }
      }
    }
    visited += cells;
  }
  if (visited !=
          std::size_t(reference_width) * reference_width * reference_width ||
      std::fgetc(stream) != EOF) {
    throw std::runtime_error("Full-fine FIFO has missing or excess cells");
  }
  return sums;
}

} // namespace

int main(int argc, char* argv[]) {
  try {
    if (argc != 2) {
      throw std::runtime_error(
          "Usage: refinement_macro_compare FULL_FINE_FIFO");
    }
    std::array<Patch, level_count> levels{
        Patch(patch_origins[0]), Patch(patch_origins[1]),
        Patch(patch_origins[2]), Patch(patch_origins[3])};
    for (int level = 0; level < level_count; ++level) {
      levels[level] = ReadPatch(stdin, patch_origins[level]);
    }
    Patch const coarse = ReadPatch(stdin, 0);
    if (std::fgetc(stdin) != EOF) {
      throw std::runtime_error("Unexpected hierarchy/coarse macro input");
    }
    std::FILE* stream = std::fopen(argv[1], "rb");
    if (stream == nullptr) {
      throw std::runtime_error("Cannot open full-fine macro FIFO");
    }
    auto const sums = CompareReference(stream, levels, coarse);
    std::fclose(stream);
    std::cout << std::setprecision(17) << '{';
    for (int zone = 0; zone < 4; ++zone) {
      if (zone != 0) {
        std::cout << ',';
      }
      std::cout << '"' << (zone == 0 ? "global" : "interface")
                << (zone == 0 ? "" : std::to_string(zone)) << "\":";
      sums[zone].Write(std::cout);
    }
    std::cout << "}\n";
  } catch (std::exception const& error) {
    std::cerr << error.what() << '\n';
    return 2;
  }
}
