#include <D3Q19.H>
#include <VolumetricTransfer.H>

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_Print.H>

#include <array>
#include <cmath>
#include <vector>

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    constexpr int directions = lbm3d::d3q19::ndir;
    std::array<amrex::Real, directions> coarse{};
    amrex::Real coarse_mass = 0.0;
    std::array<amrex::Real, 3> coarse_momentum{};
    amrex::Real fine_mass = 0.0;
    std::array<amrex::Real, 3> fine_momentum{};
    for (int q = 0; q < directions; ++q) {
      coarse[q] = 0.02 + 0.001 * q;
      amrex::Real const gradient_x = 0.003 * (q % 3 - 1);
      amrex::Real const gradient_y = 0.002 * (q % 5 - 2);
      amrex::Real const gradient_z = 0.001 * (q % 7 - 3);
      amrex::Real children[8];
      for (int child = 0; child < 8; ++child) {
        int const x = child & 1;
        int const y = (child >> 1) & 1;
        int const z = (child >> 2) & 1;
        children[child] = lbm3d::volumetric::Explode(
            coarse[q], gradient_x, gradient_y, gradient_z, x, y, z);
        AMREX_ALWAYS_ASSERT(children[child] > 0.0);
        fine_mass += children[child] * 0.125;
        fine_momentum[0] += children[child] * 0.125 * lbm3d::d3q19::cx[q];
        fine_momentum[1] += children[child] * 0.125 * lbm3d::d3q19::cy[q];
        fine_momentum[2] += children[child] * 0.125 * lbm3d::d3q19::cz[q];
      }
      AMREX_ALWAYS_ASSERT(
          std::abs(lbm3d::volumetric::Coalesce(children) - coarse[q]) < 1.e-15);
      coarse_mass += coarse[q];
      coarse_momentum[0] += coarse[q] * lbm3d::d3q19::cx[q];
      coarse_momentum[1] += coarse[q] * lbm3d::d3q19::cy[q];
      coarse_momentum[2] += coarse[q] * lbm3d::d3q19::cz[q];
    }
    AMREX_ALWAYS_ASSERT(std::abs(fine_mass - coarse_mass) < 1.e-14);
    for (int d = 0; d < 3; ++d) {
      AMREX_ALWAYS_ASSERT(std::abs(fine_momentum[d] - coarse_momentum[d]) <
                          1.e-14);
    }

    amrex::Real strong_x = 0.08;
    amrex::Real strong_y = -0.04;
    amrex::Real strong_z = 0.02;
    AMREX_ALWAYS_ASSERT(lbm3d::volumetric::LimitSlopesForPositiveChildren(
        0.01, strong_x, strong_y, strong_z));
    AMREX_ALWAYS_ASSERT(std::abs(strong_x / 0.08 - strong_y / -0.04) < 1.e-15 &&
                        std::abs(strong_y / -0.04 - strong_z / 0.02) < 1.e-15);
    amrex::Real limited_children[8];
    for (int child = 0; child < 8; ++child) {
      limited_children[child] = lbm3d::volumetric::Explode(
          0.01, strong_x, strong_y, strong_z, child & 1, (child >> 1) & 1,
          (child >> 2) & 1);
      AMREX_ALWAYS_ASSERT(limited_children[child] >= 0.01 * 1.e-6 * 0.9);
    }
    AMREX_ALWAYS_ASSERT(std::abs(lbm3d::volumetric::Coalesce(limited_children) -
                                 0.01) < 1.e-16);
    amrex::Real smooth_x = 0.003;
    amrex::Real smooth_y = -0.002;
    amrex::Real smooth_z = 0.001;
    AMREX_ALWAYS_ASSERT(!lbm3d::volumetric::LimitSlopesForPositiveChildren(
        0.03, smooth_x, smooth_y, smooth_z));
    AMREX_ALWAYS_ASSERT(smooth_x == 0.003 && smooth_y == -0.002 &&
                        smooth_z == 0.001);
    amrex::Gpu::DeviceVector<amrex::Real> device_slopes(4);
    amrex::Real* limited = device_slopes.data();
    amrex::ParallelFor(1, [=] AMREX_GPU_DEVICE(int) noexcept {
      amrex::Real x = 0.08;
      amrex::Real y = -0.04;
      amrex::Real z = 0.02;
      bool const triggered =
          lbm3d::volumetric::LimitSlopesForPositiveChildren(0.01, x, y, z);
      limited[0] = x;
      limited[1] = y;
      limited[2] = z;
      limited[3] = triggered ? 1.0 : 0.0;
    });
    std::array<amrex::Real, 4> host_slopes{};
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, device_slopes.begin(),
                     device_slopes.end(), host_slopes.begin());
    AMREX_ALWAYS_ASSERT(host_slopes[0] == strong_x &&
                        host_slopes[1] == strong_y &&
                        host_slopes[2] == strong_z && host_slopes[3] == 1.0);

    // Two fine advections must equal one coarse advection for every D3Q19
    // direction, including diagonals. The test wraps a periodic 4^3 domain,
    // so every particle has a destination.
    constexpr int coarse_width = 4;
    constexpr int fine_width = 2 * coarse_width;
    auto index = [](int x, int y, int z, int width) {
      return (z * width + y) * width + x;
    };
    auto wrap = [](int coordinate, int width) {
      return (coordinate + width) % width;
    };
    std::vector<std::array<amrex::Real, directions>> coarse_field(
        coarse_width * coarse_width * coarse_width);
    std::vector<std::array<amrex::Real, directions>> fine_field(
        fine_width * fine_width * fine_width);
    std::vector<std::array<amrex::Real, directions>> streamed(
        fine_field.size());
    for (int z = 0; z < coarse_width; ++z) {
      for (int y = 0; y < coarse_width; ++y) {
        for (int x = 0; x < coarse_width; ++x) {
          int const coarse_cell = index(x, y, z, coarse_width);
          for (int q = 0; q < directions; ++q) {
            amrex::Real const population =
                0.02 + 0.0001 * (coarse_cell * directions + q);
            coarse_field[coarse_cell][q] = population;
            for (int oz = 0; oz < 2; ++oz) {
              for (int oy = 0; oy < 2; ++oy) {
                for (int ox = 0; ox < 2; ++ox) {
                  int const fine_cell =
                      index(2 * x + ox, 2 * y + oy, 2 * z + oz, fine_width);
                  fine_field[fine_cell][q] = lbm3d::volumetric::Explode(
                      population, 0.0, 0.0, 0.0, ox, oy, oz);
                }
              }
            }
          }
        }
      }
    }
    for (int substep = 0; substep < 2; ++substep) {
      for (int z = 0; z < fine_width; ++z) {
        for (int y = 0; y < fine_width; ++y) {
          for (int x = 0; x < fine_width; ++x) {
            int const source = index(x, y, z, fine_width);
            for (int q = 0; q < directions; ++q) {
              int const destination =
                  index(wrap(x + lbm3d::d3q19::cx[q], fine_width),
                        wrap(y + lbm3d::d3q19::cy[q], fine_width),
                        wrap(z + lbm3d::d3q19::cz[q], fine_width), fine_width);
              streamed[destination][q] = fine_field[source][q];
            }
          }
        }
      }
      fine_field.swap(streamed);
    }
    for (int z = 0; z < coarse_width; ++z) {
      for (int y = 0; y < coarse_width; ++y) {
        for (int x = 0; x < coarse_width; ++x) {
          for (int q = 0; q < directions; ++q) {
            amrex::Real children[8];
            for (int child = 0; child < 8; ++child) {
              int const ox = child & 1;
              int const oy = (child >> 1) & 1;
              int const oz = (child >> 2) & 1;
              children[child] = fine_field[index(2 * x + ox, 2 * y + oy,
                                                 2 * z + oz, fine_width)][q];
            }
            int const source = index(
                wrap(x - lbm3d::d3q19::cx[q], coarse_width),
                wrap(y - lbm3d::d3q19::cy[q], coarse_width),
                wrap(z - lbm3d::d3q19::cz[q], coarse_width), coarse_width);
            AMREX_ALWAYS_ASSERT(std::abs(lbm3d::volumetric::Coalesce(children) -
                                         coarse_field[source][q]) < 1.e-15);
          }
        }
      }
    }
    amrex::Gpu::DeviceVector<amrex::Real> device_children(8 * directions);
    amrex::Real* device_values = device_children.data();
    amrex::ParallelFor(8 * directions, [=] AMREX_GPU_DEVICE(
                                           int entry) noexcept {
      int const q = entry / 8;
      int const child = entry % 8;
      device_values[entry] = lbm3d::volumetric::Explode(
          0.02 + 0.001 * q, 0.003 * (q % 3 - 1), 0.002 * (q % 5 - 2),
          0.001 * (q % 7 - 3), child & 1, (child >> 1) & 1, (child >> 2) & 1);
    });
    std::array<amrex::Real, 8 * directions> host_children{};
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, device_children.begin(),
                     device_children.end(), host_children.begin());
    for (int q = 0; q < directions; ++q) {
      amrex::Real children[8];
      for (int child = 0; child < 8; ++child) {
        children[child] = host_children[8 * q + child];
      }
      AMREX_ALWAYS_ASSERT(
          std::abs(lbm3d::volumetric::Coalesce(children) - coarse[q]) < 1.e-15);
    }
    amrex::Print() << "VOLUMETRIC_TRANSFER_PASS\n";
  }
  amrex::Finalize();
}
