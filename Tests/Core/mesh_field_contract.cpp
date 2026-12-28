#include <ArchiveCollectives.H>
// Independent consumer: two frames, empty ranks, no solver or IBM dependency.
#include "GridStaging.H"
#include <cmath>
#include <initializer_list>
#include <limits>
#include <AMReX.H>
#include <array>
#include <string_view>
#include <span>
#include "MeshFile.H"

static_assert(
    lbm3d::case_io::FitsBroadcastText(std::numeric_limits<int>::max() - 2));
static_assert(
    !lbm3d::case_io::FitsBroadcastText(std::numeric_limits<int>::max() - 1));
static_assert(!lbm3d::case_io::FitsBroadcastText(
    std::numeric_limits<std::uintmax_t>::max()));

static_assert(lbm3d::FitsPlotfileExtrema(119304647));
static_assert(!lbm3d::FitsPlotfileExtrema(119304648));

namespace {
constexpr bool GridContract() {
  using namespace lbm3d;
  constexpr GridFields fields{};
  constexpr auto names = fields.ComponentNames();
  constexpr std::array<std::string_view, 9> expected{"rho",
                                                     "ux",
                                                     "uy",
                                                     "uz",
                                                     "fluid_fraction",
                                                     "cell_kind",
                                                     "fluid_valid",
                                                     "refinement_level",
                                                     "cell_width"};
  for (std::size_t i = 0; i < expected.size(); ++i)
    if (names[i] != expected[i])
      return false;
  struct {
    double rho, ux, uy, uz;
  } moments{1.25, -2., 3., -4.};
  struct {
    double fraction;
    unsigned char kind;
  } mask{0.75, 2};
  struct {
    constexpr double CellSize(int axis) const { return axis == 0 ? 0.125 : 0.; }
  } geometry;
  auto const values = GridFields::Components(moments, mask, 5, geometry);
  mask.kind = 1;
  moments = {};
  return std::string_view(fields.velocity.name) == "velocity" &&
         fields.velocity.components == 3 &&
         values == std::array{1.25, -2., 3., -4., 0.75, 2., 1., 5., 0.125} &&
         GridFields::Components(moments, mask, 5, geometry)[6] == 0.;
}
static_assert(GridContract());

void StagingContract() {
  using namespace lbm3d;
  using amrex::Box;
  using amrex::IntVect;
  Box domain(IntVect(-1, 0, 0), IntVect(0));
  amrex::RealBox bounds({0., 0., 0.}, {2., 1., 1.});
  amrex::Geometry coarse(domain, bounds, 0, {0, 0, 0});
  amrex::Geometry fine(amrex::refine(domain, 2), bounds, 0, {0, 0, 0});
  amrex::BoxArray boxes(domain), refined(fine.Domain());
  amrex::DistributionMapping mapping(amrex::Vector<int>{0});
  int const ids[]{0};
  VolumeLevel grids[]{{coarse, boxes, mapping, 3, 3., ids},
                      {fine, refined, mapping, 6, 3., ids}};
  int const rank = amrex::ParallelDescriptor::MyProc();
  constexpr auto bytes = 9 * sizeof(double);
  auto staging = [&](VolumeFormat format) {
    return detail::StagingBytes(grids, rank, format);
  };
  AMREX_ALWAYS_ASSERT(staging(VolumeFormat::Plotfile) ==
                      (rank ? 0 : 18 * bytes));
  AMREX_ALWAYS_ASSERT(staging(VolumeFormat::Cgns) == (rank ? 0 : 16 * bytes));
  AMREX_ALWAYS_ASSERT(staging(VolumeFormat::Xdmf) == 0);
  auto reject = [](auto run, std::string_view reason) {
    try {
      run();
    } catch (std::runtime_error const& e) {
      AMREX_ALWAYS_ASSERT(std::string_view(e.what()).find(reason) !=
                          std::string_view::npos);
      return;
    }
    AMREX_ALWAYS_ASSERT(false);
  };
  grids[1].step = 5;
  reject([&] { staging(VolumeFormat::Cgns); }, "refinement");
  grids[1].step = 6;
  grids[1].time = 2.5;
  reject([&] { staging(VolumeFormat::Plotfile); }, "time");

  // Emit two one-cell tiles in reverse order. Repeating the first tile
  // preserves the byte count while leaving the other cell unwritten.
  double const nan = std::numeric_limits<double>::quiet_NaN();
  Moments const values[]{{nan, nan, nan, nan}, {1.25, -2., 3., 4.}};
  double const fractions[]{0., .75};
  std::uint8_t const kinds[]{1, 2};
  auto pack = [&](std::initializer_list<int> order) {
    std::array<double, 18> scratch{};
    int completed = 0;
    auto sample = [&](auto const& emit) {
      if (rank)
        return;
      for (int i : order) {
        IntVect iv(i - 1, 0, 0);
        emit(VolumeTile{0,
                        0,
                        Box(iv, iv),
                        coarse,
                        {values + i, 1},
                        {fractions + i, 1},
                        {kinds + i, 1}});
      }
    };
    detail::PackVolume(
        std::span(grids).first(1), sample, rank,
        [&](int, int) { return scratch.data(); },
        [&](std::size_t n) {
          AMREX_ALWAYS_ASSERT(n == 2 && std::isnan(scratch[0]));
          AMREX_ALWAYS_ASSERT(scratch[1] == 1.25 && scratch[3] == -2.);
          AMREX_ALWAYS_ASSERT(scratch[9] == .75 && scratch[11] == 2.);
          AMREX_ALWAYS_ASSERT(scratch[12] == 0. && scratch[13] == 1.);
          ++completed;
        });
    AMREX_ALWAYS_ASSERT(completed == (rank == 0));
  };
  pack({1, 0});
  if (!rank) {
    reject([&] { pack({1, 1}); }, "Duplicate");
    reject([&] { pack({1}); }, "Incomplete");
  }
}
} // namespace

int main(int argc, char** argv) {
  amrex::Initialize(argc, argv);
  StagingContract();
  {
    using namespace lbm3d;
    bool const owner = amrex::ParallelDescriptor::IOProcessor();
    MeshRows points{owner ? 3 : 0, 0, 3, 3};
    MeshRows cells{owner ? 1 : 0, 0, 1, 1};
    MeshRows mixed{owner ? 5 : 0, 0, 5, 5};
    FieldBuffer<double> encoding;
    double const* first = nullptr;
    for (int step : {0, 1}) {
      MeshFile file("trial", 0.5 * step, step, "Triangle", 0, encoding);
      file.Topology(mixed, 1, [&](auto emit) {
        AMREX_ALWAYS_ASSERT(step == 0);
        if (owner)
          for (int value : {3, 3, 0, 1, 2})
            emit(value);
      });
      file.Points(points, [&](auto emit) {
        AMREX_ALWAYS_ASSERT(step == 0);
        if (owner) {
          emit(0., 0., 0.);
          emit(1., 0., 0.);
          emit(0., 1., 0.);
        }
      });
      file.Field(FieldDescriptor{"label", series::Scalar::Int32, 1,
                                 FieldLifetime::Static, FieldAssociation::Node},
                 points, [&](auto emit) {
                   AMREX_ALWAYS_ASSERT(step == 0);
                   if (owner)
                     for (int id : {7, 8, 9})
                       emit(id);
                 });
      file.Field(FieldDescriptor{"pressure_delta", series::Scalar::Float64, 1,
                                 FieldLifetime::PerFrame},
                 cells, [&](auto emit) {
                   if (owner)
                     emit(step + 0.25);
                 });
      double const sample = step + 0.75;
      file.ScalarField(
          FieldDescriptor{"borrowed", series::Scalar::Float64, 1,
                          FieldLifetime::PerFrame},
          cells, owner ? std::span(&sample, 1) : std::span<double const>{});
      // Only the owner supplies a batch. Empty ranks still participate
      // in both collective writes, including on the appended frame.
      struct Sample {
        double rho, ux, uy, uz;
      } value{step + 1., 2., -3., 4. + step};
      bool pending = owner;
      file.MomentFields(GridFields{}, cells, [&]() -> std::span<Sample const> {
        if (!pending)
          return {};
        pending = false;
        return {&value, 1};
      });
      file.Publish();
      if (step == 0)
        first = encoding.data();
      AMREX_ALWAYS_ASSERT(first && first == encoding.data());
    }
    if (owner)
      AMREX_ALWAYS_ASSERT(ScientificFile::FinishSeries("trial"));
  }
  amrex::Finalize();
  return 0;
}
