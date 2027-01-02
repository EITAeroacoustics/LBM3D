#include "TestMesh.H"
#include <CaseData.H>
#include <PhysicalPopulations.H>

#include <InitialStateWriter.H>
#include <LBM3D.H>
#include <PostCollisionCellSampler.H>
#include <ReflectedPopulationGpu.H>
#include <ReflectedSampleIndex.H>
#include <ReflectedTargetRoutes.H>
#include <ReflectedPopulationGather.H>
#include "ReflectedPopulationReference.H"

#include <AMReX.H>

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using CellIndex = lbm3d::case_io::CellIndex;
using TransportSource = lbm3d::case_io::TransportSourceData;
using Gradient = lbm3d::case_io::GradientStencilData;
using CellValues = lbm3d::ibm::PostCollisionCellValues;

constexpr int incoming_direction = 7;

void CheckNear(double actual, double expected, double scale) {
  double const tolerance =
      1024.0 * std::numeric_limits<double>::epsilon() * scale;
  if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
    throw std::runtime_error("Reflected GPU and CPU populations differ.");
  }
}

CellIndex Offset(CellIndex cell, int axis) {
  ++cell[axis];
  return cell;
}

TransportSource TetrahedronSource(CellIndex const& cell, double scale) {
  // The 3D hit is x+y+z<=1 inside a unit cell, with normal (1,1,1).
  // V=1/6, M1_i=1/24, M2_ii=1/60, M2_ij=1/120.
  TransportSource source;
  source.source_cell = cell;
  source.incoming_direction = incoming_direction;
  source.fluid = {scale, {0.5 * scale, 0.5 * scale, 0.5 * scale}};
  source.hit = {scale / 6.0, {scale / 24.0, scale / 24.0, scale / 24.0}};
  source.hit_second_moment = {scale / 60.0, scale / 120.0, scale / 120.0,
                              scale / 60.0, scale / 120.0, scale / 60.0};
  CellIndex direct_cell = cell;
  ++direct_cell[0];
  ++direct_cell[1];
  // Split the hit by x>=y. The two halves have distinct centroids and route
  // to different target cells, while their moments sum to the full hit.
  lbm3d::case_io::TransportMoment const first_half{
      scale / 12.0, {scale / 32.0, scale / 96.0, scale / 48.0}};
  lbm3d::case_io::TransportMoment const second_half{
      scale / 12.0, {scale / 96.0, scale / 32.0, scale / 48.0}};
  source.targets = {
      {direct_cell,
       incoming_direction,
       {5.0 * scale / 6.0,
        {11.0 * scale / 24.0, 11.0 * scale / 24.0, 11.0 * scale / 24.0}}},
      {cell, lbm3d::d3q19::opposite[incoming_direction], first_half},
      {Offset(cell, 0), lbm3d::d3q19::opposite[incoming_direction],
       second_half}};
  return source;
}

Gradient TetrahedronGradient(CellIndex const& cell) {
  Gradient gradient;
  gradient.source_cell = cell;
  gradient.source_coefficient = {-1.0, -1.0, -1.0};
  for (int axis = 0; axis < 3; ++axis) {
    std::array<double, 3> coefficient{};
    coefficient[axis] = 1.0;
    gradient.neighbors.push_back({Offset(cell, axis), coefficient});
  }
  return gradient;
}

std::vector<CellIndex>
SampleCells(std::vector<TransportSource> const& sources) {
  std::vector<CellIndex> cells;
  for (auto const& source : sources) {
    cells.push_back(source.source_cell);
    for (int axis = 0; axis < 3; ++axis) {
      cells.push_back(Offset(source.source_cell, axis));
    }
  }
  std::sort(cells.begin(), cells.end());
  return cells;
}

std::vector<CellValues> StepValues(std::vector<CellIndex> const& cells,
                                   int step) {
  std::vector<CellValues> values(cells.size());
  for (std::size_t index = 0; index < cells.size(); ++index) {
    auto& populations = values[index].populations;
    for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
      populations[q] = lbm3d::d3q19::weight_numerators[q] / 36.0;
    }
    bool const near = cells[index][0] < 2;
    double const mean = step == 0   ? 1.0 / 36.0
                        : step == 1 ? (near ? 0.01 : 0.005)
                                    : (near ? 1.2 : 0.8);
    double const slopes[3] = {step == 0 ? 0.0 : (step == 1 ? 1.0 : -0.2),
                              step == 0 ? 0.0 : (step == 1 ? 1.0 : 0.15),
                              step == 0 ? 0.0 : (step == 1 ? 1.0 : 0.3)};
    int const source_x = near ? 0 : 3;
    int const source_y = near ? 0 : 4;
    int const source_z = near ? 0 : 5;
    int const displacement[3]{cells[index][0] - source_x,
                              cells[index][1] - source_y,
                              cells[index][2] - source_z};
    populations[incoming_direction] = mean + slopes[0] * displacement[0] +
                                      slopes[1] * displacement[1] +
                                      slopes[2] * displacement[2];
  }
  return values;
}

lbm3d::test::SourcePopulationResult
CpuSource(TransportSource const& source, Gradient const& gradient,
          std::map<CellIndex, CellValues> const& samples) {
  lbm3d::test::PopulationTransportSource cpu;
  cpu.cell = source.source_cell;
  cpu.incoming_direction = source.incoming_direction;
  cpu.fluid = {source.fluid.volume, source.fluid.first_moment};
  for (auto const& target : source.targets) {
    cpu.routes.push_back(
        {{target.target_cell, target.outgoing_direction},
         {target.moment.volume, target.moment.first_moment},
         target.outgoing_direction != source.incoming_direction});
  }
  std::sort(cpu.routes.begin(), cpu.routes.end(),
            [](auto const& left, auto const& right) {
              return left.target < right.target;
            });
  lbm3d::preprocess::PopulationGradientStencil stencil;
  stencil.source_cell = gradient.source_cell;
  stencil.source_coefficient = gradient.source_coefficient;
  for (auto const& neighbor : gradient.neighbors) {
    stencil.neighbors.push_back({neighbor.cell, neighbor.coefficient});
  }
  std::sort(stencil.neighbors.begin(), stencil.neighbors.end(),
            [](auto const& left, auto const& right) {
              return left.cell < right.cell;
            });
  return lbm3d::test::EvaluatePopulationSource(
      cpu, stencil, [&](CellIndex const& cell, int q) {
        return samples.at(cell).populations[q];
      });
}

void CheckValues(lbm3d::ibm::ReflectedPopulationGpu& gpu,
                 std::vector<CellIndex> const& cells,
                 std::vector<TransportSource> const& sources,
                 std::vector<Gradient> const& gradients,
                 std::vector<CellValues> const& values, bool expect_limiter) {
  std::map<CellIndex, CellValues> samples;
  for (std::size_t index = 0; index < cells.size(); ++index) {
    samples.emplace(cells[index], values[index]);
  }
  auto const& result = gpu.Compute(values);
  if (result.source_masses.size() != sources.size() ||
      result.route_masses.size() != gpu.Routes().size()) {
    throw std::runtime_error("Reflected GPU output size mismatch.");
  }
  auto const keys = gpu.Sources();
  AMREX_ALWAYS_ASSERT(keys.size() == gpu.SourceCount() &&
                      keys.size() == sources.size());
  for (std::size_t index = 0; index < keys.size(); ++index) {
    auto const& key = keys[index];
    auto const source = std::find_if(
        sources.begin(), sources.end(), [&](auto const& candidate) {
          return candidate.source_cell == key.cell &&
                 candidate.incoming_direction == key.incoming_direction;
        });
    auto const gradient = std::find_if(
        gradients.begin(), gradients.end(), [&](auto const& candidate) {
          return candidate.source_cell == key.cell;
        });
    if (source == sources.end() || gradient == gradients.end()) {
      throw std::runtime_error("Reflected GPU source ordering mismatch.");
    }
    auto const reference = CpuSource(*source, *gradient, samples);
    auto const& gpu_source = result.source_masses[index];
    CheckNear(gpu_source.limiter, reference.limiter, 1.0);
    CheckNear(gpu_source.source_mass, reference.source_mass,
              reference.source_mass);
    for (std::size_t route = 0; route < reference.route_masses.size();
         ++route) {
      int const offset = gpu.RouteOffsets()[index] + route;
      CheckNear(result.route_masses[offset], reference.route_masses[route],
                reference.source_mass);
    }
    double const mean = samples.at(key.cell).populations[incoming_direction];
    double const slope[3]{
        samples.at(Offset(key.cell, 0)).populations[incoming_direction] - mean,
        samples.at(Offset(key.cell, 1)).populations[incoming_direction] - mean,
        samples.at(Offset(key.cell, 2)).populations[incoming_direction] - mean};
    double hit_mass = source->hit.volume * mean;
    for (int axis = 0; axis < 3; ++axis) {
      hit_mass += reference.limiter * slope[axis] *
                  (source->hit.first_moment[axis] - 0.5 * source->hit.volume);
    }
    CheckNear(gpu_source.reflected_mass, hit_mass, reference.source_mass);
    double const second[3][3]{
        {source->hit_second_moment[0], source->hit_second_moment[1],
         source->hit_second_moment[2]},
        {source->hit_second_moment[1], source->hit_second_moment[3],
         source->hit_second_moment[4]},
        {source->hit_second_moment[2], source->hit_second_moment[4],
         source->hit_second_moment[5]}};
    for (int axis = 0; axis < 3; ++axis) {
      double moment = source->hit.first_moment[axis] * mean;
      for (int component = 0; component < 3; ++component) {
        moment +=
            reference.limiter * slope[component] *
            (second[axis][component] - 0.5 * source->hit.first_moment[axis]);
      }
      CheckNear(gpu_source.reflected_first_mass_moment[axis], moment,
                reference.source_mass);
    }
    if (expect_limiter && !(gpu_source.limiter < 1.0)) {
      throw std::runtime_error("Adversarial route was not limited.");
    }
  }
}

void CheckOrderAndBadInputs() {
  std::vector<TransportSource> const sources{
      TetrahedronSource({0, 0, 0}, 1.0), TetrahedronSource({3, 4, 5}, 1.0e-12)};
  std::vector<Gradient> const gradients{
      TetrahedronGradient(sources[0].source_cell),
      TetrahedronGradient(sources[1].source_cell)};
  auto cells = SampleCells(sources);
  lbm3d::ibm::ReflectedPopulationGpu ordered(sources, gradients, cells);
  for (int step = 0; step < 3; ++step) {
    CheckValues(ordered, cells, sources, gradients, StepValues(cells, step),
                step == 1);
  }

  auto reversed_sources = sources;
  auto reversed_gradients = gradients;
  auto reversed_cells = cells;
  std::reverse(reversed_sources.begin(), reversed_sources.end());
  std::reverse(reversed_gradients.begin(), reversed_gradients.end());
  std::reverse(reversed_cells.begin(), reversed_cells.end());
  for (auto& source : reversed_sources) {
    std::reverse(source.targets.begin(), source.targets.end());
  }
  for (auto& gradient : reversed_gradients) {
    std::reverse(gradient.neighbors.begin(), gradient.neighbors.end());
  }
  lbm3d::ibm::ReflectedPopulationGpu reversed(
      reversed_sources, reversed_gradients, reversed_cells);
  auto reversed_values = StepValues(reversed_cells, 2);
  auto const reverse_result = reversed.Compute(reversed_values);
  auto const ordered_result = ordered.Compute(StepValues(cells, 2));
  if (reverse_result.route_masses != ordered_result.route_masses) {
    throw std::runtime_error("Reflected route order changes the GPU masses.");
  }
  for (std::size_t index = 0; index < reverse_result.source_masses.size();
       ++index) {
    auto const& left = reverse_result.source_masses[index];
    auto const& right = ordered_result.source_masses[index];
    if (left.limiter != right.limiter ||
        left.source_mass != right.source_mass ||
        left.reflected_mass != right.reflected_mass ||
        left.reflected_first_mass_moment != right.reflected_first_mass_moment) {
      throw std::runtime_error("Reflected source order changes the GPU loads.");
    }
  }

  auto bad_values = StepValues(cells, 0);
  bad_values[0].populations[incoming_direction] = -0.01;
  bool rejected = false;
  for (bool include_source_masses : {true, false}) {
    rejected = false;
    try {
      (void)ordered.Compute(bad_values, include_source_masses);
    } catch (std::runtime_error const& error) {
      std::string const message = error.what();
      rejected = message.find("cell=(0,0,0) q=7") != std::string::npos &&
                 message.find("check local populations") != std::string::npos;
    }
    if (!rejected) {
      throw std::runtime_error(
          "Negative postcollision population was accepted.");
    }
  }

  // Two failed threads must report the first canonical source. A later
  // launch must clear that key even when only the second source fails.
  auto second = std::find(cells.begin(), cells.end(), sources[1].source_cell);
  AMREX_ALWAYS_ASSERT(second != cells.end());
  bad_values[second - cells.begin()].populations[incoming_direction] = -0.01;
  for (auto expected :
       {"source 0 cell=(0,0,0) q=7", "source 1 cell=(3,4,5) q=7"}) {
    rejected = false;
    try {
      (void)ordered.Compute(bad_values, false);
    } catch (std::runtime_error const& error) {
      std::string const message = error.what();
      rejected = message.find(expected) != std::string::npos &&
                 message.find("Invalid postcollision") != std::string::npos;
    }
    AMREX_ALWAYS_ASSERT(rejected);
    bad_values[0] = StepValues(cells, 0)[0];
  }
  CheckValues(ordered, cells, sources, gradients, StepValues(cells, 0), false);

  auto missing_route = sources[1];
  missing_route.targets.pop_back();
  rejected = false;
  try {
    lbm3d::ibm::ReflectedPopulationGpu invalid({missing_route}, {gradients[1]},
                                               SampleCells({missing_route}));
  } catch (std::invalid_argument const&) {
    rejected = true;
  }
  if (!rejected) {
    throw std::runtime_error("Missing thin-cell route was accepted.");
  }

  for (auto duplicates : {cells, reversed_cells}) {
    duplicates.push_back(cells.back());
    rejected = false;
    try {
      lbm3d::ibm::ReflectedPopulationGpu invalid(sources, gradients,
                                                 duplicates);
    } catch (std::invalid_argument const& error) {
      rejected = std::string(error.what())
                     .find("Duplicate reflected population sample cell") !=
                 std::string::npos;
    }
    AMREX_ALWAYS_ASSERT(rejected);
  }

  auto missing_neighbor_cells = SampleCells({sources[0]});
  CellIndex const missing_neighbor = Offset(sources[0].source_cell, 2);
  missing_neighbor_cells.erase(std::find(missing_neighbor_cells.begin(),
                                         missing_neighbor_cells.end(),
                                         missing_neighbor));
  rejected = false;
  try {
    lbm3d::ibm::ReflectedPopulationGpu invalid({sources[0]}, {gradients[0]},
                                               missing_neighbor_cells);
  } catch (std::invalid_argument const& error) {
    rejected = std::string(error.what()).find("sample cell=(0,0,1)") !=
                   std::string::npos &&
               std::string(error.what()).find("gradient sample requests") !=
                   std::string::npos;
  }
  if (!rejected) {
    throw std::runtime_error("Missing gradient sample cell lacks context.");
  }
}

// Two paths share an outgoing slot but have different departure centroids.
// Limiting their sum would lose the negative integral of the first path.
void CheckMergedPaths() {
  CellIndex const cell{};
  auto const gradient = TetrahedronGradient(cell);
  for (bool odd : {false, true}) {
    TransportSource source{};
    source.source_cell = cell;
    source.incoming_direction = incoming_direction;
    source.fluid = {1., {0.5, 0.5, 0.5}};
    int const outgoing =
        odd ? lbm3d::d3q19::opposite[incoming_direction] : incoming_direction;
    source.targets = {{cell, outgoing, {0.5, {0.125, 0.25, 0.25}}},
                      {cell, outgoing, {0.5, {0.375, 0.25, 0.25}}}};
    if (odd) {
      source.hit = source.fluid;
      source.hit_second_moment = {0.3125, 0.25, 0.25, 0.25, 0.25, 0.25};
    }
    auto const cells = SampleCells({source});
    auto const samples = StepValues(cells, 1);
    lbm3d::ibm::ReflectedPopulationGpu gpu({source}, {gradient}, cells);
    auto const& result = gpu.Compute(samples);
    AMREX_ALWAYS_ASSERT(result.route_masses.size() == 1 &&
                        gpu.Routes().size() == 1);
    auto const& mass = result.source_masses.at(0);
    CheckNear(mass.limiter, 0.04, 1.);
    CheckNear(result.route_masses[0], 0.01, 1.);
    CheckNear(mass.reflected_mass, odd ? 0.01 : 0., 1.);
    CheckNear(mass.reflected_first_mass_moment[0], odd ? 0.0075 : 0., 1.);
    for (int axis = 1; axis < 3; ++axis)
      CheckNear(mass.reflected_first_mass_moment[axis], odd ? 0.005 : 0., 1.);

    // The first path has base mass 1/8 and correction -(x-1/4)/8.
    // A tolerance would miss a spurious limiter at the threshold.
    auto values = samples;
    for (double x :
         {std::nextafter(1.25, 0.), 1.25, std::nextafter(1.25, 2.)}) {
      for (std::size_t i = 0; i < cells.size(); ++i)
        values[i].populations[incoming_direction] = cells[i][0] ? x : 0.25;
      double const expected =
          x <= 1.25 ? 1. : std::nextafter(1. / (x - 0.25), 0.);
      AMREX_ALWAYS_ASSERT(gpu.Compute(values).source_masses.at(0).limiter ==
                          expected);
    }
    for (std::size_t i = 0; i < cells.size(); ++i)
      values[i].populations[incoming_direction] = cells[i][0] ? 1. : 0.;
    auto const& zero = gpu.Compute(values);
    AMREX_ALWAYS_ASSERT(zero.source_masses.at(0).limiter == 0. &&
                        zero.route_masses.size() == 1 &&
                        zero.route_masses[0] == 0.);

    // Give the positive path its own first slot. Only the last path
    // requires limiting, so the first slot must be overwritten on replay.
    std::swap(source.targets[0].moment, source.targets[1].moment);
    source.targets[1].target_cell = Offset(cell, 0);
    lbm3d::ibm::ReflectedPopulationGpu split({source}, {gradient}, cells);
    CheckValues(split, cells, {source}, {gradient}, samples, true);
    auto const& empty = split.Compute(values);
    AMREX_ALWAYS_ASSERT(empty.route_masses.size() == 2 &&
                        empty.route_masses[0] == 0. &&
                        empty.route_masses[1] == 0.);
  }
}

// The fluid occupies 0 <= x <= 1/2. Its centroid differs from both the
// cell center and the raw first moment. Reuse the plan with two gradients.
void CheckOffCenterRoutes() {
  CellIndex const cell{};
  TransportSource source{};
  source.source_cell = cell;
  source.incoming_direction = incoming_direction;
  source.fluid = {0.5, {0.125, 0.25, 0.25}};
  source.hit = {0.25, {3. / 32., 0.125, 0.125}};
  source.hit_second_moment = {7. / 192., 3. / 64., 3. / 64.,
                              1. / 12.,  1. / 16., 1. / 12.};
  source.targets = {
      {cell, incoming_direction, {0.25, {1. / 32., 0.125, 0.125}}},
      {cell, lbm3d::d3q19::opposite[incoming_direction], source.hit}};
  auto const cells = SampleCells({source});
  lbm3d::ibm::ReflectedPopulationGpu gpu({source}, {TetrahedronGradient(cell)},
                                         cells);
  for (int step : {1, 2}) {
    auto const& result = gpu.Compute(StepValues(cells, step));
    auto const& mass = result.source_masses.at(0);
    double const mean = step == 1 ? 0.01 : 1.2;
    double const limited_slope = step == 1 ? 0.08 : -0.2;
    CheckNear(mass.limiter, step == 1 ? 0.08 : 1., 1.);
    CheckNear(mass.reflected_mass, mean / 4. + limited_slope / 32., 1.);
    CheckNear(mass.reflected_first_mass_moment[0],
              3. * mean / 32. + limited_slope * 5. / 384., 1.);
  }
}

// Unequal rows, repeated target slots and a partial second warp. Splitting
// a path into identical halves preserves both its integral and its bound.
void CheckInterleavedPaths() {
  std::vector<TransportSource> sources, unsplit;
  std::vector<Gradient> gradients;
  for (int i = 0; i < 37; ++i) {
    CellIndex const cell{3 * i, 0, 0};
    auto source = TetrahedronSource(cell, 1.0 / (i + 1));
    unsplit.push_back(source);
    for (int j = 0; j < i % 4; ++j) {
      auto& moment = source.targets[j].moment;
      moment.volume *= 0.5;
      for (auto& x : moment.first_moment)
        x *= 0.5;
      source.targets.push_back(source.targets[j]);
    }
    sources.push_back(std::move(source));
    gradients.push_back(TetrahedronGradient(cell));
  }
  auto const cells = SampleCells(sources);
  lbm3d::ibm::ReflectedPopulationGpu gpu(sources, gradients, cells);
  auto values = StepValues(cells, 0);
  for (std::size_t i = 0; i < cells.size(); ++i) {
    values[i].populations[incoming_direction] =
        1.0 + 0.01 * cells[i][0] + 0.1 * cells[i][1] + 0.2 * cells[i][2];
  }
  CheckValues(gpu, cells, unsplit, gradients, values, false);

  using Plan = lbm3d::ibm::ReflectedPopulationGpu;
  using Route = lbm3d::ibm::ReflectedTargetRoute;
  lbm3d::ibm::detail::ReflectedSampleIndex const samples(cells);
  std::vector<Route> expected;
  for (auto const& key : gpu.Routes())
    expected.push_back({key.source_cell, key.incoming_direction,
                        key.target_cell, key.outgoing_direction});
  Plan bound(sources, gradients, samples, expected);
  AMREX_ALWAYS_ASSERT(bound.Routes().empty() && bound.RouteOffsets().empty());
  auto reject = [&] {
    try {
      Plan invalid(sources, gradients, samples, expected);
    } catch (std::invalid_argument const&) {
      return;
    }
    throw std::runtime_error("Accepted mismatched AA output routes.");
  };
  std::swap(expected.front(), expected.back());
  reject();
  std::swap(expected.front(), expected.back());
  expected.push_back(expected.front());
  reject();
  expected.pop_back();
  expected.pop_back();
  reject();
  expected.clear();
  reject();
  Plan empty({}, {}, samples, expected);
  AMREX_ALWAYS_ASSERT(bound.Compute(values).route_masses ==
                      gpu.Compute(values).route_masses);
}

void CheckLoadTree() {
  // Exact dyadic hits, alternating large and tiny terms around cancellation.
  // Cover a full batch, a tail, a nonzero start and an empty named range.
  namespace lattice = lbm3d::d3q19;
  constexpr int batch = 256, chunk = 32, count = 3 * batch * chunk + 1;
  using Six = std::array<double, 6>;
  std::vector<Six> partials(3 * batch + 1);
  std::vector<TransportSource> sources;
  std::vector<Gradient> gradients;
  std::vector<CellValues> values(4 * count);
  for (int i = 0; i < count; ++i) {
    int const c = i / chunk;
    int const q = 7 + 4 * ((c / 4) % 3) + (c % 4 == 2);
    double const f = c % 2 ? 0x1p-56 : 1.;
    CellIndex const cell{2 * i, 0, 0};
    auto& source = sources.emplace_back(TetrahedronSource(cell, 0.75));
    source.incoming_direction = q;
    for (auto& target : source.targets)
      target.outgoing_direction =
          target.outgoing_direction == incoming_direction
              ? q
              : lattice::opposite[q];
    gradients.push_back(TetrahedronGradient(cell));
    for (int j = 0; j < 4; ++j)
      values[4 * i + j].populations[q] = f;
    // Uniform samples give hit mass f/8 at the tetrahedron centroid.
    double const x = 2 * i + 0.25;
    double const a = lattice::cx[q] * f / 4, b = lattice::cy[q] * f / 4,
                 d = lattice::cz[q] * f / 4;
    Six const contribution{a, b, d, (d - b) / 4, a / 4 - x * d, x * b - a / 4};
    for (int j = 0; j < 6; ++j)
      partials[c][j] += contribution[j];
  }
  auto sum = [&](int first, int end) {
    // Build the reference from the root down. First split the eight
    // warps, then the 32 lanes, then sum each lane's strided leaves.
    constexpr std::array splits{32, 64, 128, 1, 2, 4, 8, 16};
    auto visit = [&](auto const& self, int lane, std::size_t level) -> Six {
      Six result{};
      if (level == splits.size()) {
        for (int i = first + lane; i < end; i += batch)
          for (int j = 0; j < 6; ++j)
            result[j] += partials[i][j];
      } else {
        result = self(self, lane, level + 1);
        auto const other = self(self, lane + splits[level], level + 1);
        for (int j = 0; j < 6; ++j)
          result[j] += other[j];
      }
      return result;
    };
    return visit(visit, 0, 0);
  };
  auto const total = sum(0, partials.size());
  auto const left = sum(0, batch), right = sum(batch, partials.size());
  auto const cells = SampleCells(sources);
  auto box = [](int lo, int hi) {
    return amrex::Box(amrex::IntVect(2 * lo, 0, 0),
                      amrex::IntVect(2 * hi - 1, 1, 1));
  };
  std::array<amrex::Real, 3> const lo{}, hi{2. * count, 2., 2.};
  amrex::Geometry const geometry(box(0, count), amrex::RealBox(lo, hi), 0,
                                 amrex::Array<int, 3>{0, 0, 0});
  lbm3d::ibm::ReflectedPopulationGpu gpu(std::move(sources),
                                         std::move(gradients), cells);
  std::vector<lbm3d::BodyRegion> bodies{{"a", box(0, batch * chunk)},
                                        {"b", box(batch * chunk, count)},
                                        {"empty", box(count, count + 1)}};
  for (bool reverse : {false, true}) {
    if (reverse)
      std::swap(bodies[0].support, bodies[1].support);
    gpu.PlanBodyLoads(bodies);
    gpu.Compute(values, false);
    std::array<double, 18> named{};
    named[12] = 3.;
    auto const load = gpu.ReduceBodyLoad(geometry, {}, named);
    for (int j = 0; j < 6; ++j) {
      AMREX_ALWAYS_ASSERT(
          total[j] == (j < 3 ? load.impulse[j] : load.torque_impulse[j - 3]));
      AMREX_ALWAYS_ASSERT(named[j] == (reverse ? right : left)[j]);
      AMREX_ALWAYS_ASSERT(named[j + 6] == (reverse ? left : right)[j]);
      AMREX_ALWAYS_ASSERT(named[j + 12] == (j == 0 ? 3. : 0.));
    }
  }
}

void CheckBodyLoad() {
  amrex::Box const domain(amrex::IntVect(10, 20, 30),
                          amrex::IntVect(137, 35, 45));
  std::array<amrex::Real, 3> const prob_lo{-1.0, 2.0, 3.0};
  std::array<amrex::Real, 3> const prob_hi{127.0, 18.0, 19.0};
  amrex::RealBox const bounds(prob_lo, prob_hi);
  amrex::Array<int, 3> const periodic{1, 1, 1};
  amrex::Geometry const geometry(domain, bounds, 0, periodic);
  std::array<double, 3> const center{-0.5, 2.25, 3.125};
  // Two directions on one cell, opposite body order, nonconsecutive bits.
  // Each named impulse must keep all and only that body's source jobs.
  {
    auto first = TetrahedronSource({10, 20, 30}, 1.);
    auto last = TetrahedronSource({13, 20, 30}, 0.5);
    auto extra = first;
    extra.incoming_direction = 18;
    for (auto& target : extra.targets)
      target.outgoing_direction =
          target.outgoing_direction == incoming_direction
              ? 18
              : lbm3d::d3q19::opposite[18];
    auto const cells = SampleCells({first, last});
    lbm3d::ibm::ReflectedPopulationGpu gpu(
        {last, extra, first},
        {TetrahedronGradient(first.source_cell),
         TetrahedronGradient(last.source_cell)},
        cells);
    auto const keys = gpu.Sources();
    AMREX_ALWAYS_ASSERT(keys.size() == 3 && keys[0].incoming_direction == 7 &&
                        keys[1].incoming_direction == 18 &&
                        keys[1].cell == first.source_cell &&
                        keys[2].cell == last.source_cell);
    amrex::IntVect const a(first.source_cell), b(last.source_cell);
    gpu.PlanBodyLoads(
        {{"left", amrex::Box(b, b)}, {"right", amrex::Box(a, a)}});
    using Plan = lbm3d::ibm::ReflectedPopulationGpu;
    auto const bytes = 2 * sizeof(CellIndex) + 3 * sizeof(Plan::LoadMoments);
    AMREX_ALWAYS_ASSERT(gpu.SourceStorageBytes() == bytes);
    std::vector<CellValues> values(cells.size());
    for (auto& v : values) {
      v.populations[7] = 1.;
      v.populations[18] = 0.25;
    }
    gpu.Compute(values, false);
    std::array<double, 12> named{};
    gpu.ReduceBodyLoad(geometry, center, named);
    CheckNear(named[0], 1. / 6., 1.);
    CheckNear(named[1], 1. / 6., 1.);
    CheckNear(named[2], 0., 1.);
    // The half-volume body is three cells to the right of the first.
    CheckNear(named[5], 11. / 24., 1.);
    AMREX_ALWAYS_ASSERT(gpu.SourceStorageBytes() == bytes);
    CheckNear(named[6], 1. / 3., 1.);
    CheckNear(named[7], 0.25, 1.);
    CheckNear(named[8], 1. / 12., 1.);
    values.front().populations[18] = -0.01;
    bool rejected = false;
    try {
      gpu.Compute(values, false);
    } catch (std::runtime_error const& error) {
      rejected =
          std::string(error.what()).find("source 1 cell=(10,20,30) q=18") !=
          std::string::npos;
    }
    AMREX_ALWAYS_ASSERT(rejected);
  }
  for (int count : {1, 33}) {
    std::vector<TransportSource> sources;
    std::vector<Gradient> gradients;
    for (int index = 0; index < count; ++index) {
      CellIndex const cell{10 + 3 * index, 20, 30};
      sources.push_back(TetrahedronSource(cell, 1.0));
      gradients.push_back(TetrahedronGradient(cell));
    }
    auto const cells = SampleCells(sources);
    std::vector<CellValues> values(cells.size());
    for (auto& cell : values) {
      for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
        cell.populations[q] = lbm3d::d3q19::weight_numerators[q] / 36.0;
      }
      cell.populations[incoming_direction] = 1.0;
    }
    lbm3d::ibm::ReflectedPopulationGpu gpu(sources, gradients, cells);
    using Output = lbm3d::ibm::ReflectedPopulationGpu::SourceOutput;
    amrex::Gpu::DeviceVector<CellValues> input(values.size());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, values.begin(), values.end(),
                     input.begin());
    auto const& device = gpu.ComputeDevice(input, Output::RoutesOnly);
    AMREX_ALWAYS_ASSERT(gpu.SourceStorageBytes() == 0);
    std::vector<double> routes(device.size());
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, device.begin(), device.end(),
                     routes.begin());
    auto const& transport = gpu.Compute(values, false);
    AMREX_ALWAYS_ASSERT(std::equal(routes.begin(), routes.end(),
                                   transport.route_masses.begin(),
                                   transport.route_masses.end()));
    using Plan = lbm3d::ibm::ReflectedPopulationGpu;
    static_assert(sizeof(Plan::SourceJob) == 32);
    static_assert(sizeof(CellIndex) == 12);
    static_assert(sizeof(Plan::LoadMoments) == 32);
    auto const load_bytes = gradients.size() * sizeof(CellIndex) +
                            sources.size() * sizeof(Plan::LoadMoments);
    AMREX_ALWAYS_ASSERT(gpu.SourceStorageBytes() == load_bytes);
    if (transport.route_masses.size() != gpu.Routes().size() ||
        !transport.source_masses.empty()) {
      throw std::runtime_error("Compact reflected GPU output mismatch.");
    }
    auto const load = gpu.ReduceBodyLoad(geometry, center);
    // Exercise all three modes on the same plan, including reuse after
    // diagnostics. The compact records must be refreshed on every load step.
    auto scaled = values;
    for (auto& row : scaled)
      row.populations[incoming_direction] *= 0.5;
    auto const& reference = gpu.Compute(scaled);
    AMREX_ALWAYS_ASSERT(reference.source_masses.size() == sources.size());
    AMREX_ALWAYS_ASSERT(
        gpu.SourceStorageBytes() ==
        load_bytes + sources.size() * sizeof(lbm3d::ibm::ReflectedSourceMass));
    auto const half = gpu.ReduceBodyLoad(geometry, center);
    for (int d = 0; d < 3; ++d) {
      CheckNear(half.impulse[d], 0.5 * load.impulse[d], count);
      CheckNear(half.torque_impulse[d], 0.5 * load.torque_impulse[d],
                count * count);
    }
    gpu.ComputeDevice(input, Output::RoutesOnly);
    gpu.ComputeDevice(input, Output::Loads);
    // A single support must retain the exact global source order, including
    // the partial chunk after source 32. Reject an incomplete support first.
    auto outside = domain;
    outside.shift(1, 100);
    bool rejected = false;
    try {
      gpu.PlanBodyLoads({{"missing", outside}});
    } catch (std::invalid_argument const&) {
      rejected = true;
    }
    AMREX_ALWAYS_ASSERT(rejected);
    gpu.PlanBodyLoads({{"sole", domain}});
    std::array<double, 6> named{};
    gpu.ReduceBodyLoad(geometry, center, named);
    for (int d = 0; d < 3; ++d) {
      AMREX_ALWAYS_ASSERT(named[d] == load.impulse[d]);
      AMREX_ALWAYS_ASSERT(named[d + 3] == load.torque_impulse[d]);
    }
    // One rank can own all chunks of one body and none of its neighbour.
    // Empty ranges must leave the caller's accumulated load untouched.
    gpu.PlanBodyLoads({{"empty", outside}, {"sole", domain}});
    std::array<double, 12> split{1., 2., 3., 4., 5., 6.};
    gpu.ReduceBodyLoad(geometry, center, split);
    for (int d = 0; d < 6; ++d) {
      AMREX_ALWAYS_ASSERT(split[d] == d + 1.);
      AMREX_ALWAYS_ASSERT(split[d + 6] == named[d]);
    }
    CheckNear(load.impulse[0], count / 3.0, count);
    CheckNear(load.impulse[1], count / 3.0, count);
    CheckNear(load.impulse[2], 0.0, 1.0);
    CheckNear(load.torque_impulse[0], -count / 24.0, count);
    CheckNear(load.torque_impulse[1], count / 24.0, count);
    CheckNear(load.torque_impulse[2], count * (count - 1) / 2.0 - count / 12.0,
              count * count);
  }
}

lbm3d::CaseDefinition InitialCase() {
  lbm3d::CaseDefinition definition;
  definition.initial_condition = [](lbm3d::InitialStateWriter& writer) {
    writer.Fill([] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      return lbm3d::MacroscopicState{1.0 + 1.0e-4 * (i + j + k),
                                     0.001 * (i - 4), 0.0007 * (j - 4),
                                     0.0003 * (k - 4)};
    });
  };
  return definition;
}

void CheckSolverSteps() {
  auto const mesh = ReadTestMesh();
  lbm3d::LBM3D solver(0.06, {}, InitialCase(), mesh.geometry, mesh.layout);
  solver.InitData();
  std::vector<TransportSource> const sources{
      TetrahedronSource({0, 0, 0}, 1.0), TetrahedronSource({3, 4, 5}, 1.0e-12)};
  std::vector<Gradient> const gradients{
      TetrahedronGradient(sources[0].source_cell),
      TetrahedronGradient(sources[1].source_cell)};
  auto const cells = SampleCells(sources);
  std::vector<lbm3d::ibm::ReflectedPopulationGather::DirectionRequest> requests;
  for (auto const& cell : cells) {
    for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
      requests.push_back({cell, q});
    }
  }
  lbm3d::ibm::ReflectedPopulationGather gather(solver.DistributionState(),
                                               std::move(requests));
  lbm3d::ibm::ReflectedPopulationGpu transport(sources, gradients,
                                               gather.Cells());
  for (int step = 0; step < 3; ++step) {
    auto const physical = solver.MakePhysicalPopulationReader();
    auto const& device = gather.Gather(physical, solver.RelaxationTime());
    std::vector<lbm3d::ibm::PostCollisionCellValues> values(device.size());
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, device.begin(), device.end(),
                     values.begin());
    CheckValues(transport, gather.Cells(), sources, gradients, values, false);
    if (step < 2) {
      solver.AdvanceOneStep();
    }
  }
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  CheckOrderAndBadInputs();
  CheckMergedPaths();
  CheckOffCenterRoutes();
  CheckInterleavedPaths();
  CheckBodyLoad();
  CheckLoadTree();
  CheckSolverSteps();
  amrex::Finalize();
}
