#include "WallReplay.H"
#include "WallReconstruction.H"
#include "Spalding.H"
#include "ShearReturnPlan.H"
#include <chrono>
#include <cstring>
#include <numeric>

namespace lbm3d::tests {

namespace {
// Manufactured disjoint rings exercise padded LU, non-contiguous groups
// and the large-group sparse path, independently of EB2 contact counts.
void CheckReturnGroups() {
  ShearReturnPlan::Assembly graph;
  constexpr int count = 14;
  for (int i = 0; i < count; ++i)
    graph.frames.push_back({i, {1, 0, 0}, {0, 1, 0}});
  std::vector<ShearReturnPlan::Point> rhs(count);
  auto expected = [](int i) {
    return ShearReturnPlan::Point{0.1 * (i + 1), 0.01 * i - 0.4, 0};
  };
  for (int i = 0; i < count; ++i) {
    constexpr std::array<int, count> next{2, 3, 4,  5,  6,  7,  8,
                                          9, 0, 10, 11, 12, 13, 1};
    int const j = next[i];
    auto const source = expected(j);
    graph.Add(i, j, 0.125, {1, -1, 0}, {1, 0.5, 0});
    double const value = 0.25 * (source[0] + 0.5 * source[1]);
    rhs[i] = expected(i);
    rhs[i][0] -= value;
    rhs[i][1] += value;
  }
  ShearReturnPlan const plan(graph);
  LBM_TEST_CHECK(plan.DirectGroups() == 1 && plan.Largest() == 9 &&
                 plan.SparseBlocks() == 9);
  ShearReturnPlan::Scratch scratch;
  LBM_TEST_CHECK(plan.Apply(rhs, scratch) > 0);
  for (int i = 0; i < count; ++i)
    for (int d = 0; d < 3; ++d)
      LBM_TEST_CHECK(std::abs(rhs[i][d] - expected(i)[d]) < 1.e-13);
}
} // namespace

// Immutable online inputs. Neither the event stream nor geometry maps
// are accessible from the gather and solve kernels.
struct WallReplay::ShearView {
  struct Input {
    int source, q;
    double volume;
  };
  struct Range {
    int facet, q;
    std::size_t end;
  };

  std::vector<Input> const& samples;
  std::vector<Point> const& offsets;
  std::vector<Range> const& ranges;
  std::vector<Point> const& response;
  std::vector<Point> const& normals;
  ShearReturnPlan const& plan;
  template <class Sample>
  void Gather(Sample const& incoming, Reconstruction const& reconstruction,
              std::vector<double>& incident) const {
    std::size_t first = 0;
    for (std::size_t i = 0; i < ranges.size(); ++i) {
      double mass = 0;
      while (first < ranges[i].end) {
        auto const& sample = samples[first];
        if (!offsets.empty())
          mass += Dot(offsets[first],
                      reconstruction.slopes[sample.source][sample.q]);
        ++first;
        mass += sample.volume *
                (incoming(sample.source, sample.q) - Weight(sample.q));
      }
      incident[i] = mass;
    }
  }
  int Solve(std::vector<double> const& incident,
            std::vector<Point> const& targets, std::vector<double>& change,
            std::vector<Point>& rhs_values,
            ShearReturnPlan::Scratch& scratch) const {
    std::fill(rhs_values.begin(), rhs_values.end(), Point{});
    for (std::size_t i = 0; i < ranges.size(); ++i) {
      auto const c = Direction(ranges[i].q);
      auto& bounce = rhs_values[ranges[i].facet];
      for (int d = 0; d < 3; ++d)
        bounce[d] -= 2 * c[d] * incident[i];
    }
    for (std::size_t i = 0; i < targets.size(); ++i) {
      double const normal = Dot(rhs_values[i], normals[i]);
      for (int d = 0; d < 3; ++d)
        rhs_values[i][d] =
            targets[i][d] - (rhs_values[i][d] - normal * normals[i][d]);
    }
    int const iterations = plan.Apply(rhs_values, scratch);
    for (std::size_t i = 0; i < change.size(); ++i)
      change[i] = Dot(response[i], rhs_values[ranges[i].facet]);
    return iterations;
  }
};

// Serial CPU oracle only. Store canonical populations between substeps,
// keeping old-state wall sampling separate from post-collision transport.
struct WallReplay::CoupledFlow {
  static constexpr double nu = 1.e-3;
  WallGather gather;
  std::vector<Field> state, post;
  std::vector<Point> sampled;
  std::vector<double> density;
  std::array<std::vector<double>, 4> macros;
  Point momentum{};
  double initial_mass = 0, noneq = 0, sample_error = 0;

  explicit CoupledFlow(std::vector<WallSample> const& rows)
      : gather(rows), state(rows.empty() ? 0 : cells), post(state.size()),
        sampled(rows.size()), density(rows.size()) {
    for (auto& field : macros)
      field.resize(gather.sources.size());
  }
  void Sample(std::vector<WallSample> const& rows) {
    sample_error = 0;
    for (std::size_t j = 0; j < gather.sources.size(); ++j) {
      int const source = Index(Key(gather.sources[j]));
      auto const m =
          ComputeMoments(state[source].data(), d3q19::cx, d3q19::cy, d3q19::cz);
      macros[0][j] = m.ux;
      macros[1][j] = m.uy;
      macros[2][j] = m.uz;
      macros[3][j] = m.rho;
    }
    for (int d = 0; d < 4; ++d) {
      for (std::size_t i = 0; i < rows.size(); ++i) {
        double const value = gather.Interpolate(i, macros[d]);
        LBM_TEST_CHECK(std::isfinite(value));
        if (d == 3)
          density[i] = value;
        else
          sampled[i][d] = value;
        // Independent raw moments from the uncompressed row.
        double check = 0;
        for (int j = 0; j < rows[i].count; ++j) {
          auto const& entry = rows[i].support[j];
          auto const& f = state[Index(Key(entry.cell))];
          double rho = 0, flux = 0;
          for (int q = 0; q < d3q19::ndir; ++q) {
            rho += f[q];
            if (d < 3)
              flux += f[q] * Direction(q)[d];
          }
          LBM_TEST_CHECK(rho > 0);
          check += entry.weight * (d == 3 ? rho : flux / rho);
        }
        sample_error = std::max(sample_error, std::abs(value - check));
      }
    }
  }
  void Collide(std::vector<case_io::EbTransportCell> const& geometry) {
    initial_mass = 0;
    momentum = {};
    noneq = 0;
    for (auto const& cell : geometry) {
      if (cell.fluid.volume <= 0)
        continue;
      int const source = Index(cell.source);
      auto const& f = state[source];
      auto const m = ComputeMoments(f.data(), d3q19::cx, d3q19::cy, d3q19::cz);
      CellCollision<false> collision(
          f.data(), d3q19::cx.data(), d3q19::cy.data(), d3q19::cz.data(),
          MolecularRelaxation{0.5 + 3 * nu}, {}, {}, 0.);
      for (int q = 0; q < d3q19::ndir; ++q) {
        auto const c = Direction(q);
        double const value = collision.PopulationAfterCollision(
            f[q], Weight(q), c[0], c[1], c[2]);
        LBM_TEST_CHECK(std::isfinite(value) && value > 0);
        post[source][q] = value;
        initial_mass += cell.fluid.volume * f[q];
        for (int d = 0; d < 3; ++d)
          momentum[d] -= cell.fluid.volume * f[q] * c[d];
        noneq = std::max(
            noneq, std::abs(value - Equilibrium(Weight(q), c[0], c[1], c[2],
                                                m.rho, m.ux, m.uy, m.uz)));
      }
    }
  }
};

void WallReplay::CheckShear(bool gradient, double initial_speed) {
  using Input = ShearView::Input;
  using Range = ShearView::Range;
  CheckReturnGroups();
  using Clock = std::chrono::steady_clock;
  auto const start = Clock::now();
  Reconstruction reconstruction(*this, gradient);
  amrex::ParmParse params("test");
  bool protect = false, compact = false;
  params.query("compact", compact);
  double stress_gain = 1.;
  params.query("positivity", protect);
  params.query("stress_gain", stress_gain);
  LBM_TEST_CHECK((!protect || gradient) && stress_gain > 0 &&
                 std::isfinite(stress_gain) && (stress_gain == 1 || protect));
  LBM_TEST_CHECK(!compact || protect);
  Positivity positivity;
  params.query("storage", positivity.storage);
  bool const storage = positivity.storage;
  LBM_TEST_CHECK(!storage || protect);
  auto readback = [](double f, double w) {
    double const result = DecodePopulation(EncodePopulation(f, w), w);
    LBM_TEST_CHECK(std::isfinite(result) && result > 0);
    return result;
  };
  if (storage) {
    for (int q = 0; q < d3q19::ndir; ++q) {
      double const w = Weight(q);
      double const floor = PopulationReserve(w);
      for (double volume : {1., 0.03125, 1.e-10}) {
        double const mass = w * volume;
        double const cost = 2 * mass;
        double const beta = AvailableMass(mass, volume, w) / cost;
        double const value = (mass - beta * cost) / volume;
        LBM_TEST_CHECK(beta > 0 && beta < 1 &&
                       readback(value, w) >= 0.5 * floor);
      }
#if LBM_DISTRIBUTION_FP32
      LBM_TEST_CHECK(DecodePopulation(EncodePopulation(1.e-15, w), w) <= 0.);
#endif
    }
  }
  std::vector<Point> centers(cells);
  for (auto const& cell : m_geometry) {
    if (cell.fluid.volume <= 0)
      continue;
    for (int d = 0; d < 3; ++d)
      centers[Index(cell.source)][d] =
          cell.source[d] + cell.fluid.first_moment[d] / cell.fluid.volume -
          m_center[d];
  }
  if (gradient)
    reconstruction.BuildDeposits(*this, centers);
  if (protect)
    positivity.Build(*this, centers, reconstruction);
  std::vector<double> change(m_columns.size()), incident(m_columns.size());
  // Cache the unmodified incoming masses and the small set of dependent
  // paths. The final accounting pass below replays every contact afresh.
  struct ReturnPath {
    std::size_t first;
    int hits;
    double volume;
  };
  std::vector<ReturnPath> returns;
  std::vector<bool> returning_column(m_columns.size());
  // Coalesce identical direction samples before applying any flow values.
  using Source = std::pair<int, int>;
  std::vector<std::map<Source, case_io::TransportMoment>> inputs(
      m_columns.size());
  std::size_t cursor = 0;
  for (auto const& path : m_paths) {
    if (path.hits > 1)
      returns.push_back({cursor, path.hits, path.volume});
    for (int hit = 0; hit < path.hits; ++hit) {
      auto const& event = m_contacts[cursor++];
      double const share = event.second < 0 ? 1. : 0.5;
      for (int index : {event.first, event.second}) {
        if (index < 0)
          continue;
        auto& input = inputs[index][{path.source, path.q}];
        input.volume += path.volume * share;
        if (gradient)
          for (int d = 0; d < 3; ++d)
            input.first_moment[d] +=
                path.volume * share *
                (path.departure[d] - centers[path.source][d]);
        if (hit > 0)
          returning_column[index] = true;
      }
    }
  }
  LBM_TEST_CHECK(cursor == m_contacts.size());
  auto tangent = [](Point v, Point const& normal) {
    double const dot = Dot(v, normal);
    for (int d = 0; d < 3; ++d)
      v[d] -= dot * normal[d];
    return v;
  };
  // Store a three-component linear response per supported incident
  // direction. Geometry and wall stress stay fixed during the solve.
  struct ShearFacet {
    Facet const* geometry;
    Point target;
    bool dependent;
  };
  std::vector<ShearFacet> all;
  std::vector<std::size_t> affected;
  std::vector<Point> response(m_columns.size());
  for (auto const& entry : m_facets) {
    auto const& facet = entry.second;
    LBM_TEST_CHECK(!facet.columns.empty());
    bool dependent = false;
    std::array<Field, 4> rows{};
    for (auto [q, index] : facet.columns) {
      dependent |= returning_column[index];
      auto const c = Direction(q);
      rows[0][q] = std::sqrt(Weight(q) * m_columns[index].volume);
      for (int d = 0; d < 3; ++d)
        rows[d + 1][q] = -c[d] * rows[0][q];
    }
    if (dependent)
      affected.push_back(all.size());
    all.push_back({&facet, {}, dependent});
    // Orthogonalize the four rows in sqrt(volume * lattice weight)
    // coordinates. A dependent normal constraint is common on flat cuts.
    auto const weights = rows[0];
    double const scale = std::sqrt(std::inner_product(
        weights.begin(), weights.end(), weights.begin(), 0.));
    std::array<Point, 4> transform{};
    for (int axis = 0; axis < 3; ++axis)
      transform[axis + 1][axis] = 1.;
    for (int row = 0; row < 4; ++row) {
      auto& basis = rows[row];
      for (int pass = 0; pass < 2; ++pass)
        for (int prior = 0; prior < row; ++prior) {
          auto const& unit = rows[prior];
          double const projection =
              std::inner_product(unit.begin(), unit.end(), basis.begin(), 0.);
          for (int q = 0; q < d3q19::ndir; ++q)
            basis[q] -= projection * unit[q];
          for (int axis = 0; axis < 3; ++axis)
            transform[row][axis] -= projection * transform[prior][axis];
        }
      double const length = std::sqrt(
          std::inner_product(basis.begin(), basis.end(), basis.begin(), 0.));
      if (length <= 1.e-12 * scale) {
        basis.fill(0.);
        transform[row] = {};
        continue;
      }
      for (double& coefficient : transform[row])
        coefficient /= length;
      for (auto [q, index] : facet.columns) {
        basis[q] /= length;
        for (int axis = 0; axis < 3; ++axis)
          response[index][axis] += basis[q] * transform[row][axis];
      }
    }
    for (auto [q, index] : facet.columns)
      for (double& coefficient : response[index])
        coefficient *= weights[q] / m_columns[index].volume;
  }

  // Keep source cell, original direction and total path volume in
  // contiguous per-column ranges. Later hits may use the opposite direction.
  std::vector<Input> samples;
  std::vector<Point> offsets;
  std::vector<Range> ranges(m_columns.size());
  for (int i = 0; i < int(all.size()); ++i)
    for (auto [q, index] : all[i].geometry->columns)
      ranges[index] = {i, q, 0};
  for (std::size_t i = 0; i < ranges.size(); ++i) {
    for (auto const& [source, moment] : inputs[i]) {
      samples.push_back({source.first, source.second, moment.volume});
      if (gradient)
        offsets.push_back(moment.first_moment);
    }
    ranges[i].end = samples.size();
  }
  inputs.clear();
  // A later incident direction sees the sum of ALL earlier increments,
  // with independent volume shares for the two endpoints at each contact.
  // Independently compare signed ordered pairs with the uncompressed
  // forward event history. Repeated visits to the same column must add.
  if (protect) {
    using Pair = std::pair<int, int>;
    std::map<Pair, double> explicit_pairs, compact_pairs;
    for (auto const& path : returns)
      for (int j = 1; j < path.hits; ++j)
        for (int k = 0; k < j; ++k) {
          auto const& a = m_contacts[path.first + k];
          auto const& b = m_contacts[path.first + j];
          for (int earlier : {a.first, a.second})
            for (int later : {b.first, b.second})
              if (earlier >= 0 && later >= 0)
                explicit_pairs[{earlier, later}] += path.volume *
                                                    (a.second < 0 ? 1. : .5) *
                                                    (b.second < 0 ? 1. : .5);
        }
    for (auto const& row : m_reverse)
      for (auto const& pair : row.returns) {
        auto column = [&](int code) {
          auto key =
              case_io::WallFacetCell(row.center, m_steps, std::abs(code));
          return m_facets.at(key).columns.at(code < 0 ? d3q19::opposite[pair.q]
                                                      : pair.q);
        };
        compact_pairs[{column(pair.earlier), column(pair.later)}] +=
            pair.volume;
      }
    LBM_TEST_CHECK(explicit_pairs.size() == compact_pairs.size());
    for (auto const& [key, volume] : explicit_pairs)
      LBM_TEST_CHECK(std::abs(compact_pairs.at(key) - volume) < 1.e-12);
  }
  auto assemble = [&]() {
    ShearReturnPlan::Assembly graph;
    std::vector<int> frame(all.size(), -1);
    auto register_facet = [&](int index) {
      int const id = ranges[index].facet;
      if (frame[id] < 0) {
        auto const& normal = all[id].geometry->normal;
        Point axis{};
        int smallest = 0;
        for (int d = 1; d < 3; ++d)
          if (std::abs(normal[d]) < std::abs(normal[smallest]))
            smallest = d;
        axis[smallest] = 1;
        auto first = Cross(normal, axis);
        double const length = std::sqrt(Dot(first, first));
        LBM_TEST_CHECK(length > 0 &&
                       std::abs(Dot(normal, normal) - 1) < 1.e-12);
        for (auto& v : first)
          v /= length;
        frame[id] = int(graph.frames.size());
        graph.frames.push_back({id, first, Cross(normal, first)});
      }
      return frame[id];
    };
    for (auto const& path : returns)
      for (int j = 1; j < path.hits; ++j) {
        auto const& later = m_contacts[path.first + j];
        for (int k = 0; k < j; ++k) {
          auto const& earlier = m_contacts[path.first + k];
          double const volume = path.volume * (later.second < 0 ? 1. : 0.5) *
                                (earlier.second < 0 ? 1. : 0.5);
          for (int row : {later.first, later.second}) {
            if (row < 0)
              continue;
            int const target = register_facet(row);
            for (int column : {earlier.first, earlier.second})
              if (column >= 0)
                graph.Add(target, register_facet(column), volume,
                          Direction(ranges[row].q), response[column]);
          }
        }
      }
    return ShearReturnPlan(graph);
  };
  auto const factor_start = Clock::now();
  auto const plan = assemble();
  double const factor_us =
      std::chrono::duration<double, std::micro>(Clock::now() - factor_start)
          .count();
  ShearReturnPlan::Scratch scratch;
  std::vector<Point> rhs_values(all.size()), normals, targets;
  for (auto const& facet : all)
    normals.push_back(facet.geometry->normal);
  std::vector<double> base(incident.size());
  double const setup_us =
      std::chrono::duration<double, std::micro>(Clock::now() - start).count();
  ShearView const view{samples, offsets, ranges, response, normals, plan};
  auto direct = [&]() {
    return view.Solve(incident, targets, change, rhs_values, scratch);
  };
  bool const coupled = m_coupled_steps > 0;
  LBM_TEST_CHECK(!coupled || m_samples.size() == all.size());
  CoupledFlow flow(m_samples);
  if (compact) {
    std::vector<Path>().swap(m_paths);
    std::vector<Contact>().swap(m_contacts);
    std::vector<ReturnPath>().swap(returns);
  }
  for (int scenario = 0; scenario < (coupled ? m_coupled_steps : 4);
       ++scenario) {
    bool const varying = coupled || scenario == 3;
    double const speed = coupled         ? initial_speed
                         : scenario == 0 ? 0.
                                         : (scenario == 2 ? -0.03 : 0.03);
    Point const velocity{speed, 0.3 * speed, -0.2 * speed};
    Field initial{};
    for (int q = 0; q < d3q19::ndir; ++q) {
      auto const c = Direction(q);
      initial[q] = Equilibrium(Weight(q), c[0], c[1], c[2], 1., velocity[0],
                               velocity[1], velocity[2]);
    }

    if (storage && scenario == 0)
      for (int q = 0; q < d3q19::ndir; ++q)
        initial[q] = readback(initial[q], Weight(q));
    double stress_max = 0;
    if (coupled) {
      // All wall samples use the old state, including on return paths.
      // Both direct and reflected routes use post-collision populations.
      if (scenario == 0)
        std::fill(flow.state.begin(), flow.state.end(), initial);
      flow.Sample(m_samples);
      flow.Collide(m_geometry);
      if (protect)
        positivity.Reset();
      if (gradient)
        reconstruction.Apply(flow.post, protect ? &positivity : nullptr);
    }
    auto incoming = [&](int source, int q) {
      if (coupled)
        return flow.post[source][q];
      if (!varying)
        return initial[q];
      // A non-equilibrium xy perturbation has zero mass and momentum.
      return initial[q] + 0.0001 * Weight(q) * d3q19::cx[q] * d3q19::cy[q] *
                              (source % 11 - 5);
    };
    auto reconstructed = [&](Path const& path) {
      double value = incoming(path.source, path.q);
      if (gradient) {
        Point offset{};
        for (int d = 0; d < 3; ++d)
          offset[d] = path.departure[d] - centers[path.source][d];
        value += Dot(reconstruction.slopes[path.source][path.q], offset);
        LBM_TEST_CHECK(std::isfinite(value) && value > 0);
      }
      return value;
    };
    targets.clear();
    for (std::size_t i = 0; i < all.size(); ++i) {
      auto& stencil = all[i];
      auto const& facet = *stencil.geometry;
      Point const u =
          tangent(coupled ? flow.sampled[i] : velocity, facet.normal);
      double const magnitude = std::sqrt(Dot(u, u));
      auto const wall =
          coupled ? SpaldingLaw::Solve(magnitude, m_samples[i].distance,
                                       CoupledFlow::nu, flow.density[i])
                  : SpaldingLaw::Solve(magnitude, 0.5, 1.e-5, 1.);
      stress_max = std::max(stress_max, wall.stress_magnitude);
      LBM_TEST_CHECK(wall.converged);

      Point target{};
      if (magnitude > 0)
        for (int d = 0; d < 3; ++d)
          target[d] = -stress_gain * facet.area * wall.stress_magnitude * u[d] /
                      magnitude;

      stencil.target = target;
      targets.push_back(target);
    }
    // Independent reference gathers the uncompressed initial samples.
    auto original_gather = [&]() {
      std::fill(base.begin(), base.end(), 0.);
      cursor = 0;
      for (auto const& path : m_paths) {
        double const delta = reconstructed(path) - Weight(path.q);
        for (int hit = 0; hit < path.hits; ++hit) {
          auto const& event = m_contacts[cursor++];
          double const mass =
              path.volume * (event.second < 0 ? 1. : 0.5) * delta;
          base[event.first] += mass;
          if (event.second >= 0)
            base[event.second] += mass;
        }
      }
    };
    // Compare the current field to the prescribed impulse before applying
    // the next correction. The last, independent pass only accumulates loads.
    auto sweep = [&](bool subset, Ledger* ledger) {
      double residual = 0;
      auto const count = subset ? affected.size() : all.size();
      for (std::size_t i = 0; i < count; ++i) {
        auto const& stencil = all[subset ? affected[i] : i];
        auto const& facet = *stencil.geometry;
        Point bounce{}, current{};
        double balance = 0;

        for (auto [q, index] : facet.columns) {
          auto const c = Direction(q);
          double const volume = m_columns[index].volume;
          double const impulse = -2 * incident[index];
          double const correction = volume * change[index];
          balance += correction;

          for (int d = 0; d < 3; ++d) {
            bounce[d] += c[d] * impulse;
            current[d] -= c[d] * correction;
          }
          if (ledger)
            ledger->Add(facet.center, c, impulse - correction);
        }
        auto const shear = tangent(bounce, facet.normal);
        Point rhs{};
        residual = std::max(residual, std::abs(balance));
        for (int d = 0; d < 3; ++d) {
          rhs[d] = stencil.target[d] - shear[d];
          residual = std::max(residual, std::abs(current[d] - rhs[d]));
        }
        if (ledger)
          continue;
        // Returning links couple the incident values at different facets.
        // Half relaxation suppresses alternating errors in the reentrant cut.
        for (auto const& link : facet.columns) {
          int const index = link.second;
          double const next = Dot(response[index], rhs);
          change[index] =
              stencil.dependent ? 0.5 * (change[index] + next) : next;
        }
      }
      LBM_TEST_CHECK(std::isfinite(residual));
      return residual;
    };
    constexpr int max_iterations = 100;
    constexpr double tolerance = 1.e-13;

    auto reference = [&]() {
      std::fill(change.begin(), change.end(), 0.);
      incident = base;
      int iterations = 1;
      double remaining = sweep(false, nullptr);
      while (!affected.empty() && remaining > tolerance) {
        LBM_TEST_CHECK(iterations < max_iterations);
        ++iterations;
        for (auto i : affected)
          for (auto const& link : all[i].geometry->columns)
            incident[link.second] = base[link.second];
        for (auto const& path : returns) {
          double prefix = 0;
          for (int hit = 0; hit < path.hits; ++hit) {
            auto const& event = m_contacts[path.first + hit];
            double const share = event.second < 0 ? 1. : 0.5;
            double delta = 0;
            for (int index : {event.first, event.second}) {
              if (index < 0)
                continue;
              incident[index] += share * path.volume * prefix;
              delta += share * change[index];
            }
            prefix += delta;
          }
        }
        remaining = sweep(true, nullptr);
      }

      return iterations;
    };
    // Warm up each path once. Include the same incident-to-correction
    // stages for both, timing the input gather separately from the solve.
    if (!compact)
      original_gather();
    int const iterations = compact ? 0 : reference();
    auto const expected = change;
    view.Gather(incoming, reconstruction, incident);
    if (compact)
      base = incident;
    double gather_error = 0;
    for (std::size_t i = 0; i < base.size(); ++i)
      gather_error = std::max(gather_error, std::abs(base[i] - incident[i]));
    int const direct_iterations = direct();
    constexpr int repeats = 7;
    std::array<double, repeats> old_input{}, new_input{}, old_solve{},
        new_solve{};
    auto time_us = [](auto&& task) {
      auto const before = Clock::now();
      task();
      return std::chrono::duration<double, std::micro>(Clock::now() - before)
          .count();
    };
    for (int trial = 0; !compact && trial < repeats; ++trial) {
      auto old_run = [&]() {
        old_input[trial] = time_us(original_gather);
        old_solve[trial] =
            time_us([&]() { LBM_TEST_CHECK(reference() == iterations); });
      };
      auto new_run = [&]() {
        new_input[trial] =
            time_us([&]() { view.Gather(incoming, reconstruction, incident); });
        new_solve[trial] =
            time_us([&]() { LBM_TEST_CHECK(direct() == direct_iterations); });
      };
      if (trial % 2 == 0) {
        old_run();
        new_run();
      } else {
        new_run();
        old_run();
      }
    }
    // Keep the state and the diagnostic bounce independent of which
    // timing trial ran last. Both use the same compressed incident sums.
    if (!compact) {
      view.Gather(incoming, reconstruction, incident);
      LBM_TEST_CHECK(direct() == direct_iterations);
    }
    auto median = [](auto times) {
      std::sort(times.begin(), times.end());
      return times[times.size() / 2];
    };
    auto const reference_us = median(old_solve), solve_us = median(new_solve);
    double difference = 0;
    for (std::size_t i = 0; i < change.size(); ++i) {
      LBM_TEST_CHECK(std::isfinite(expected[i]) && std::isfinite(change[i]));
      if (!compact)
        difference = std::max(difference, std::abs(expected[i] - change[i]));
    }
    int excess_groups = 0;
    double worst_excess = 0;
    std::vector<double> exact;
    if (storage && !compact)
      exact.assign(change.size(), 1.);
    double target_loss = 0, guard_us = 0, scan_us = 0, raw_minimum = 1;
    if (protect && !compact) {
      // Time a check-only path scan without allocation, load or torque work.
      scan_us = time_us([&]() {
        std::size_t hit_index = 0;
        for (auto const& path : m_paths) {
          double value = reconstructed(path);
          for (int k = 0; k < path.hits; ++k) {
            auto const& hit = m_contacts[hit_index++];
            raw_minimum = std::min(raw_minimum, value + change[hit.first]);
            if (hit.second >= 0)
              raw_minimum = std::min(raw_minimum, value + change[hit.second]);
            value += hit.second < 0
                         ? change[hit.first]
                         : 0.5 * (change[hit.first] + change[hit.second]);
          }
        }
      });
    }
    if (protect) {
      // Independent path-wise admissible factor, before the spin bound.
      if (storage && !compact) {
        std::size_t index = 0;
        for (auto const& path : m_paths) {
          double const f = reconstructed(path);
          double prefix = 0;
          for (int j = 0; j < path.hits; ++j) {
            auto const& h = m_contacts[index++];
            for (int column : {h.first, h.second}) {
              if (column < 0)
                continue;
              double const delta = prefix + change[column];
              auto& factor = exact[positivity.group[column]];
              if (delta < 0)
                factor = std::min(factor, f / (-delta));
            }
            prefix += h.second < 0 ? change[h.first]
                                   : 0.5 * (change[h.first] + change[h.second]);
          }
        }
      }
      guard_us = time_us([&]() {
        positivity.LimitChanges(change);
        if (!exact.empty()) {
          for (std::size_t i = 0; i < exact.size(); ++i) {
            double const excess = exact[i] - positivity.scale[i];
            LBM_TEST_CHECK(excess >= -1.e-12);
            if (excess > 1.e-10)
              ++excess_groups;
            worst_excess = std::max(worst_excess, excess);
          }
        }
        positivity.LimitWriteback(reconstruction, flow.post, change);
      });
      // Scaling the complete connected response blends the requested
      // impulse with the original uncorrected bounce, including all returns.
      if (positivity.limited_groups) {
        for (auto& stencil : all) {
          auto const& facet = *stencil.geometry;
          double const alpha = positivity.Factor(facet.columns.begin()->second);
          if (alpha == 1)
            continue;
          Point bounce{};
          for (auto const& [q, index] : facet.columns) {
            auto const c = Direction(q);
            for (int d = 0; d < 3; ++d)
              bounce[d] -= 2 * incident[index] * c[d];
          }
          auto const original = tangent(bounce, facet.normal);
          for (int d = 0; d < 3; ++d) {
            double const loss = (1 - alpha) * (stencil.target[d] - original[d]);
            target_loss = std::max(target_loss, std::abs(loss));
            stencil.target[d] -= loss;
          }
        }
      }
    }
    std::fill(incident.begin(), incident.end(), 0.);
    Ledger contact, endpoint, projected, extra, deposited;
    std::vector<Point> spin(cells);
    std::vector<Field> reflected(cells);
    double minimum = 1, mass = 0;

    cursor = 0;
    for (auto const& path : m_paths) {
      double const rest = Weight(path.q);
      double const original_value = reconstructed(path);
      double value = original_value;
      auto const original = Direction(path.q);
      endpoint.Add(path.departure, original, -path.volume * (value - rest));
      projected.Add(centers[path.source], original,
                    -path.volume * (value - rest));

      for (int event = 0; event < path.hits; ++event) {
        auto const& hit = m_contacts[cursor++];
        double const share = hit.second < 0 ? 1. : 0.5;
        double delta = 0;
        for (int column : {hit.first, hit.second}) {
          if (column < 0)
            continue;
          incident[column] += share * path.volume * (value - rest);
          delta += share * change[column];
          minimum = std::min(minimum, value + change[column]);
        }
        auto const c = Direction(event % 2 ? d3q19::opposite[path.q] : path.q);
        contact.Add(hit.arm, c, -path.volume * (2 * (value - rest) + delta));
        extra.Add(hit.arm, c,
                  -path.volume * (2 * (value - original_value) + delta));
        value += delta;
      }
      auto const last =
          Direction(path.hits % 2 ? d3q19::opposite[path.q] : path.q);
      endpoint.Add(path.arrival, last, path.volume * (value - rest));
      projected.Add(centers[path.target], last, path.volume * (value - rest));
      double const increment = path.volume * (value - original_value);
      mass += increment;
      reflected[path.target][path.hits % 2 ? d3q19::opposite[path.q]
                                           : path.q] += path.volume * value;
      deposited.Add(centers[path.target], last, increment);
      Point offset{};
      for (int d = 0; d < 3; ++d)
        offset[d] = path.arrival[d] - centers[path.target][d];
      auto const moment = Cross(offset, last);
      for (int d = 0; d < 3; ++d)
        spin[path.target][d] += increment * moment[d];
    }
    LBM_TEST_CHECK(cursor == m_contacts.size());
    Ledger at_centroid;
    double const residual = compact ? 0 : sweep(false, &at_centroid);
    LBM_TEST_CHECK(residual <= tolerance);
    LBM_TEST_CHECK(minimum > 0);
    double route_error = 0, angular_error = 0, odd_error = 0;
    if (gradient)
      reconstruction.DepositChanges(change, centers, reflected, spin, contact,
                                    route_error, angular_error, odd_error,
                                    compact);
    // Isolate the additional torque relative to unmodified reflection.
    // Include direct arrivals when checking positivity of the couple.
    for (auto const& cell : m_geometry) {
      if (cell.fluid.volume <= 0)
        continue;
      for (int q = 0; q < d3q19::ndir; ++q)
        for (auto const& route : cell.directions[q].routes)
          if (!route.reflections)
            reflected[Index(route.target)][q] +=
                incoming(Index(cell.source), q) * route.departure.volume;
    }
    if (gradient)
      for (int i = 0; i < cells; ++i)
        for (int q = 0; q < d3q19::ndir; ++q)
          reflected[i][q] += reconstruction.straight[i][q];
    auto const before = reflected;
    Point projection{};
    double spin_error = 0, peak = 0, minimum_cell = 1;
    RestoreSpin(centers, spin, reflected, projection, spin_error, peak);
    double final_mass = 0, min_readback = 1, stored_mass = 0;
    auto restored = deposited;
    for (auto const& cell : m_geometry) {
      if (cell.fluid.volume <= 0)
        continue;
      int const index = Index(cell.source);
      for (int q = 0; q < d3q19::ndir; ++q) {
        auto const value = reflected[index][q];
        LBM_TEST_CHECK(std::isfinite(value) && value > 0);
        if (coupled) {
          flow.state[index][q] = value / cell.fluid.volume;
          if (storage) {
            auto& f = flow.state[index][q];
            LBM_TEST_CHECK(f >= PopulationReserve(Weight(q)));
            f = readback(f, Weight(q));
            min_readback = std::min(min_readback, f);
            stored_mass += cell.fluid.volume * f;
          }
          final_mass += value;
          for (int d = 0; d < 3; ++d)
            flow.momentum[d] += value * Direction(q)[d];
        }
        minimum_cell = std::min(minimum_cell, value / cell.fluid.volume);
        restored.Add(centers[index], Direction(q), value - before[index][q]);
      }
    }
    double momentum_error = 0;
    if (coupled) {
      for (int d = 0; d < 3; ++d)
        momentum_error = std::max(
            momentum_error, std::abs(flow.momentum[d] - contact.force[d]));
    }
    if (protect) {
      std::uint64_t hash = 14695981039346656037ULL;
      for (auto const& field : flow.state)
        for (double value : field) {
          std::uint64_t bits;
          std::memcpy(&bits, &value, sizeof(bits));
          hash = (hash ^ bits) * 1099511628211ULL;
        }
      std::cout << std::setprecision(16) << "guard_state step=" << scenario + 1
                << " excess_groups=" << excess_groups
                << " worst_excess=" << worst_excess
                << " min_readback=" << min_readback << " quantization="
                << (storage
                        ? std::abs(stored_mass - final_mass) / flow.initial_mass
                        : 0.)
                << " hash=" << hash << " paths=" << m_paths.size()
                << " contacts=" << m_contacts.size()
                << " min_cell=" << minimum_cell
                << " scale=" << positivity.min_scale
                << " momentum_error=" << momentum_error
                << " guard_us=" << guard_us << " target_loss=" << target_loss
                << "\n";
      if (compact)
        continue;
    }
    std::cout << std::setprecision(16) << "shear_path speed=" << speed;
    if (coupled)
      std::cout << " step=" << scenario + 1
                << " sample_error=" << flow.sample_error
                << " noneq=" << flow.noneq << " stress_max=" << stress_max
                << " drift="
                << std::abs(final_mass - flow.initial_mass) / flow.initial_mass
                << " momentum_error=" << momentum_error
                << " sources=" << flow.gather.sources.size();
    if (gradient)
      std::cout << " affine_error=" << reconstruction.affine_error
                << " gradient_max=" << reconstruction.max_slope
                << " probe_limiter=" << reconstruction.probe_limiter
                << " limited=" << reconstruction.limited
                << " limiter=" << reconstruction.min_limiter
                << " closure=" << reconstruction.closure
                << " gather_error=" << gather_error
                << " route_error=" << route_error
                << " angular_error=" << angular_error
                << " deposits=" << reconstruction.deposits.size()
                << " deposit_bytes="
                << reconstruction.deposits.size() *
                       sizeof(Reconstruction::Deposit)
                << " odd_error=" << odd_error
                << " moment_bytes=" << offsets.size() * sizeof(Point);
    if (protect)
      std::cout << " raw_min=" << raw_minimum << " scan_us=" << scan_us
                << " guard_bytes=" << positivity.StaticBytes()
                << " receivers=" << positivity.receivers.size()
                << " guard_rows=" << positivity.bounds.size()
                << " singles=" << positivity.singles.size()
                << " chains=" << positivity.chains.size()
                << " chain_hits=" << positivity.hits.size()
                << " guard_us=" << guard_us
                << " base_bound=" << positivity.min_base
                << " scale=" << positivity.min_scale
                << " spin_risks=" << positivity.spin_risks
                << " spin_factor=" << positivity.min_final
                << " limited_groups=" << positivity.limited_groups
                << " limited_multi=" << positivity.limited_multi
                << " slope_guards=" << positivity.limited_slopes
                << " target_loss=" << target_loss << " gain=" << stress_gain;
    std::cout << " paths=" << m_paths.size() << " repeated=" << returns.size()
              << " affected=" << affected.size() << " facets=" << all.size()
              << " reference_iterations=" << iterations
              << " iterations=" << direct_iterations << " varying=" << varying
              << " groups=" << plan.DirectGroups()
              << " largest=" << plan.Largest()
              << " sparse_blocks=" << plan.SparseBlocks()
              << " plan_bytes=" << plan.Bytes() << " samples=" << samples.size()
              << " sample_bytes=" << samples.size() * sizeof(Input)
              << " range_bytes=" << ranges.size() * sizeof(Range)
              << " response_bytes=" << response.size() * sizeof(Point)
              << " factor_us=" << factor_us << " repeats=" << repeats
              << " reference_input_us=" << median(old_input)
              << " input_us=" << median(new_input)
              << " condition=" << plan.Condition()
              << " inverse_error=" << plan.InverseError()
              << " difference=" << difference << " setup_us=" << setup_us
              << " reference_us=" << reference_us << " solve_us=" << solve_us
              << " residual=" << residual << " min_f=" << minimum
              << " mass_error=" << std::abs(mass)
              << " endpoint_error=" << contact.Error(endpoint)
              << " centroid_gap=" << contact.Error(at_centroid)
              << " projection_gap=" << contact.Error(projected)
              << " extra_gap=" << extra.Error(deposited)
              << " restored_error=" << extra.Error(restored)
              << " spin_error=" << spin_error << " spin_peak=" << peak
              << " min_cell=" << minimum_cell
              << " torque=" << std::sqrt(Dot(contact.torque, contact.torque))
              << "\n";
  }
}
} // namespace lbm3d::tests
