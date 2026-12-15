#ifndef LBM3D_TESTS_WALL_SAMPLING_AUDIT_H_
#define LBM3D_TESTS_WALL_SAMPLING_AUDIT_H_
#include "WallSampling.H"
#include "TestCheck.H"
#include "Spalding.H"
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace lbm3d::tests {
// Hash the global facet and ordered stencil, never rank-local indices.
inline unsigned long long SampleHash(WallSample const& sample) {
  unsigned long long hash = 14695981039346656037ULL;
  auto add = [&](double value) {
    unsigned long long bits;
    static_assert(sizeof(bits) == sizeof(value));
    std::memcpy(&bits, &value, sizeof(bits));
    hash = (hash ^ bits) * 1099511628211ULL;
    hash ^= hash >> 29;
  };
  for (int d = 0; d < 3; ++d)
    add(sample.facet[d]);
  add(sample.distance);
  add(sample.simplex);
  for (int i = 0; i < sample.count; ++i) {
    for (int d = 0; d < 3; ++d)
      add(sample.support[i].cell[d]);
    add(sample.support[i].weight);
  }
  return hash;
}

inline void AuditSampling(amrex::EBFArrayBoxFactory const& factory, int steps,
                          amrex::Box domain, std::string const& shape,
                          int sample_index) {
  using namespace amrex;
  BoxArray patches(domain);
  if (shape == "gap") {
    Box left = domain, right = domain;
    left.setBig(0, 5 * steps - 1);
    right.setSmall(0, 6 * steps);
    BoxList list(left);
    list.push_back(right);
    patches = BoxArray(list);
  }
  std::map<case_io::CellIndex, case_io::Point3> positions;
  long counts[10]{};
  unsigned long long fingerprint = 0;
  double error = 0, stress_error = 0;
  std::vector<WallSample> rows;
  std::vector<case_io::Point3> points, normals;
  for (MFIter tile(factory.getVolFrac()); tile.isValid(); ++tile) {
    auto const type =
        factory.getMultiEBCellFlagFab()[tile].getType(tile.validbox());
    LBM_TEST_CHECK(type != FabType::multivalued);
    if (type != FabType::singlevalued)
      continue;
    WallSampling builder(factory, tile, steps, domain, patches);
    for (BoxIterator it(tile.validbox()); it.ok(); ++it) {
      if (!factory.getMultiEBCellFlagFab()[tile](it()).isSingleValued())
        continue;
      case_io::Point3 center{}, normal{};
      for (int d = 0; d < 3; ++d) {
        center[d] =
            (it()[d] + 0.5 + factory.getBndryCent()[tile](it(), d)) / steps;
        normal[d] = -factory.getBndryNormal()[tile](it(), d);
      }
      ++counts[0];
      auto sample = builder.Build(it(), center, normal);
      fingerprint ^= SampleHash(sample);
      if (shape == "slit" && center[0] < 5.5) {
        ++counts[7];
        LBM_TEST_CHECK(sample.count == 0);
      }
      if (shape == "plane") {
        LBM_TEST_CHECK(normal[0] < -0.999999);
        bool const inside = center[1] >= 0.5 && center[1] <= 11.5 &&
                            center[2] >= 0.5 && center[2] <= 11.5;
        LBM_TEST_CHECK((sample.count > 0) == inside);
      }
      if (!sample.count) {
        if (!counts[1]) {
          // A rejection from another geometry must not satisfy this case.
          std::ostringstream message;
          message << "No visible fluid stencil case=" << sample_index
                  << " at EB2 facet " << it()
                  << ". Refine the gap or extend the finest patch.\n";
          std::cerr << message.str();
        }
        ++counts[1];
        continue;
      }
      LBM_TEST_CHECK(sample.distance >= 1 && sample.distance <= 2.5);
      counts[6] += sample.simplex;
      counts[9] += sample.extended;
      counts[2] += sample.count;
      counts[3] += sample.distance != 1.5;
      for (int i = 0; i < sample.count; ++i) {
        auto const& entry = sample.support[i];
        LBM_TEST_CHECK(entry.weight > 0 && entry.weight <= 1);
        auto const& c = entry.cell;
        case_io::Point3 pos{};
        LBM_TEST_CHECK(builder.SourcePosition(c, pos));
        auto const [it_pos, added] =
            positions.emplace(case_io::CellIndex{c[0], c[1], c[2]}, pos);
        LBM_TEST_CHECK(added || it_pos->second == pos);
        counts[8] += pos != case_io::Point3{c[0] + 0.5, c[1] + 0.5, c[2] + 0.5};
        counts[4] += !coarsen(tile.validbox(), steps).contains(entry.cell);
      }
      for (int d = 0; d < 3; ++d)
        center[d] += sample.distance * normal[d];
      points.push_back(center);
      normals.push_back(normal);
      rows.push_back(sample);
    }
  }
  WallGather const gather(rows);
  counts[5] = long(gather.sources.size());
  std::vector<double> values(gather.sources.size(), 1.);
  for (std::size_t i = 0; i < rows.size(); ++i)
    LBM_TEST_CHECK(std::abs(gather.Interpolate(i, values) - 1) < 1.e-13);
  for (double speed : {0., 0.003, -0.003}) {
    std::vector<case_io::Point3> velocity(rows.size());
    for (int d = 0; d < 3; ++d) {
      for (std::size_t j = 0; j < values.size(); ++j) {
        auto const& c = gather.sources[j];
        values[j] = speed * positions.at({c[0], c[1], c[2]})[d];
      }
      for (std::size_t i = 0; i < rows.size(); ++i) {
        double const value = gather.Interpolate(i, values);
        LBM_TEST_CHECK(std::isfinite(value));
        error = std::max(error, std::abs(value - speed * points[i][d]));
        velocity[i][d] = value;
      }
    }
    for (std::size_t i = 0; i < rows.size(); ++i) {
      auto stress = [&](case_io::Point3 u) {
        double dot = 0, mag = 0;
        for (int d = 0; d < 3; ++d)
          dot += u[d] * normals[i][d];
        for (int d = 0; d < 3; ++d) {
          double const t = u[d] - dot * normals[i][d];
          mag += t * t;
        }
        auto const wall =
            SpaldingLaw::Solve(std::sqrt(mag), rows[i].distance, 1.e-5, 1.);
        LBM_TEST_CHECK(wall.converged && std::isfinite(wall.stress_magnitude));
        return wall.stress_magnitude;
      };
      auto reference = points[i];
      for (double& x : reference)
        x *= speed;
      stress_error = std::max(
          stress_error, std::abs(stress(reference) - stress(velocity[i])));
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, &fingerprint, 1, MPI_UNSIGNED_LONG_LONG, MPI_BXOR,
                ParallelDescriptor::Communicator());
  ParallelDescriptor::ReduceLongSum(counts, 10);
  ParallelDescriptor::ReduceRealMax(error);
  ParallelDescriptor::ReduceRealMax(stress_error);
  LBM_TEST_CHECK(counts[0] > 0 && error < 1.e-13 && stress_error < 1.e-13);
  if (ParallelDescriptor::IOProcessor())
    std::cout << std::setprecision(16) << "sampling facets=" << counts[0]
              << " rejected=" << counts[1] << " entries=" << counts[2]
              << " shifted=" << counts[3] << " off_box=" << counts[4]
              << " local_unique=" << counts[5] << " simplex=" << counts[6]
              << " blocked=" << counts[7] << " error=" << error
              << " stress_error=" << stress_error << " cut_links=" << counts[8]
              << " extended=" << counts[9] << " fingerprint=" << fingerprint
              << " case=" << sample_index << '\n';
}
} // namespace lbm3d::tests
#endif
