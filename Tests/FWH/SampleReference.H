#ifndef LBM3D_TEST_FWH_SAMPLE_REFERENCE_H_
#define LBM3D_TEST_FWH_SAMPLE_REFERENCE_H_
#include "CaseMapping.H"
#include "FwhSampling.H"
#include "OutputMask.H"
#include "RunRefinedPackage.H"
#include "RunSinglePackage.H"
#include <AMReX_BoxIterator.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <Driver.H>
#include <FixedHierarchyDriver.H>
#include <InitialStateWriter.H>
#include <PhysicalPopulations.H>
#include <bit>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace {
using namespace lbm3d;
namespace mpi = amrex::ParallelDescriptor;
using Values = std::array<double, 4>;
using Hash = std::uint64_t;
void Add(Hash& value, Hash word) { value = (value ^ word) * 1099511628211ULL; }
void Reduce(Hash& value) {
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_UINT64_T, MPI_BXOR,
                               mpi::Communicator()));
}
AMREX_GPU_HOST_DEVICE Moments Exact(double x, double y, double z) {
  return {1. + .002 * x * y * z, .01 * x + .001 * y * z,
          .007 * y + .003 * x * z, .006 * z + .002 * x * y};
}
// An independent, single-rank, cell-by-cell reference for the small tests.
// All 19 stored slots are hashed only over valid cells, before and after
// sampling runs. No rank gathers any other rank's grid.
Hash State(LBM3D const& solver) {
  Hash hash = 0;
  auto const& state = solver.DistributionState();
  for (amrex::MFIter it(state); it.isValid(); ++it) {
    auto const& fab = state[it];
    amrex::Vector<Population> data(fab.size());
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, fab.dataPtr(),
                     fab.dataPtr() + fab.size(), data.begin());
    auto const box = fab.box();
    Hash part = it.index() + 1;
    for (int q = 0; q < 19; ++q)
      for (amrex::BoxIterator cell(it.validbox()); cell.ok(); ++cell)
        Add(part, std::bit_cast<Hash>(
                      double(data[q * box.numPts() + box.index(cell())])));
    hash ^= part;
  }
  Reduce(hash);
  return hash;
}
std::vector<Moments> Reference(LBM3D const& solver) {
  auto const& state = solver.DistributionState();
  auto const reader = solver.MakePhysicalPopulationReader();
  auto const domain = solver.DomainGeometry().Domain();
  std::vector<Moments> result(domain.numPts());
  for (amrex::MFIter it(state); it.isValid(); ++it) {
    auto const box = it.validbox();
    auto const field = state.const_array(it);
    auto const local = it.LocalIndex();
    amrex::Gpu::DeviceVector<Moments> device(box.numPts());
    auto* raw = device.data();
    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      raw[box.index(amrex::IntVect(i, j, k))] =
          reader.ReadMoments(field, local, i, j, k);
    });
    std::vector<Moments> host(box.numPts());
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, device.begin(), device.end(),
                     host.begin());
    for (amrex::BoxIterator cell(box); cell.ok(); ++cell)
      result[domain.index(cell())] = host[box.index(cell())];
  }
  return result;
}
Values Interpolate(std::array<double, 3> const& point,
                   amrex::Geometry const& geometry,
                   std::vector<Moments> const& field) {
  amrex::IntVect lo;
  Values sum{};
  double t[3];
  for (int d = 0; d < 3; ++d) {
    auto x = (point[d] - geometry.ProbLo(d)) / geometry.CellSize(d) - .5;
    lo[d] = int(std::floor(x));
    t[d] = x - lo[d];
  }
  for (int i = 0; i <= 1; ++i)
    for (int j = 0; j <= 1; ++j)
      for (int k = 0; k <= 1; ++k) {
        auto weight = (i ? t[0] : 1 - t[0]) * (j ? t[1] : 1 - t[1]) *
                      (k ? t[2] : 1 - t[2]);
        if (weight == 0.)
          continue;
        auto const m =
            field.at(geometry.Domain().index(lo + amrex::IntVect(i, j, k)));
        sum[0] += weight * m.rho;
        sum[1] += weight * m.ux;
        sum[2] += weight * m.uy;
        sum[3] += weight * m.uz;
      }
  return sum;
}
void Receive(bool manufactured, fwh::Group const& group, LBM3D const& solver,
             fwh::Macro const* device, std::size_t n) {
  std::vector<fwh::Macro> samples(n);
  if (n)
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, device, device + n,
                     samples.begin());
  auto const& geometry = solver.DomainGeometry();
  auto ref = mpi::NProcs() == 1 ? Reference(solver) : std::vector<Moments>{};
  std::size_t slot = 0;
  Hash hash = 0;
  double error = 0, analytic = 0;
  for (auto const& surface : group.surfaces)
    for (auto const& point : surface.points) {
      auto const sample = samples.at(slot++);
      Values values{sample.rho, sample.ux, sample.uy, sample.uz};
      Hash part = 14695981039346656037ULL;
      for (auto c : surface.name)
        Add(part, c);
      Add(part, point.id);
      for (double value : values)
        Add(part, std::bit_cast<Hash>(value));
      hash ^= part;
      if (!ref.empty()) {
        auto expected = Interpolate(point.centroid, geometry, ref);
        for (int d = 0; d < 4; ++d)
          error = std::max(error, std::abs(values[d] - expected[d]));
      }
      if (manufactured && solver.Step() == 0) {
        auto const& p = point.centroid;
        auto m = Exact(p[0] / 32, p[1] / 32, p[2] / 32);
        Values expected{m.rho, m.ux, m.uy, m.uz};
        for (int d = 0; d < 4; ++d)
          analytic = std::max(analytic, std::abs(values[d] - expected[d]));
      }
    }
  AMREX_ALWAYS_ASSERT(slot == n);
  Reduce(hash);
  mpi::ReduceRealMax(analytic);
  AMREX_ALWAYS_ASSERT(error < 3.e-14 && analytic < 1.e-8);
  amrex::Print() << "FRAME " << group.name << " " << group.level << " "
                 << solver.Step() << " " << std::setprecision(17)
                 << solver.Time() << " " << hash << " " << error << " "
                 << analytic << "\n";
}

fwh::Request ReadRequest(std::string const& path, bool manufactured) {
  std::ifstream file(path);
  AMREX_ALWAYS_ASSERT(file.good());
  std::ostringstream text;
  text << file.rdbuf();
  auto groups = input::ParseFwhGroups(path, text.str());
  return {std::move(groups),
          [manufactured](auto const& group, LBM3D const& solver,
                         fwh::Macro const* device, std::size_t n) {
            Receive(manufactured, group, solver, device, n);
          }};
}

} // namespace
#endif
