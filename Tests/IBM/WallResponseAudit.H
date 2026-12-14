#ifndef LBM3D_TEST_WALL_RESPONSE_AUDIT_H_
#define LBM3D_TEST_WALL_RESPONSE_AUDIT_H_
#include <WallSpinGuard.H>
#include <WallResponsePlan.H>
#include <AMReX_Print.H>
#include <fstream>
#include <cstring>
#include <iomanip>

namespace lbm3d::tests {
// Exercise a multi-member inverse spanning owners. Rank 1 requests both
// scalar and vector packets, rank 2 needs a different mask for the same
// members, and any further ranks have no local stencil or consumer.
inline void CheckResponseExchange() {
  namespace mpi = amrex::ParallelDescriptor;
  using Cell = case_io::CellIndex;
  using Point = case_io::Point3;
  int const ranks = mpi::NProcs(), rank = mpi::MyProc();
  amrex::BoxArray boxes(amrex::Box(amrex::IntVect(0), amrex::IntVect(1, 0, 0)));
  boxes.maxSize(1);
  amrex::Vector<int> owners(2);
  for (int i = 0; i < 2; ++i)
    owners[i] = boxes[i].smallEnd(0) % ranks;
  amrex::DistributionMapping mapping(owners);
  auto facet = [](int member) { return Cell{member, 0, 0}; };
  auto projection = [](int member, int q) {
    return Point{(q + 1) / 16., -(member + 2) / 8., (q - 3) / 32.};
  };
  auto inverse = [](int i, int j) {
    return (i == j ? 1. : 0.) + ((i + 3 * j) % 7 - 3) / 64.;
  };
  std::vector<case_io::EbBlock> blocks;
  std::vector<std::pair<Cell, int>> columns;
  if (rank < 3) {
    auto& block = blocks.emplace_back();
    block.wall_sampling = true;
    block.wall_groups.push_back({facet(1), facet(0)});
    for (int i : {1, 0})
      if (i % ranks == rank)
        block.stencils.emplace_back().facet = facet(i);
    if (!rank) {
      auto& group = block.responses.emplace_back();
      for (int i : {0, 1}) {
        auto& member = group.members.emplace_back();
        member.facet = facet(i);
        for (int q = 1; q <= 5; ++q)
          member.columns.push_back({q, projection(i, q)});
      }
      for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j)
          group.inverse.push_back(inverse(i, j));
    }
    for (int q : {5, 2, 4, 1, 3}) {
      if (q <= (rank == 2 ? 1 : 3))
        columns.emplace_back(facet(0), q);
      if (q != 2 || rank != 1)
        columns.emplace_back(facet(1), q);
    }
  }
  ibm::WallResponsePlan plan(blocks, 1, boxes, mapping, columns);
  std::size_t const expected = rank == 0   ? (ranks > 1 ? 3 : 0)
                               : rank == 1 ? 6
                               : rank == 2 ? 4
                                           : 0;
  AMREX_ALWAYS_ASSERT(plan.RemoteScalars() == expected);
  for (double scale : {1., 0., -0.25}) {
    // Dyadic inputs make the CPU reference exact in FP64.
    double rhs[6], solution[6]{};
    for (int j = 0; j < 6; ++j)
      rhs[j] = scale * (j * j - 5);
    for (int i = 0; i < 6; ++i)
      for (int j = 0; j < 6; ++j)
        solution[i] += inverse(i, j) * rhs[j];
    std::vector<double> local, result(columns.size());
    for (int i : {1, 0})
      if (i % ranks == rank)
        local.insert(local.end(), rhs + 3 * i, rhs + 3 * i + 3);
    amrex::Gpu::DeviceVector<double> device(local.size());
    if (!local.empty())
      amrex::Gpu::copy(amrex::Gpu::hostToDevice, local.begin(), local.end(),
                       device.begin());
    auto const& values = plan.Apply(device);
    AMREX_ALWAYS_ASSERT(values.size() == result.size());
    if (!result.empty())
      amrex::Gpu::copy(amrex::Gpu::deviceToHost, values.begin(), values.end(),
                       result.begin());
    for (std::size_t i = 0; i < columns.size(); ++i) {
      auto const& [cell, q] = columns[i];
      auto const vector = projection(cell[0], q);
      double value = 0.;
      for (int j = 0; j < 3; ++j)
        value += vector[j] * solution[3 * cell[0] + j];
      AMREX_ALWAYS_ASSERT(result[i] == value);
    }
  }
  amrex::Print() << "response_exchange ranks=" << ranks << " passed\n";
}

// A transient, test-only reference stream. Every rank requests its own
// compact columns and receiver records. No AA field is collected.
inline void CheckUniformResponse(ibm::WallSpinGuard& guard,
                                 std::vector<case_io::EbBlock> const& blocks,
                                 int n, amrex::BoxArray const& boxes,
                                 amrex::DistributionMapping const& mapping) {
  ibm::WallResponsePlan plan(blocks, n, boxes, mapping, guard.Columns());
  std::uint64_t facets = 0;
  for (auto const& block : blocks)
    facets += block.stencils.size();
  namespace mpi = amrex::ParallelDescriptor;
  std::string const suffix = std::to_string(mpi::MyProc());
  AMREX_ALWAYS_ASSERT(guard.HasSignedTransfer());
  {
    std::ofstream keys("request." + suffix, std::ios::binary);
    auto write = [&](auto const& value) {
      keys.write(reinterpret_cast<char const*>(&value), sizeof(value));
    };
    write(std::uint64_t(guard.Columns().size()));
    write(std::uint64_t(guard.Receivers().size()));
    write(facets);
    for (auto const& block : blocks)
      for (auto const& row : block.stencils)
        write(row.facet);
    for (auto const& [facet, q] : guard.Columns()) {
      write(facet);
      write(q);
    }
    for (auto const& cell : guard.Receivers())
      write(cell);
    keys.close();
    AMREX_ALWAYS_ASSERT(keys.good());
  }
  std::ifstream in("reference." + suffix, std::ios::binary);
  auto read = [&](std::size_t size) {
    std::vector<double> values(size);
    if (size)
      in.read(reinterpret_cast<char*>(values.data()), size * sizeof(double));
    AMREX_ALWAYS_ASSERT(in.good());
    return values;
  };
  auto const post = read(19);
  auto const rhs = read(3 * facets);
  auto const columns = read(guard.Columns().size());
  auto const volume = read(guard.Receivers().size());
  auto const base = read(volume.size() * 19);
  auto const expected = read(base.size());
  std::vector<double> room;
  for (auto const& row : guard.Rows()) {
    int const q = row.second;
    room.push_back(
        AvailableMass(post[q], 1., d3q19::weight_numerators[q] / 36.));
  }
  auto upload = [](auto const& values) {
    amrex::Gpu::DeviceVector<double> device(values.size());
    if (!values.empty())
      amrex::Gpu::copy(amrex::Gpu::hostToDevice, values.begin(), values.end(),
                       device.begin());
    return device;
  };
  auto limits = upload(room), residual = upload(rhs), masses = upload(base);
  // A nonzero / zero / nonzero sequence detects stale remote slots.
  auto zero = upload(std::vector<double>(rhs.size(), 0.));
  plan.Apply(residual);
  auto const& blank = plan.Apply(zero);
  std::vector<double> trial(columns.size());
  if (!trial.empty())
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, blank.begin(), blank.end(),
                     trial.begin());
  for (auto value : trial)
    AMREX_ALWAYS_ASSERT(value == 0.);
  auto const& changes = plan.Apply(residual);
  if (!trial.empty())
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, changes.begin(), changes.end(),
                     trial.begin());
  double projection_error = 0.;
  for (std::size_t i = 0; i < trial.size(); ++i) {
    AMREX_ALWAYS_ASSERT(std::isfinite(trial[i]));
    projection_error =
        std::max(projection_error, std::abs(trial[i] - columns[i]));
  }
  mpi::ReduceRealMax(projection_error);
  AMREX_ALWAYS_ASSERT(projection_error < 1.e-12);
  amrex::Long peak = plan.DeviceBytes(), total = peak,
              remote = plan.RemoteScalars();
  mpi::ReduceLongMax(peak);
  mpi::ReduceLongSum(total);
  mpi::ReduceLongSum(remote);
  for (int i = 0; i < 10; ++i)
    plan.Apply(residual);
  amrex::Gpu::streamSynchronize();
  mpi::Barrier();
  double const start = amrex::second();
  for (int i = 0; i < 50; ++i)
    plan.Apply(residual);
  amrex::Gpu::streamSynchronize();
  double us = (amrex::second() - start) * 1.e6 / 50.;
  mpi::ReduceRealMax(us);
  amrex::Print() << std::setprecision(17)
                 << "wall_operator error=" << projection_error
                 << " max_bytes=" << peak << " total_bytes=" << total
                 << " remote=" << remote << " us=" << us << "\n";
  auto const& corrected = guard.Correct(limits, changes, masses);
  std::vector<double> host(corrected.size());
  if (!host.empty())
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, corrected.begin(),
                     corrected.end(), host.begin());
  double error = 0., minimum = 1.;
  std::uint64_t digest = 0;
  for (std::size_t i = 0; i < volume.size(); ++i) {
    std::uint64_t hash = 14695981039346656037ULL;
    for (int coord : guard.Receivers()[i])
      hash = (hash ^ static_cast<unsigned>(coord)) * 1099511628211ULL;
    for (int q = 0; q < 19; ++q) {
      auto const idx = 19 * i + q;
      double const weight = d3q19::weight_numerators[q] / 36.;
      double const value = host[idx] / volume[i];
      double const decoded =
          DecodePopulation(EncodePopulation(value, weight), weight);
      AMREX_ALWAYS_ASSERT(decoded > 0 && std::isfinite(decoded) &&
                          std::isfinite(expected[idx]));
      error = std::max(error, std::abs(value - expected[idx] / volume[i]));
      minimum = std::min(minimum, decoded);
      std::uint64_t bits;
      std::memcpy(&bits, &host[idx], sizeof(bits));
      hash = (hash ^ bits) * 1099511628211ULL;
    }
    digest += hash;
  }
  mpi::ReduceRealMax(error);
  mpi::ReduceRealMin(minimum);
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, &digest, 1, MPI_UINT64_T, MPI_SUM,
                               mpi::Communicator()));
  AMREX_ALWAYS_ASSERT(error < 1.e-12);
  amrex::Print() << std::setprecision(17) << "wall_uniform error=" << error
                 << " min=" << minimum << " digest=" << digest << "\n";
}
} // namespace lbm3d::tests
#endif
