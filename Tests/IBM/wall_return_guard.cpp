#include "WallSpinGuard.H"
#include "WallGroupExchangeAudit.H"
#if LBM_ENABLE_TEST_HOOKS
#include "WallResponseAudit.H"
#endif
#include <EbPackage.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <cstring>
#include <iomanip>
namespace {
using namespace lbm3d;
using Cell = case_io::CellIndex;
int Seed(Cell const& cell, int q) {
  return (cell[0] % 31) * 83 + (cell[1] % 37) * 43 + (cell[2] % 41) * 13 + q;
}
void Run() {
  namespace mpi = amrex::ParallelDescriptor;
  bool group_exchange = false;
  amrex::ParmParse("test").query("group_exchange", group_exchange);
  if (group_exchange) {
    tests::CheckGroupExchange();
#if LBM_ENABLE_TEST_HOOKS
    tests::CheckResponseExchange();
#endif
    return;
  }
  std::string path;
  amrex::ParmParse("package").get("path", path);
  auto const package = ReadCasePackage(path);
  auto const& boxes = LevelBoxes(package, package.surfel_level);
  amrex::DistributionMapping const mapping(boxes);
  auto const blocks = ReadEbBlocks(path, package, mapping);
  int const n = package.eb_subdivisions;
  ibm::WallSpinGuard guard(blocks, n, boxes, mapping);
#if LBM_ENABLE_TEST_HOOKS
  bool uniform = false;
  amrex::ParmParse("test").query("wall_uniform", uniform);
  if (uniform)
    tests::CheckUniformResponse(guard, blocks, n, boxes, mapping);
#endif
  std::map<Cell, int> index;
  for (auto const& root : guard.Groups())
    index.emplace(root, int(index.size()));
  std::vector<double> limits, changes;
  auto limit = [](Cell const& source, int q) {
    return (20 + Seed(source, q) % 19) / 1024.;
  };
  for (auto const& [cell, q] : guard.Rows())
    limits.push_back(limit(cell, q));
  amrex::Gpu::DeviceVector<double> device_limits(limits.size()),
      device_changes(guard.Columns().size());
  amrex::Gpu::copy(amrex::Gpu::hostToDevice, limits.begin(), limits.end(),
                   device_limits.begin());
  double const dx = LevelGeometry(package, package.surfel_level).CellSize(0);
  double strength = 1.;
  auto mass = [&](int q) {
    return dx * dx * dx * strength * d3q19::weight_numerators[q] / 36.;
  };
  std::vector<double> base(guard.Receivers().size() * 19);

  amrex::Gpu::DeviceVector<double> device_mass(base.size());
  amrex::Long peak = guard.DeviceBytes(), total = peak;
  mpi::ReduceLongMax(peak);
  mpi::ReduceLongSum(total);
  amrex::Print() << "guard_memory max_bytes=" << peak
                 << " total_bytes=" << total << "\n";
  for (int trial : {0, 1, 2, 0}) {
    strength = trial == 2 ? 1.e-3 : 1.;
    for (std::size_t i = 0; i < base.size(); ++i)
      base[i] = mass(i % 19);
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, base.begin(), base.end(),
                     device_mass.begin());
    auto change = [&](Cell const& key, int q) {
      return trial == 0 ? 0. : ((Seed(key, q) * trial) % 101 - 63) / 1024.;
    };
    changes.clear();
    for (auto const& [key, q] : guard.Columns())
      changes.push_back(change(key, q));
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, changes.begin(), changes.end(),
                     device_changes.begin());
    auto const& factors = guard.Evaluate(device_limits, device_changes);
    std::vector<double> result(factors.size()), reference(factors.size(), 1.);
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, factors.begin(), factors.end(),
                     result.begin());
    // Re-evaluate the original packed sequences, not the device indices.
    std::uint64_t digest = 0;
    amrex::Long limited = 0, checked = 0;
    for (auto const& block : blocks) {
      std::map<Cell, Cell> labels;
      for (auto const& member : block.wall_groups)
        labels.emplace(member.facet, member.root);
      for (auto const& source : block.sources)
        for (auto const& row : source.guards) {
          double prefix = 0, magnitude = 0;
          int q = row.q;
          std::uint64_t hash = Seed(source.source, row.q) + 1;
          for (int record : row.contacts) {
            double delta = 0, absolute = 0;
            int count = 0;
            constexpr int radix = case_io::EbWallGuard::radix;
            for (int code :
                 {std::abs(record) % radix, std::abs(record) / radix}) {
              if (!code)
                continue;
              auto const key = case_io::WallFacetCell(source.source, n, code);
              auto const label = labels.find(key);
              int const id =
                  index.at(label == labels.end() ? key : label->second);
              double const alpha = result.at(id);
              double const value = change(key, q);
              double const cost = std::ldexp(magnitude + std::abs(value), -42) -
                                  (prefix + value);
              double const room = limit(source.source, row.q);
              if (cost > 0)
                reference[id] = std::min(reference[id], room / cost);
              AMREX_ALWAYS_ASSERT(alpha > 0 && alpha <= 1 &&
                                  room + alpha * (prefix + value) > 0);
              if (alpha < 1)
                ++limited;
              ++checked;
              std::uint64_t bits;
              std::memcpy(&bits, &alpha, sizeof(bits));
              hash = (hash ^ bits) * 1099511628211ULL;
              delta += value;
              absolute += std::abs(value);
              ++count;
            }
            prefix += delta / count;
            magnitude += absolute / count;
            q = d3q19::opposite[q];
            if (record < 0) {
              prefix = magnitude = 0;
              q = row.q;
            }
          }
          digest += hash;
        }
    }
    if (mpi::NProcs() == 1)
      AMREX_ALWAYS_ASSERT(result == reference);
    auto const& safe = guard.Limit(device_limits, device_changes, device_mass);
    std::vector<double> final(safe.size());
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, safe.begin(), safe.end(),
                     final.begin());
    amrex::Long tightened = 0;
    std::uint64_t digest_spin = 0;
    std::map<Cell, Cell> roots;
    for (auto const& block : blocks)
      for (auto const& label : block.wall_groups)
        roots.emplace(label.facet, label.root);
    auto group_id = [&](Cell key) {
      return index.at(roots.count(key) ? roots.at(key) : key);
    };
    for (auto const& block : blocks)
      for (auto const& source : block.sources)
        for (auto const& row : source.guards) {
          std::uint64_t hash = Seed(source.source, row.q) + 1;
          for (int record : row.contacts) {
            constexpr int radix = case_io::EbWallGuard::radix;
            for (int code :
                 {std::abs(record) % radix, std::abs(record) / radix}) {
              if (!code)
                continue;
              int const id =
                  group_id(case_io::WallFacetCell(source.source, n, code));
              double const factor = final[id];
              AMREX_ALWAYS_ASSERT(factor > 0 && factor <= result[id]);
              if (factor < result[id])
                ++tightened;
              std::uint64_t bits;
              std::memcpy(&bits, &factor, sizeof(bits));
              hash = (hash ^ bits) * 1099511628211ULL;
            }
          }
          digest_spin += hash;
        }
    if (mpi::NProcs() == 1) {
      // Scatter by center on the CPU, independently of the GPU's receiver CSR.
      struct Slot {
        std::array<double, 19> loss{};
        double impulse = 0, volume = 0, cap = 1;
      };
      std::map<Cell, Slot> slots;
      std::vector<double> expected = result;
      auto facet = [&](Cell center, int code) {
        return case_io::WallFacetCell(center, n, std::abs(code));
      };
      for (auto const& block : blocks)
        for (auto const& row : block.spin) {
          double norm = 0.;
          for (auto const& item : row.deposits) {
            auto const key = facet(row.center, item.code);
            double const value =
                change(key, item.code < 0 ? d3q19::opposite[item.q] : item.q) *
                result[group_id(key)];
            slots[row.center].loss[d3q19::opposite[item.q]] +=
                std::max(0., -value * item.volume);
            norm += std::abs(value) * item.angular_norm;
          }
          for (auto const& link : row.links) {
            slots[link.receiver].impulse += norm * link.norm;
            slots[link.receiver].volume = link.volume;
          }
        }
      for (auto& [cell, slot] : slots)
        for (int q = 1; q < 19; ++q) {
          double const weight = d3q19::weight_numerators[q] / 36.;
          double const cost =
              slot.loss[q] +
              3 * weight *
                  std::sqrt(double(d3q19::cx[q] * d3q19::cx[q] +
                                   d3q19::cy[q] * d3q19::cy[q] +
                                   d3q19::cz[q] * d3q19::cz[q])) *
                  slot.impulse;
          if (cost > 0)
            slot.cap = std::min(
                slot.cap, AvailableMass(mass(q), slot.volume, weight) / cost);
        }
      for (auto const& block : blocks)
        for (auto const& row : block.spin) {
          double cap = 1;
          for (auto const& link : row.links)
            cap = std::min(cap, slots.at(link.receiver).cap);
          for (auto const& item : row.deposits) {
            int const id = group_id(facet(row.center, item.code));
            expected[id] = std::min(expected[id], result[id] * cap);
          }
        }
      for (std::size_t j = 0; j < expected.size(); ++j)
        AMREX_ALWAYS_ASSERT(std::abs(final[j] - expected[j]) < 1.e-12);
    }
    std::uint64_t corrected_digest = 0;
    if (guard.HasSignedTransfer()) {
      auto const& corrected =
          guard.Correct(device_limits, device_changes, device_mass);
      std::vector<double> actual(corrected.size());
      amrex::Gpu::copy(amrex::Gpu::deviceToHost, corrected.begin(),
                       corrected.end(), actual.begin());
      // Independently scatter signed increments and torque corrections in
      // source order on one rank. Multi-rank tests compare receiver digests.
      using Point = case_io::Point3;
      std::map<Cell, std::array<double, 19>> additions;
      std::map<Cell, Point> impulses;
      std::map<Cell, double> volumes;
      if (mpi::NProcs() == 1) {
        for (auto const& block : blocks)
          for (auto const& row : block.spin) {
            Point torque{};
            for (auto const& d : row.deposits) {
              auto key =
                  case_io::WallFacetCell(row.center, n, std::abs(d.code));
              int const q = d3q19::opposite[d.q];
              double const value =
                  change(key, d.code < 0 ? q : d.q) * final[group_id(key)];
              additions[row.center][q] += value * d.volume;
              double const c[] = {double(d3q19::cx[q]), double(d3q19::cy[q]),
                                  double(d3q19::cz[q])};
              for (int axis = 0; axis < 3; ++axis) {
                int j = (axis + 1) % 3, k = (axis + 2) % 3;
                torque[axis] +=
                    value * (d.offset[j] * c[k] - d.offset[k] * c[j]);
              }
            }
            for (auto const& link : row.links) {
              volumes[link.receiver] = link.volume;
              for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b)
                  impulses[link.receiver][b] += link.transfer[a][b] * torque[a];
            }
          }
      }
      for (std::size_t i = 0; i < guard.Receivers().size(); ++i) {
        auto const cell = guard.Receivers()[i];
        std::uint64_t hash = 14695981039346656037ULL;
        for (int coord : cell)
          hash = (hash ^ static_cast<unsigned>(coord)) * 1099511628211ULL;
        for (int q = 0; q < 19; ++q) {
          double const value = actual[19 * i + q];
          AMREX_ALWAYS_ASSERT(std::isfinite(value) && value > 0);
          if (mpi::NProcs() == 1) {
            auto const& u = impulses.at(cell);
            double const weight = d3q19::weight_numerators[q] / 36.;
            double const expected =
                mass(q) + additions[cell][q] +
                3 * weight *
                    (d3q19::cx[q] * u[0] + d3q19::cy[q] * u[1] +
                     d3q19::cz[q] * u[2]);
            AMREX_ALWAYS_ASSERT(std::abs(expected - value) < 1.e-11 * mass(q));
            double const readback = DecodePopulation(
                EncodePopulation(value / volumes.at(cell), weight), weight);
            AMREX_ALWAYS_ASSERT(std::isfinite(readback) && readback > 0);
          }
          std::uint64_t bits;
          std::memcpy(&bits, &value, sizeof(bits));
          hash = (hash ^ bits) * 1099511628211ULL;
        }
        corrected_digest += hash;
      }
      BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, &corrected_digest, 1,
                                   MPI_UINT64_T, MPI_SUM, mpi::Communicator()));
    }
    mpi::ReduceLongSum(tightened);
    BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, &digest_spin, 1, MPI_UINT64_T,
                                 MPI_SUM, mpi::Communicator()));
    AMREX_ALWAYS_ASSERT((trial != 2 || tightened > 0) &&
                        (trial != 0 || tightened == 0));
    if (trial == 1) {
      auto apply = [&]() {
        if (guard.HasSignedTransfer())
          guard.Correct(device_limits, device_changes, device_mass);
        else
          guard.Limit(device_limits, device_changes, device_mass);
      };
      for (int k = 0; k < 10; ++k)
        apply();
      amrex::Gpu::streamSynchronize();
      mpi::Barrier();
      double const start = amrex::second();
      for (int k = 0; k < 50; ++k)
        apply();
      amrex::Gpu::streamSynchronize();
      double us = (amrex::second() - start) * 1.e6 / 50.;
      mpi::ReduceRealMax(us);
      amrex::Print() << "guard_timing steps=50 us=" << us << "\n";
    }
    mpi::ReduceLongSum(checked);
    mpi::ReduceLongSum(limited);
    BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, &digest, 1, MPI_UINT64_T,
                                 MPI_SUM, mpi::Communicator()));
    AMREX_ALWAYS_ASSERT(checked > 0 && (trial > 0) == (limited > 0));
    amrex::Print() << "return_guard trial=" << trial << " checked=" << checked
                   << " corrected=" << corrected_digest
                   << " limited=" << limited << " tightened=" << tightened
                   << " spin=" << digest_spin << " digest=" << digest << "\n";
  }
  // Invalid base mass must propagate a rejection even with zero correction.
  // Isolate each case. A valid moving population must not hide a
  // missing rest population or vice versa.
  for (int invalid_q : {0, 1}) {
    for (std::size_t k = 0; k < base.size(); ++k)
      base[k] = int(k % 19) == invalid_q ? 0. : mass(k % 19);
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, base.begin(), base.end(),
                     device_mass.begin());
    auto const& rejected =
        guard.Limit(device_limits, device_changes, device_mass);
    std::vector<double> flags(rejected.size());
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, rejected.begin(), rejected.end(),
                     flags.begin());
    for (double flag : flags)
      AMREX_ALWAYS_ASSERT(flag == 0.);
  }
}
} // namespace
int main(int argc, char** argv) {
  amrex::Initialize(argc, argv);
  Run();
  amrex::Finalize();
}
