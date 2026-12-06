#include <CasePackage.H>

#include <AMReX.H>
#include <AMReX_ParmParse.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <mpi.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <string>

namespace {

void Mix(std::uint64_t& hash, std::uint64_t value) {
  hash ^= value;
  hash *= 1099511628211ULL;
}

void Mix(std::uint64_t& hash, double value) {
  std::uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  Mix(hash, bits);
}

template <typename Value>
void MixCell(std::uint64_t& hash, std::array<Value, 3> const& values) {
  for (Value const value : values) {
    Mix(hash, static_cast<std::uint64_t>(value));
  }
}

void MixPoint(std::uint64_t& hash, std::array<double, 3> const& values) {
  for (double const value : values) {
    Mix(hash, value);
  }
}

std::uint64_t Digest(lbm3d::case_io::ReflectedTransportBoxData const& box) {
  std::uint64_t hash = 14695981039346656037ULL;
  Mix(hash, static_cast<std::uint64_t>(box.level));
  Mix(hash, static_cast<std::uint64_t>(box.box_id));
  MixCell(hash, box.box_lower);
  MixCell(hash, box.box_upper);
  MixPoint(hash, box.cell_size);
  for (auto const& source : box.sources) {
    MixCell(hash, source.source_cell);
    Mix(hash, static_cast<std::uint64_t>(source.incoming_direction));
    Mix(hash, source.fluid.volume);
    MixPoint(hash, source.fluid.first_moment);
    Mix(hash, source.hit.volume);
    MixPoint(hash, source.hit.first_moment);
    for (double const moment : source.hit_second_moment) {
      Mix(hash, moment);
    }
    for (auto const& target : source.targets) {
      MixCell(hash, target.target_cell);
      Mix(hash, static_cast<std::uint64_t>(target.outgoing_direction));
      Mix(hash, target.moment.volume);
      MixPoint(hash, target.moment.first_moment);
    }
  }
  for (auto const& gradient : box.gradients) {
    MixCell(hash, gradient.source_cell);
    MixPoint(hash, gradient.source_coefficient);
    for (auto const& neighbor : gradient.neighbors) {
      MixCell(hash, neighbor.cell);
      MixPoint(hash, neighbor.coefficient);
    }
  }
  return hash;
}

struct Summary {
  std::array<long long, 4> counts{};
  std::uint64_t hash = 0;

  bool operator==(Summary const& other) const {
    return counts == other.counts && hash == other.hash;
  }
};

Summary Inspect(std::string const& directory,
                lbm3d::LoadedCasePackage const& package,
                amrex::DistributionMapping const& mapping) {
  auto const boxes =
      lbm3d::ReadRefinedTransportBoxes(directory, package, mapping);
  Summary local;
  for (auto const& box : boxes) {
    ++local.counts[0];
    local.counts[1] += box.sources.size();
    local.counts[3] += box.gradients.size();
    for (auto const& source : box.sources) {
      local.counts[2] += source.targets.size();
    }
    local.hash ^= Digest(box);
  }
  Summary global;
  MPI_Comm const comm = amrex::ParallelDescriptor::Communicator();
  BL_MPI_REQUIRE(MPI_Allreduce(local.counts.data(), global.counts.data(),
                               local.counts.size(), MPI_LONG_LONG, MPI_SUM,
                               comm));
  BL_MPI_REQUIRE(MPI_Allreduce(&local.hash, &global.hash, 1, MPI_UINT64_T,
                               MPI_BXOR, comm));
  return global;
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    std::string directory;
    amrex::ParmParse("package").get("path", directory);
    auto const package = lbm3d::ReadCasePackage(directory);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        (package.version == "LBM3D_CASE_V13" ||
         package.version == "LBM3D_CASE_V14") &&
            package.has_reflected_transport,
        "Reflected transport contract needs a complete reflected package.");
    int const level = lbm3d::LevelCount(package) - 1;
    auto const& boxes = lbm3d::LevelBoxes(package, level);
    auto const first =
        Inspect(directory, package, lbm3d::SelectLevelMapping(package, level));
    amrex::Vector<int> shifted(boxes.size());
    int const ranks = amrex::ParallelDescriptor::NProcs();
    for (int box_id = 0; box_id < boxes.size(); ++box_id) {
      shifted[box_id] = (box_id + 1) % ranks;
    }
    auto const second =
        Inspect(directory, package, amrex::DistributionMapping(shifted));
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        first == second && first.counts[0] == boxes.size() &&
            first.counts[1] > 0 && first.counts[2] > 0,
        "V13 transport changes when MPI box ownership changes.");
    amrex::Print() << "V13_TRANSPORT_CONTRACT boxes=" << first.counts[0]
                   << " sources=" << first.counts[1]
                   << " targets=" << first.counts[2]
                   << " gradients=" << first.counts[3] << " hash=" << std::hex
                   << first.hash << std::dec << '\n';
  }
  amrex::Finalize();
  return 0;
}
