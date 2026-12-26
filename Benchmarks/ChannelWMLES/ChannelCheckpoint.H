#ifndef LBM3D_CHANNEL_CHECKPOINT_H_
#define LBM3D_CHANNEL_CHECKPOINT_H_

#include <ArchiveDriver.H>
#include <BlockArchive.H>
#include <InitialStateWriter.H>
#include <LBM3D.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace channel {
namespace io = lbm3d::case_io;
namespace mpi = amrex::ParallelDescriptor;
using lbm3d::DistributionFab;
using lbm3d::Population;
constexpr auto storage = sizeof(Population) == 4 ? io::StateStorage::Hdf5Float
                                                 : io::StateStorage::Hdf5Double;

inline std::string Identity(int half, int layer, bool wide, bool box_mode,
                            bool asymmetric, int interval, bool stresses,
                            amrex::Real nu, amrex::Real drive,
                            lbm3d::PhysicsParameters const& physics) {
  std::ostringstream config;
  auto const& law = physics.planar_wall->law;
  config << std::setprecision(17) << "CHANNEL_AA1 " << half << ' ' << layer
         << ' ' << wide << ' ' << box_mode << ' ' << asymmetric << ' '
         << interval << ' ' << stresses << ' ' << nu << ' ' << drive << ' '
         << physics.relaxation.cs << ' '
         << physics.relaxation.filter_width_ratio << ' ' << law.kappa << ' '
         << law.intercept << ' ' << lbm3d::population_representation;
  return config.str();
}

// Only at an even, completed statistics boundary: all physical directions
// are in valid cells, and the integral for [begin,end) has been printed.
// The log prefix is checked by the offline reducer, never replicated by MPI.
inline io::BlockBytes Sizes(DistributionFab const& field) {
  return [&field](int id) {
    return field.boxArray()[id].numPts() * lbm3d::d3q19::ndir *
           sizeof(Population);
  };
}

inline void Save(lbm3d::LBM3D const& solver, std::string const& path,
                 std::string const& config) {
  auto const& field = solver.DistributionState();
  auto const step = solver.Step();
  AMREX_ALWAYS_ASSERT(step > 0 && step % 2 == 0);
  auto const driver = io::OutputDriver();
  io::ValidateDriver(driver);
  auto const id = io::WriteStateArchive(
      storage, path, field, Sizes(field),
      [&](int block) {
        auto const box = field.boxArray()[block];
        auto const count = box.numPts() * lbm3d::d3q19::ndir;
        amrex::Gpu::DeviceVector<Population> packed(count);
        field[block].copyToMem<amrex::RunOn::Device>(box, 0, lbm3d::d3q19::ndir,
                                                     packed.data());
        amrex::Gpu::streamSynchronize();
        std::string bytes(count * sizeof(Population), '\0');
        amrex::Gpu::dtoh_memcpy(bytes.data(), packed.data(), bytes.size());
        return bytes;
      },
      driver);
  std::ostringstream header;
  bool const subfiling = driver == io::Driver::Subfiling;
  header << step << ' ' << id << ' ' << (subfiling ? "1" : "mpio_v1") << ' '
         << config;
  auto const text = header.str();
  auto const key = io::Digest(text.data(), text.size());
  int failed = 0;
  if (mpi::IOProcessor()) {
    std::ofstream output(path + "/Complete.tmp");
    output << key << '\n' << text << '\n';
    output.close();
    std::error_code error;
    if (output)
      std::filesystem::rename(path + "/Complete.tmp", path + "/Complete",
                              error);
    failed = !output || bool(error);
  }
  mpi::ReduceIntMax(failed);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!failed,
                                   "Cannot publish channel checkpoint");
  amrex::Print() << "CHANNEL_SAVE step=" << step << " key=" << key
                 << " state=" << id << " subfiling=" << int(subfiling) << "\n";
}

inline void Resume(lbm3d::CaseDefinition& problem, std::string const& path,
                   std::string const& config, int interval, int end) {
  amrex::Vector<char> bytes;
  mpi::ReadAndBcastFile(path + "/Complete", bytes);
  std::istringstream input(std::string(bytes.data(), bytes.size() - 1));
  std::uint64_t key = 0, id = 0;
  int step = 0;
  std::string token;
  std::string header, actual;
  input >> key;
  input.ignore(1, '\n');
  std::getline(input, header);
  std::istringstream fields(header);
  fields >> step >> id >> token;
  fields.ignore(1, ' ');
  std::getline(fields, actual);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      input && input.peek() == std::char_traits<char>::eof() && fields &&
          actual == config && io::Digest(header.data(), header.size()) == key &&
          step > 0 && step < end && step % 2 == 0 && step % interval == 0,
      "Invalid channel checkpoint identity, statistics interval or final step");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(token == "1" || token == "mpio_v1",
                                   "Unknown channel checkpoint driver");
  auto const driver = token == "1" ? io::Driver::Subfiling : io::Driver::Mpio;
  io::ValidateDriver(driver);
  problem.initial_condition = [=](lbm3d::InitialStateWriter& writer) {
    writer.RestoreRaw(step, [&](DistributionFab& field) {
      io::ReadStateArchive(
          storage, id, path, field, Sizes(field),
          [&](int block, std::string const& payload) {
            auto const box = field.boxArray()[block];
            auto const count = box.numPts() * lbm3d::d3q19::ndir;
            AMREX_ALWAYS_ASSERT(payload.size() == count * sizeof(Population));
            amrex::Gpu::DeviceVector<Population> packed(count);
            amrex::Gpu::htod_memcpy(packed.data(), payload.data(),
                                    payload.size());
            field[block].copyFromMem<amrex::RunOn::Device>(
                box, 0, lbm3d::d3q19::ndir, packed.data());
            amrex::Gpu::streamSynchronize();
          },
          driver);
      return std::function<void()>{};
    });
    amrex::Print() << "CHANNEL_RESUME step=" << step << " key=" << key
                   << " state=" << id << "\n";
  };
}
} // namespace channel
#endif
