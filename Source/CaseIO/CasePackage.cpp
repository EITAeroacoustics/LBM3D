#include "CasePackage.H"

#include <InitialStateWriter.H>

#include <AMReX_Arena.H>
#include <AMReX_GpuDevice.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <AMReX_VisMF.H>

#include <mpi.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <vector>

using namespace amrex;

namespace lbm3d {

namespace {

constexpr char const* package_version = "LBM3D_CASE_V1";
constexpr int signature_bytes = 256;

std::string RankSignature() {
  char host[MPI_MAX_PROCESSOR_NAME];
  int length = 0;
  MPI_Get_processor_name(host, &length);
  std::ostringstream text;
  text << std::string(host, length) << '|' << Gpu::Device::deviceName() << '|'
       << Gpu::Device::devicePropMajor() << '.'
       << Gpu::Device::devicePropMinor() << '|'
       << Gpu::Device::totalGlobalMem();
  return text.str();
}

void WriteInputs(std::string const& directory, Geometry const& geom, Real nu,
                 IntVect const& blocking_factor, IntVect const& max_grid_size) {
  std::ofstream output(directory + "/inputs");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(output.good(),
                                   "Could not write case package inputs.");
  output << std::setprecision(17);
  output << "# LBM3D case package; set max_step for the production run.\n";
  output << "max_step = 1\n";
  output << "physics.nu = " << nu << '\n';
  output << "amr.max_level = 0\n";
  for (int d = 0; d < 3; ++d) {
    char const axis = "xyz"[d];
    output << "amr.blocking_factor_" << axis << " = " << blocking_factor[d]
           << '\n';
    output << "amr.max_grid_size_" << axis << " = " << max_grid_size[d] << '\n';
  }
  output << "amr.n_cell =";
  for (int d = 0; d < 3; ++d) {
    output << ' ' << geom.Domain().length(d);
  }
  output << "\ngeometry.prob_lo =";
  for (int d = 0; d < 3; ++d) {
    output << ' ' << geom.ProbLo(d);
  }
  output << "\ngeometry.prob_hi =";
  for (int d = 0; d < 3; ++d) {
    output << ' ' << geom.ProbHi(d);
  }
  output << "\ngeometry.is_periodic =";
  for (int d = 0; d < 3; ++d) {
    output << ' ' << geom.isPeriodic(d);
  }
  output << '\n';
  output.close();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      output.good(), "Could not finish writing case package inputs.");
}

} // namespace

void WriteCasePackage(std::string const& directory, Geometry const& geom,
                      MultiFab const& macro_field,
                      CaseDefinition const& case_definition, Real nu,
                      IntVect const& blocking_factor,
                      IntVect const& max_grid_size, bool save_mapping) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      macro_field.nComp() == 4 && macro_field.nGrow() == 0,
      "Case package requires four valid-only macro fields.");
  int const ranks = ParallelDescriptor::NProcs();
  std::vector<char> local_signature(signature_bytes, '\0');
  std::vector<char> signatures;
  if (save_mapping) {
    std::string const signature = RankSignature();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        signature.size() < signature_bytes,
        "Rank hardware signature exceeds package field size.");
    std::copy(signature.begin(), signature.end(), local_signature.begin());
    if (ParallelDescriptor::IOProcessor()) {
      signatures.resize(ranks * signature_bytes);
    }
    ParallelDescriptor::Gather(local_signature.data(), signature_bytes,
                               signatures.data(), signature_bytes,
                               ParallelDescriptor::IOProcessorNumber());
  }

  if (ParallelDescriptor::IOProcessor()) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::filesystem::create_directories(directory),
        "Case package output directory must not already exist.");
  }
  ParallelDescriptor::Barrier();
  VisMF::Write(macro_field, directory + "/InitialMacros");

  if (ParallelDescriptor::IOProcessor()) {
    std::ofstream header(directory + "/Header");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(header.good(),
                                     "Could not write case package Header.");
    header << std::setprecision(17) << package_version << '\n' << nu << '\n';
    for (int d = 0; d < 3; ++d) {
      header << static_cast<int>(case_definition.boundary.lo[d]) << ' '
             << static_cast<int>(case_definition.boundary.hi[d]) << ' ';
    }
    header << '\n'
           << case_definition.uniform_body_force.x << ' '
           << case_definition.uniform_body_force.y << ' '
           << case_definition.uniform_body_force.z << '\n';
    for (int d = 0; d < 3; ++d) {
      header << geom.ProbLo(d) << ' ' << geom.ProbHi(d) << ' ';
    }
    header << '\n';
    macro_field.boxArray().writeOn(header);
    header << '\n' << (save_mapping ? ranks : 0) << '\n';
    if (save_mapping) {
      for (int owner : macro_field.DistributionMap().ProcessorMap()) {
        header << owner << ' ';
      }
      header << '\n';
      for (int r = 0; r < ranks; ++r) {
        header << std::quoted(
                      std::string(signatures.data() + r * signature_bytes))
               << '\n';
      }
    }
    header.close();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        header.good(), "Could not finish writing case package Header.");
    WriteInputs(directory, geom, nu, blocking_factor, max_grid_size);
  }
  ParallelDescriptor::Barrier();
}

LoadedCasePackage ReadCasePackage(std::string const& directory) {
  Vector<char> buffer;
  ParallelDescriptor::ReadAndBcastFile(directory + "/Header", buffer);
  std::istringstream input(std::string(buffer.data()));
  std::string version;
  input >> version;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(version == package_version,
                                   "Unsupported LBM3D case package version.");
  LoadedCasePackage package;
  input >> package.nu;
  for (int d = 0; d < 3; ++d) {
    int lo = 0;
    int hi = 0;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        static_cast<bool>(input >> lo >> hi),
        "Case package Header is missing boundary conditions.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        (lo == 0 || lo == 1) && (hi == 0 || hi == 1),
        "Case package has an unsupported boundary type.");
    package.definition.boundary.lo[d] = static_cast<BoundaryCondition>(lo);
    package.definition.boundary.hi[d] = static_cast<BoundaryCondition>(hi);
  }
  input >> package.definition.uniform_body_force.x >>
      package.definition.uniform_body_force.y >>
      package.definition.uniform_body_force.z;
  std::array<Real, 3> prob_lo{};
  std::array<Real, 3> prob_hi{};
  for (int d = 0; d < 3; ++d) {
    input >> prob_lo[d] >> prob_hi[d];
  }
  BoxArray boxes;
  boxes.readFrom(input);
  int saved_ranks = 0;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      static_cast<bool>(input >> saved_ranks) && saved_ranks >= 0,
      "Case package Header has an invalid saved rank count.");
  Vector<int> saved_map;
  Vector<std::string> saved_signatures;
  if (saved_ranks > 0) {
    saved_map.resize(boxes.size());
    for (int& owner : saved_map) {
      input >> owner;
    }
    saved_signatures.resize(saved_ranks);
    for (auto& signature : saved_signatures) {
      input >> std::quoted(signature);
    }
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!input.fail(),
                                   "Case package Header is incomplete.");
  for (int owner : saved_map) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        owner >= 0 && owner < saved_ranks,
        "Case package mapping contains an invalid rank.");
  }

  bool use_mapping = saved_ranks == ParallelDescriptor::NProcs();
  if (use_mapping) {
    int const rank = ParallelDescriptor::MyProc();
    use_mapping = saved_signatures[rank] == RankSignature();
    ParallelDescriptor::ReduceBoolAnd(use_mapping);
  }
  DistributionMapping mapping =
      use_mapping ? DistributionMapping(saved_map) : DistributionMapping(boxes);
  package.layout = GridLayout{boxes, std::move(mapping), prob_lo, prob_hi};
  package.definition.initial_condition =
      [directory](InitialStateWriter& writer) {
        MultiFab macro_field(writer.GridBoxes(), writer.GridMapping(), 4, 0,
                             MFInfo().SetArena(The_Cpu_Arena()));
        VisMF::Read(macro_field, directory + "/InitialMacros");
        writer.FillFromMacroField(macro_field);
      };
  Print() << "CASE PACKAGE mapping="
          << (use_mapping ? "recommended" : "remapped") << '\n';
  return package;
}

} // namespace lbm3d
