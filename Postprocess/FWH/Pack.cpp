#include <RepairImage.H>
#include "../../Source/Input/MpiRuntime.H"
#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <cstdio>
#include <string_view>

int main(int argc, char** argv) {
  if (!lbm3d::input::CheckMpiRuntime())
    return 1;
  if (argc != 4 || std::string_view(argv[3]) != "mpio-v2") {
    std::fprintf(
        stderr,
        "Expected INPUT OUTPUT mpio-v2. Use the matching ExaFlow tools.\n");
    return 2;
  }
  // Paths are positional, never ParmParse inputs. Repair uses a single
  // writer, so reject a multi-rank launch before touching either file.
  amrex::Init_minimal();
  bool ok = false;
  if (amrex::ParallelDescriptor::NProcs() != 1) {
    if (amrex::ParallelDescriptor::IOProcessor())
      std::fprintf(stderr, "exaflow_fwh_pack requires a single process\n");
  } else {
    ok = lbm3d::case_io::CopyRepairImage(argv[1], argv[2]);
  }
  amrex::Finalize_minimal();
  return ok ? 0 : 1;
}
