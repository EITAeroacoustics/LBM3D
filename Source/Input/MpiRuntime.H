#ifndef LBM3D_MPI_RUNTIME_H_
#define LBM3D_MPI_RUNTIME_H_

#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace lbm3d::input {

// Open MPI 4 and 5 can share a SONAME. Check the loaded implementation
// before initialization, including direct (no mpirun) invocations.
inline bool CheckMpiRuntime() {
  char library[MPI_MAX_LIBRARY_VERSION_STRING]{};
  int length = 0;
  if (MPI_Get_library_version(library, &length) != MPI_SUCCESS || length <= 0 ||
      length > MPI_MAX_LIBRARY_VERSION_STRING) {
    std::fprintf(stderr, "ExaFlow cannot identify the MPI runtime\n");
    return false;
  }
  // Open MPI may include the terminating NUL in the reported length.
  if (library[length - 1] == '\0')
    --length;
  std::string_view const version(library, static_cast<std::size_t>(length));
  if (version.substr(0, version.find(',')) != "Open MPI v5.0.11") {
    std::fprintf(stderr, "ExaFlow requires Open MPI 5.0.11, loaded %.*s\n",
                 length, library);
    return false;
  }
  // A legacy ORTE launcher can still start a binary linked to libmpi 5.
  auto const* launcher = std::getenv("OMPI_VERSION");
  if (std::getenv("OMPI_MCA_orte_launch") ||
      (launcher && std::string_view(launcher) != "5.0.11")) {
    std::fprintf(stderr, "ExaFlow requires the Open MPI 5.0.11 launcher. "
                         "Check PATH and the job environment.\n");
    return false;
  }
  return true;
}

} // namespace lbm3d::input
#endif
