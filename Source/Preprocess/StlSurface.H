#ifndef LBM3D_PREPROCESS_STL_SURFACE_H_
#define LBM3D_PREPROCESS_STL_SURFACE_H_

#include "SurfelTypes.H"

#include <mpi.h>

#include <cstdint>
#include <string>
#include <vector>

namespace lbm3d::preprocess {

struct StlShard {
  std::uint64_t triangle_count = 0;
  std::vector<SurfaceTriangle> triangles;
};

// Collective MPI-IO read of a binary STL. Triangle IDs are the zero-based
// record positions in the file, independent of the preprocessing rank count.
// ASCII STL is rejected.
StlShard ReadBinaryStlShard(std::string const& path, MPI_Comm comm);

} // namespace lbm3d::preprocess

#endif
