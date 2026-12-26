#ifndef LBM3D_PREPROCESS_STL_SURFACE_H_
#define LBM3D_PREPROCESS_STL_SURFACE_H_

#include "SurfelTypes.H"

#include <AMReX_INT.H>
#include <AMReX_PODVector.H>
#include <mpi.h>

#include <functional>
#include <iosfwd>
#include <string>

namespace lbm3d::preprocess {

struct StlShard {
  amrex::Long triangle_count = 0;
  amrex::PODVector<SurfaceTriangle> triangles;
};

namespace detail {
// The caller supplies a seekable binary stream and its matching close
// operation.
StlShard ReadStlStream(std::string const& path, MPI_Comm comm,
                       std::istream& input, std::function<void()> const& close);
} // namespace detail

// Collective sharded read of a binary STL. Triangle IDs are the zero-based
// record positions in the file, independent of the preprocessing rank count.
// ASCII STL is rejected.
StlShard ReadBinaryStlShard(std::string const& path, MPI_Comm comm);

} // namespace lbm3d::preprocess

#endif
