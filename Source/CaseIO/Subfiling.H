#ifndef LBM3D_SUBFILING_H_
#define LBM3D_SUBFILING_H_
#include <hdf5.h>
#ifndef H5_HAVE_SUBFILING_VFD
#error "ExaFlow requires parallel HDF5 with HDF5_ENABLE_SUBFILING_VFD=ON"
#endif

namespace lbm3d::subfiling {
// The caller must agree on property-list allocation before entering MPI.
inline bool Configure(hid_t access, MPI_Comm comm) {
  int provided = MPI_THREAD_SINGLE;
  return MPI_Query_thread(&provided) == MPI_SUCCESS &&
         provided == MPI_THREAD_MULTIPLE &&
         H5Pset_mpi_params(access, comm, MPI_INFO_NULL) >= 0 &&
         H5Pset_fapl_subfiling(access, nullptr) >= 0;
}
} // namespace lbm3d::subfiling
#endif
