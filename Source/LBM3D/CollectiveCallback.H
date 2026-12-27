#ifndef LBM3D_COLLECTIVE_CALLBACK_H_
#define LBM3D_COLLECTIVE_CALLBACK_H_

#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParallelReduce.H>
#include <mpi.h>
#include <cstdio>
#include <cstring>
#include <exception>
#include <stdexcept>

namespace lbm3d::detail {

// A callback must finish its own communication before returning or throwing.
// A max reduction selects the lowest failing rank (zero means success).
// The clock and wall-time checks can carry this code in their own reduction.
class CallbackFailure {
public:
  template <class Callback>
  int Capture(MPI_Comm comm, char const* phase, int step,
              Callback const& call) {
    ranks = amrex::ParallelDescriptor::NProcs(comm);
    if (ranks == 1) {
      call();
      return 0;
    }
    auto reject = [&](char const* reason) {
      int const rank = amrex::ParallelDescriptor::MyProc(comm);
      std::memset(message, 0, sizeof(message));
      std::snprintf(message, sizeof(message), "%s step=%d rank=%d: %s", phase,
                    step, rank, reason);
      return ranks - rank;
    };
    try {
      call();
    } catch (std::exception const& error) {
      return reject(error.what());
    } catch (...) {
      return reject("unknown exception");
    }
    return 0;
  }

  bool Distributed() const { return ranks > 1; }

  void Rethrow(MPI_Comm comm, int code) const {
    if (!code)
      return;
    amrex::ParallelDescriptor::Bcast(message, sizeof(message), ranks - code,
                                     comm);
    throw std::runtime_error(message);
  }

  void Resolve(MPI_Comm comm, int code) const {
    if (Distributed()) {
      if (comm == amrex::ParallelDescriptor::Communicator())
        amrex::ParallelDescriptor::ReduceIntMax(code);
      else
        amrex::ParallelAllReduce::Max(code, comm);
      Rethrow(comm, code);
    }
  }

private:
  int ranks = 0;
  mutable char message[1024];
};

template <class Callback>
void CollectiveCallback(MPI_Comm comm, char const* phase, int step,
                        Callback const& call) {
  CallbackFailure failure;
  int const code = failure.Capture(comm, phase, step, call);
  failure.Resolve(comm, code);
}

} // namespace lbm3d::detail
#endif
