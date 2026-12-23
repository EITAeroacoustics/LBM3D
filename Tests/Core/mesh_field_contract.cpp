// Independent consumer: two frames, empty ranks, no solver or IBM dependency.
#include <AMReX.H>
#include <mpi.h>
#include <span>
#include "MeshFile.H"

int main(int argc, char** argv) {
  int provided = MPI_THREAD_SINGLE;
  if (MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided) !=
      MPI_SUCCESS)
    return 1;
  if (provided < MPI_THREAD_MULTIPLE) {
    MPI_Finalize();
    return 1;
  }
  amrex::Initialize(argc, argv);
  {
    using namespace lbm3d;
    bool const owner = amrex::ParallelDescriptor::IOProcessor();
    MeshRows points{owner ? 3 : 0, 0, 3, 3};
    MeshRows cells{owner ? 1 : 0, 0, 1, 1};
    MeshRows mixed{owner ? 5 : 0, 0, 5, 5};
    FieldBuffer<double> encoding;
    double const* first = nullptr;
    for (int step : {0, 1}) {
      MeshFile file("trial", 0.5 * step, step, "Triangle", 0, encoding);
      file.Topology(mixed, 1, [&](auto emit) {
        AMREX_ALWAYS_ASSERT(step == 0);
        if (owner)
          for (int value : {3, 3, 0, 1, 2})
            emit(value);
      });
      file.Points(points, [&](auto emit) {
        AMREX_ALWAYS_ASSERT(step == 0);
        if (owner) {
          emit(0., 0., 0.);
          emit(1., 0., 0.);
          emit(0., 1., 0.);
        }
      });
      file.Field(FieldDescriptor{"label", H5T_NATIVE_INT32, 1,
                                 FieldLifetime::Static, FieldAssociation::Node},
                 points, [&](auto emit) {
                   AMREX_ALWAYS_ASSERT(step == 0);
                   if (owner)
                     for (int id : {7, 8, 9})
                       emit(id);
                 });
      file.Field(FieldDescriptor{"pressure_delta", H5T_NATIVE_DOUBLE, 1,
                                 FieldLifetime::PerFrame},
                 cells, [&](auto emit) {
                   if (owner)
                     emit(step + 0.25);
                 });
      double const sample = step + 0.75;
      file.ScalarField(
          FieldDescriptor{"borrowed", H5T_NATIVE_DOUBLE, 1,
                          FieldLifetime::PerFrame},
          cells, owner ? std::span(&sample, 1) : std::span<double const>{});
      // Only the owner supplies a batch. Empty ranks still participate
      // in both collective writes, including on the appended frame.
      struct Sample {
        double rho, ux, uy, uz;
      } value{step + 1., 2., -3., 4. + step};
      bool pending = owner;
      file.MomentFields(GridFields{}, cells, [&]() -> std::span<Sample const> {
        if (!pending)
          return {};
        pending = false;
        return {&value, 1};
      });
      file.Publish();
      if (step == 0)
        first = encoding.data();
      AMREX_ALWAYS_ASSERT(first && first == encoding.data());
    }
    if (owner)
      AMREX_ALWAYS_ASSERT(ScientificFile::FinishSeries("trial"));
  }
  amrex::Finalize();
  return MPI_Finalize() == MPI_SUCCESS ? 0 : 1;
}
