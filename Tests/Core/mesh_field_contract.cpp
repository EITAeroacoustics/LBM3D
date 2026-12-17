// Independent consumer: two frames, empty ranks, no solver or IBM dependency.
#include <AMReX.H>
#include "MeshFile.H"

int main(int argc, char** argv) {
  amrex::Initialize(argc, argv);
  {
    using namespace lbm3d;
    bool const owner = amrex::ParallelDescriptor::IOProcessor();
    MeshRows points{owner ? 3 : 0, 0, 3, 3};
    MeshRows cells{owner ? 1 : 0, 0, 1, 1};
    MeshRows mixed{owner ? 5 : 0, 0, 5, 5};
    for (int step : {0, 1}) {
      MeshFile file("trial", 0.5 * step, step, "Triangle", 0);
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
      file.Publish();
    }
    if (owner)
      AMREX_ALWAYS_ASSERT(ScientificFile::FinishSeries("trial"));
  }
  amrex::Finalize();
}
