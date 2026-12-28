#ifndef LBM3D_SCIENTIFIC_OUTPUT_H_
#define LBM3D_SCIENTIFIC_OUTPUT_H_
#include "MeshLayout.H"
#include <Moments.H>
#include <span>
#include <deque>
#include <optional>
#include <functional>
#include <memory>
#include <vector>
#include <AMReX_Box.H>
#include <array>
#include <string>
namespace amrex {
class BoxArray;
class Geometry;
class DistributionMapping;
} // namespace amrex

namespace lbm3d {
struct SampleStorage;
struct GridLevel;
struct VolumeRequest;
class OutputMask;
struct FieldReadback;
template <class T> class FieldBuffer;
// The fixed hierarchy and block ownership are immutable throughout a run.
class VolumePlan {
  struct Storage;
  std::unique_ptr<Storage> storage;

public:
  VolumePlan();
  ~VolumePlan();
  void AddStorage(SampleStorage& bytes) const;
  // Collective, synchronous. Reuse only for the same hierarchy and mask.
  void Publish(VolumeRequest const& request) const;
  void Write(VolumeRequest const& request, std::span<GridLevel const> levels,
             std::vector<amrex::BoxArray> const& covered,
             OutputMask const& mask, FieldReadback& readback, int first_step);
};
struct SurfelBoxData;
struct PlaneCell {
  int level;
  std::array<int, 3> iv{};
  int block = 0;
  unsigned char kind = 3;
  unsigned char split_edges = 0; // Midpoints in face order (-v, +u, +v, -u).
  bool interior_low_corner = false;
  double fraction = 1.;
};
void PublishSeries(std::string const& path);
// Borrowed mesh metadata only. Order is coarse to fine; no field or AA
// reader may escape the sampler.
struct PlaneLevelView {
  amrex::Geometry const& geometry;
  amrex::BoxArray const& layout;
  amrex::DistributionMapping const& mapping;
};
// Levels and cell geometry are borrowed only on the first write.
// An engaged but empty row set denotes a rank with no visible cells.
using PlaneRows = std::optional<std::deque<PlaneCell>>;
struct PlaneMeshView {
  std::span<PlaneLevelView const> levels;
  std::span<amrex::BoxArray const> covered;
  PlaneRows const& rows;
  int axis, index;
  double time;
  int coarse_step;
};
// Each nonempty batch is borrowed until the next read. Empty ends the
// frame. Sampling and file collectives may have different batch sizes.
using PlaneSamples = std::function<std::span<Moments const>()>;
void WritePlaneXdmf(std::string const& path, PlaneMeshView mesh,
                    PlaneSamples const& samples, MeshLayout& layout_plan,
                    int first_step, FieldBuffer<double>& encoding);
// Borrowed for one synchronous write. Geometry is on the finest level,
// while the published step follows the synchronized coarse clock.
struct SurfaceMeshView {
  amrex::BoxArray const& layout;
  amrex::DistributionMapping const& mapping;
  double time;
  int coarse_step;
};
void WriteSurfaceXdmf(std::string const& path, SurfaceMeshView mesh,
                      std::vector<SurfelBoxData> const& boxes,
                      std::span<double const> densities,
                      MeshLayout& layout_plan, int first_step);
} // namespace lbm3d
#endif
