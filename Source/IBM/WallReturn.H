#ifndef LBM3D_IBM_WALL_RETURN_H_
#define LBM3D_IBM_WALL_RETURN_H_

#include "ReflectedPopulationGpu.H"
#include "ReflectedTargetRoutes.H"
#include "ReflectedSampleIndex.H"
#include <EbTransportData.H>
#include <memory>
#include <EbWallParameters.H>
#include "WallObservation.H"
#include <cmath>
#include <map>

namespace lbm3d {
struct SurfelBoxData;
}
namespace lbm3d::ibm::detail {

// Minimum sum of squared population changes divided by quadrature weight
// subject to zero mass change and the specified first moment.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE double
MinimumReturnMass(int q, case_io::Point3 const& a) noexcept {
  constexpr auto x = d3q19::cx, y = d3q19::cy, z = d3q19::cz;
  constexpr auto w = d3q19::weight_numerators;
  return (3. * w[q] / d3q19::weight_denominator) *
         (x[q] * a[0] + y[q] * a[1] + z[q] * a[2]);
}

class PressurePlan;

class WallReturn {
public:
  explicit WallReturn(EbWallParameters settings);
  ~WallReturn();
  void PlanArrival(ReflectedTargetRoutes const& physical,
                   std::vector<case_io::TransportSourceData> const& sources,
                   std::vector<double> const& odd_volumes);
  struct IncidentBin {
    double volume;
    int q, end;
  };
  struct IncidentSite {
    case_io::Point3 mean{};
    double sum = 0., norm = 0.;
    int begin = 0, end = 0, sample = -1;
  };
  struct IncidentError {
    double mass = 0., momentum = 0., change = 0.;
  };

  using Cell = case_io::CellIndex;
  using Point = case_io::Point3;
  struct Candidate {
    Cell source, patch, donor;
    Point center, normal;
    double distance, cost;
  };
  struct Job {
    Cell cell, patch;
    Point radius, normal, pressure;
    double area_dt, distance;
    int first, end, donor, density, begin_arrival, end_arrival;
    int patch_slot = -1;
    int incident_slot = -1;
    bool traction_only = false;
  };

  // A cut owns its wall area. Connected full cells may contribute incident
  // volume to this patch. Area is partitioned once during setup.
  void Define(RankedRecords<Candidate> choices,
              std::vector<case_io::EbBlock> const& blocks,
              amrex::BoxArray const& boxes,
              amrex::DistributionMapping const& mapping, double h,
              std::map<Cell, int>& slots,
              std::vector<SurfelBoxData> const& fluid);
  void Plan(std::vector<case_io::TransportSourceData> const& sources,
            amrex::BoxArray const& boxes,
            amrex::DistributionMapping const& mapping,
            amrex::Geometry const& geometry, Point const& center);
  void Bind(ReflectedSampleIndex const& samples);
  std::vector<Job> const& Cells() const { return pending; }
  std::vector<Cell> const& Patches() const { return patches; }
  ReflectedTargetRoutes& Routes(bool old_even) {
    return old_even ? *even : *odd;
  }
  RoutedMassView Compute(PostCollisionCellValues const* samples,
                         double const* velocities, double nu, bool old_even,
                         RoutedMassView arrivals);
  ReflectedBodyLoad Load() const;
  void AddStorage(ReflectedStorage& bytes) const;

  struct Arrival {
    int direction, route;
  };

  void ObserveIn(int steps) { countdown = steps; }
  std::vector<WallObservation> Observations() const;

private:
  friend struct IncidentAccess;
  int countdown = 0;
  amrex::Gpu::DeviceVector<WallObservation> observations;
  EbWallParameters parameters;
  std::unique_ptr<PressurePlan> pressure;
  std::vector<IncidentSite> pending_sites;
  amrex::Gpu::DeviceVector<IncidentSite> incident_sites;
  amrex::Gpu::DeviceVector<IncidentBin> incident_bins;
  amrex::Gpu::DeviceVector<IncidentError> incident_errors;
  double incident_unit = 0.;
  int incident_steps = 0;
  amrex::Gpu::DeviceVector<Arrival> arrival;
  std::vector<Job> pending;
  std::vector<Cell> patches, donors;
  lbm3d::detail::BoundaryPlan<Job> jobs;
  amrex::Gpu::DeviceVector<double> increments;
  std::unique_ptr<ReflectedTargetRoutes> even, odd;
  FirstFailure<int> failure;
};
} // namespace lbm3d::ibm::detail
#endif
