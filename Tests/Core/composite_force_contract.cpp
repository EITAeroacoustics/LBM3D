#include <CaseData.H>
#include <CompositeMetrics.H>
#include <InitialStateWriter.H>
#include <LBM3D.H>

#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {

constexpr amrex::Real density = 1.125;
constexpr std::array<amrex::Real, 3> velocity{0.02, -0.01, 0.005};
constexpr amrex::Real physical_volume = 8.0 * 8.0 * 8.0;

lbm3d::CaseDefinition MakeCase(lbm3d::BodyForce force) {
  lbm3d::CaseDefinition definition;
  definition.uniform_body_force = force;
  definition.initial_condition = [](lbm3d::InitialStateWriter& writer) {
    writer.Fill([rho = density, ux = velocity[0], uy = velocity[1],
                 uz = velocity[2]] AMREX_GPU_DEVICE(int, int, int) noexcept {
      return lbm3d::MacroscopicState{rho, ux, uy, uz};
    });
  };
  return definition;
}

lbm3d::CompositeMoments RunCase(lbm3d::BodyForce force) {
  amrex::Box const coarse_domain(amrex::IntVect(0), amrex::IntVect(7));
  amrex::Box fine_domain = coarse_domain;
  fine_domain.refine(2);
  amrex::RealBox const physical_domain({0.0, 0.0, 0.0}, {8.0, 8.0, 8.0});
  amrex::Array<int, 3> const periodic{1, 1, 1};
  amrex::Geometry const coarse_geometry(coarse_domain, physical_domain, 0,
                                        periodic);
  amrex::Geometry const fine_geometry(fine_domain, physical_domain, 0,
                                      periodic);

  amrex::BoxArray coarse_boxes(coarse_domain);
  coarse_boxes.maxSize(4);
  amrex::Box const covered_box(amrex::IntVect(2), amrex::IntVect(5));
  amrex::BoxArray const coverage(covered_box);
  amrex::BoxArray fine_boxes(covered_box);
  fine_boxes.refine(2);
  fine_boxes.maxSize(4);

  lbm3d::GridLayout coarse_layout{
      coarse_boxes, amrex::DistributionMapping(coarse_boxes), true};
  lbm3d::GridLayout fine_layout{fine_boxes,
                                amrex::DistributionMapping(fine_boxes), false};
  lbm3d::LBM3D coarse(0.06, {}, MakeCase(force), coarse_geometry,
                      coarse_layout);
  lbm3d::LBM3D fine(0.06, {}, MakeCase(force), fine_geometry, fine_layout);
  coarse.InitData();
  fine.InitData();
  std::vector<lbm3d::LBM3D const*> const levels{&coarse, &fine};
  std::vector<amrex::BoxArray> const covered_regions{coverage};
  lbm3d::CompositeStateSampler sampler(levels, covered_regions);
  auto const cached = sampler.Moments();
  auto const one_shot = lbm3d::ComputeCompositeMoments(levels, covered_regions);
  AMREX_ALWAYS_ASSERT(cached.mass == one_shot.mass &&
                      cached.momentum == one_shot.momentum &&
                      cached.kinetic_energy == one_shot.kinetic_energy);
  AMREX_ALWAYS_ASSERT(sampler.CheckState().Valid());
  return cached;
}

void CheckNear(amrex::Real actual, amrex::Real expected, char const* quantity) {
  amrex::Real const tolerance = 5.e-5 * std::max(1.0, std::abs(expected));
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::abs(actual - expected) < tolerance,
                                   quantity);
}

void CheckEmptyContext(bool covered_only) {
  namespace pd = amrex::ParallelDescriptor;
  amrex::Box const domain(amrex::IntVect(0), amrex::IntVect(5));
  amrex::Box const patch(amrex::IntVect(2), amrex::IntVect(3));
  amrex::RealBox const physical({0., 0., 0.}, {6., 6., 6.});
  amrex::Geometry const parent(domain, physical, 0, {1, 1, 1});
  amrex::Geometry const child(amrex::refine(domain, 2), physical, 0, {1, 1, 1});
  amrex::BoxArray boxes(domain);
  boxes.maxSize(2);
  // Rank zero owns all samples. The last rank either has no FABs or owns
  // only the coarse cells covered by the fine patch.
  amrex::Vector<int> owners(boxes.size(), 0);
  if (covered_only)
    for (int i = 0; i < boxes.size(); ++i)
      if (patch.contains(boxes[i]))
        owners[i] = pd::NProcs() - 1;
  lbm3d::CaseDefinition rest;
  rest.initial_condition = [](lbm3d::InitialStateWriter& writer) {
    writer.Fill([] AMREX_GPU_DEVICE(int, int, int) noexcept {
      return lbm3d::MacroscopicState{1., 0., 0., 0.};
    });
  };
  lbm3d::LBM3D coarse(.06, {}, rest, parent,
                      {boxes, amrex::DistributionMapping(owners), true});
  lbm3d::LBM3D fine(.06, {}, rest, child,
                    {amrex::BoxArray(amrex::refine(patch, 2)),
                     amrex::DistributionMapping(amrex::Vector<int>{0}), false});
  coarse.InitData();
  fine.InitData();
  if (covered_only && pd::MyProc() == pd::NProcs() - 1)
    AMREX_ALWAYS_ASSERT(coarse.DistributionState().local_size() == 1);
  lbm3d::CompositeStateSampler sampler({&coarse, &fine},
                                       {amrex::BoxArray(patch)});
  auto const full = sampler.Moments();
  AMREX_ALWAYS_ASSERT(full.Valid());
  CheckNear(full.mass, domain.numPts(), "Global stationary mass");
  CheckNear(full.max_ma, 0., "Global stationary Mach number");
  amrex::ParallelContext::push(MPI_COMM_SELF);
  auto const local = sampler.Moments();
  amrex::ParallelContext::pop();
  if (pd::MyProc() == 0) {
    AMREX_ALWAYS_ASSERT(local.Valid());
    CheckNear(local.mass, full.mass, "Owner stationary mass");
  } else {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !local.Valid() && local.mass == 0. && local.min_rho == 0. &&
            local.min_f == 0. && local.max_ma == 0.,
        "Empty composite context must return default invalid metrics");
  }
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    CheckEmptyContext(false);
    if (amrex::ParallelDescriptor::NProcs() > 1)
      CheckEmptyContext(true);
    auto const unforced = RunCase({});
    auto const forced = RunCase({0.002, -0.001, 0.0005});
    amrex::Real const expected_mass = density * physical_volume;
    amrex::Real const expected_kinetic =
        0.5 * expected_mass *
        (velocity[0] * velocity[0] + velocity[1] * velocity[1] +
         velocity[2] * velocity[2]);
    for (auto const& observed : {unforced, forced}) {
      CheckNear(observed.mass, expected_mass, "Composite physical mass");
      CheckNear(observed.kinetic_energy, expected_kinetic,
                "Composite physical kinetic energy");
      for (int axis = 0; axis < 3; ++axis) {
        CheckNear(observed.momentum[axis], expected_mass * velocity[axis],
                  "Composite physical momentum");
      }
    }
    amrex::Print() << "COMPOSITE_FORCE_CHECK ranks="
                   << amrex::ParallelDescriptor::NProcs()
                   << " mass=" << forced.mass
                   << " momentum_x=" << forced.momentum[0]
                   << " kinetic=" << forced.kinetic_energy << '\n';
  }
  amrex::Finalize();
}
