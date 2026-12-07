#include <CasePackage.H>
#include <Driver.H>
#include <InitialStateWriter.H>
#include <SurfelCorrection.H>

#include "../Core/RefinementFieldStream.H"

#include <AMReX.H>
#include <AMReX_Arena.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr std::array<int, 4> checkpoint_steps{1, 2, 10, 32};
using Cell = std::array<int, 3>;
using SolidCellsByBox = std::vector<std::vector<Cell>>;

struct Snapshot {
  std::vector<std::vector<lbm3d::Population>> stored_by_box;
  std::array<double, 6> loads{};
};

SolidCellsByBox
ZeroVolumeCells(std::vector<lbm3d::SurfelBoxData> const& fluid_boxes,
                int box_count) {
  SolidCellsByBox cells(box_count);
  for (auto const& box : fluid_boxes) {
    for (auto const& fluid : box.fluid_cells) {
      if (fluid.volume == 0.0) {
        cells[box.box_id].push_back(fluid.cell);
      }
    }
  }
  return cells;
}

lbm3d::CaseDefinition
MakeCaseDefinition(lbm3d::LoadedCasePackage const& package,
                   std::string const& directory, int level,
                   lbm3d::GridLayout const& layout, bool perturb_solid,
                   SolidCellsByBox solid_cells) {
  lbm3d::CaseDefinition definition;
  definition.boundary = package.boundary;
  if (level > 0) {
    definition.boundary.inlet_sponge_width_cells = 0;
    definition.boundary.outlet_sponge_width_cells = 0;
  }
  definition.uniform_body_force = package.uniform_body_force;
  definition.initial_condition = [directory, level, boxes = layout.boxes,
                                  mapping = layout.mapping, perturb_solid,
                                  solid_cells = std::move(solid_cells)](
                                     lbm3d::InitialStateWriter& writer) {
    amrex::MultiFab macros(boxes, mapping, 4, 0,
                           amrex::MFInfo().SetArena(amrex::The_Cpu_Arena()));
    lbm3d::ReadLevelInitialMacros(directory, level, macros);
    if (perturb_solid && (level == 1 || level == 2)) {
      for (amrex::MFIter mfi(macros, false); mfi.isValid(); ++mfi) {
        auto const values = macros.array(mfi);
        for (Cell const& cell : solid_cells[mfi.index()]) {
          values(cell[0], cell[1], cell[2], 0) += 0.01;
          values(cell[0], cell[1], cell[2], 1) += 0.01;
        }
      }
    }
    writer.FillFromMacroField(macros);
  };
  return definition;
}

Snapshot TakeSnapshot(lbm3d::HierarchyDriver const& driver,
                      lbm3d::ibm::SurfelCorrection& correction) {
  Snapshot snapshot;
  auto const& state = driver.Level(3).DistributionState();
  auto const& boxes = state.boxArray();
  auto const& mapping = state.DistributionMap();
  snapshot.stored_by_box.resize(boxes.size());
  int const rank = amrex::ParallelDescriptor::MyProc();
  for (int box = 0; box < boxes.size(); ++box) {
    if (mapping[box] == rank) {
      snapshot.stored_by_box[box] =
          lbm3d::test::PackValidBox<lbm3d::Population>(state, box);
    }
  }
  auto const force = correction.AccumulatedLocalBodyImpulse();
  auto const torque = correction.AccumulatedLocalBodyTorqueImpulse();
  snapshot.loads = {force[0],  force[1],  force[2],
                    torque[0], torque[1], torque[2]};
  for (double& load : snapshot.loads) {
    amrex::ParallelDescriptor::ReduceRealSum(load);
  }
  correction.ResetAccumulatedLoad();
  return snapshot;
}

void CompareSnapshot(Snapshot const& baseline, Snapshot const& perturbed,
                     amrex::BoxArray const& boxes,
                     std::set<Cell> const& zero_volume_cells, int step) {
  amrex::Long different = 0;
  for (int box = 0; box < boxes.size(); ++box) {
    auto const& expected = baseline.stored_by_box[box];
    auto const& actual = perturbed.stored_by_box[box];
    if (expected.empty()) {
      AMREX_ALWAYS_ASSERT(actual.empty());
      continue;
    }
    AMREX_ALWAYS_ASSERT(expected.size() == actual.size());
    auto const& region = boxes[box];
    std::size_t const cells = region.numPts();
    std::size_t index = 0;
    for (int k = region.smallEnd(2); k <= region.bigEnd(2); ++k) {
      for (int j = region.smallEnd(1); j <= region.bigEnd(1); ++j) {
        for (int i = region.smallEnd(0); i <= region.bigEnd(0); ++i) {
          if (zero_volume_cells.find({i, j, k}) == zero_volume_cells.end()) {
            for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
              different += std::memcmp(&expected[q * cells + index],
                                       &actual[q * cells + index],
                                       sizeof(lbm3d::Population)) != 0;
            }
          }
          ++index;
        }
      }
    }
  }
  for (int component = 0; component < 6; ++component) {
    different += std::memcmp(&baseline.loads[component],
                             &perturbed.loads[component], sizeof(double)) != 0;
  }
  amrex::ParallelDescriptor::ReduceLongSum(different);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      different == 0,
      "Deep-solid coarse-cell perturbation reached L3 fluid populations "
      "or Surfel loads.");
  amrex::Print() << "SOLID_ISOLATION_PASS step=" << step << '\n';
}

void RunPass(lbm3d::LoadedCasePackage const& package,
             std::string const& directory, lbm3d::SolverParameters parameters,
             bool perturb_solid, std::array<Snapshot, 4>& baseline) {
  int const level_count = lbm3d::LevelCount(package);
  std::vector<lbm3d::CaseDefinition> definitions;
  std::vector<amrex::Geometry> geometries;
  std::vector<lbm3d::GridLayout> layouts;
  std::vector<amrex::BoxArray> covered_regions;
  std::set<Cell> finest_zero_volume;
  amrex::Long local_perturbed = 0;
  for (int level = 0; level < level_count; ++level) {
    lbm3d::GridLayout layout{lbm3d::LevelBoxes(package, level),
                             lbm3d::SelectLevelMapping(package, level),
                             level == 0};
    auto const fluid_boxes =
        lbm3d::ReadRefinedFluidBoxes(directory, package, level, layout.mapping);
    auto solid_cells = ZeroVolumeCells(fluid_boxes, layout.boxes.size());
    if (level == 1 || level == 2) {
      for (auto const& cells : solid_cells) {
        local_perturbed += cells.size();
      }
    }
    if (level == 3) {
      for (auto const& cells : solid_cells) {
        finest_zero_volume.insert(cells.begin(), cells.end());
      }
    }
    definitions.push_back(MakeCaseDefinition(package, directory, level, layout,
                                             perturb_solid,
                                             std::move(solid_cells)));
    geometries.push_back(lbm3d::LevelGeometry(package, level));
    layouts.push_back(std::move(layout));
    if (level > 0) {
      auto covered = lbm3d::LevelBoxes(package, level);
      covered.coarsen(2);
      covered_regions.push_back(std::move(covered));
    }
  }
  amrex::ParallelDescriptor::ReduceLongSum(local_perturbed);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      local_perturbed > 0, "Isolation test needs deep solid coarse cells.");
  int const finest = level_count - 1;
  auto local_surfels = lbm3d::ReadRefinedSurfelBoxes(directory, package,
                                                     layouts[finest].mapping);
  auto correction = std::make_unique<lbm3d::ibm::SurfelCorrection>(
      std::move(local_surfels), layouts[finest].boxes, layouts[finest].mapping,
      geometries[finest]);

  amrex::AmrInfo mesh_info;
  mesh_info.blocking_factor = {package.blocking_factor};
  mesh_info.max_grid_size = {package.max_grid_size};
  lbm3d::HierarchyDriver driver(parameters, std::move(definitions),
                                std::move(geometries), mesh_info,
                                std::move(layouts), std::move(covered_regions));
  driver.Run(
      [&](lbm3d::HierarchyDriver const& current) {
        int const step = current.Level(0).Step();
        for (int index = 0; index < checkpoint_steps.size(); ++index) {
          if (step != checkpoint_steps[index]) {
            continue;
          }
          auto snapshot = TakeSnapshot(current, *correction);
          if (perturb_solid) {
            CompareSnapshot(baseline[index], snapshot,
                            current.Level(3).DistributionState().boxArray(),
                            finest_zero_volume, step);
          } else {
            baseline[index] = std::move(snapshot);
          }
          return;
        }
        correction->ResetAccumulatedLoad();
      },
      correction.get());
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    std::string directory;
    amrex::ParmParse("package").get("path", directory);
    auto const package = lbm3d::ReadCasePackage(directory);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        package.version == "LBM3D_CASE_V12" &&
            lbm3d::LevelCount(package) == 4 && package.has_surfels,
        "Solid isolation requires a four-level V12 Surfel package.");
    amrex::Real nu = 0.1;
    amrex::ParmParse("physics").query("nu", nu);
    int max_step = checkpoint_steps.back();
    amrex::ParmParse("test").query("max_step", max_step);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(max_step >= checkpoint_steps.front() &&
                                         max_step <= checkpoint_steps.back(),
                                     "test.max_step must be between 1 and 32.");
    lbm3d::SolverParameters parameters(nu);
    parameters.max_step = max_step;
    std::array<Snapshot, 4> baseline;
    RunPass(package, directory, parameters, false, baseline);
    RunPass(package, directory, parameters, true, baseline);
  }
  amrex::Finalize();
  return 0;
}
