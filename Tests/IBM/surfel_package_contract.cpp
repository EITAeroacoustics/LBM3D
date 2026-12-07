#include <CasePackage.H>
#include <PhysicalPopulations.H>
#include <D3Q19.H>
#include <Equilibrium.H>
#include <InitialStateWriter.H>
#include <LBM3D.H>
#include <SurfelPackage.H>
#include <SurfelBounce.H>
#include <SurfelBounceRoutes.H>
#include <SurfelDirectPlan.H>
#include <SurfelGather.H>
#include <SurfelGpuSampler.H>
#include <SurfelRoutes.H>
#include <SurfelSlotRoutes.H>
#include <SurfelSlotValues.H>
#include <SurfelSweptExchange.H>
#include <SurfelVolumeExchange.H>

#include "SurfelReference.H"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <mpi.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <set>
#include <string>
#include <utility>

namespace {

std::uint64_t Mix(std::uint64_t hash, std::uint64_t value) {
  return (hash ^ value) * 1099511628211ULL;
}

std::uint64_t Bits(double value) {
  std::uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

std::uint64_t VolumeRecordHash(int recipient, std::array<int, 3> const& cell,
                               double volume) {
  std::uint64_t hash = Mix(14695981039346656037ULL, recipient);
  for (int coordinate : cell) {
    hash = Mix(hash, static_cast<std::uint64_t>(coordinate));
  }
  return Mix(hash, Bits(volume));
}

struct Summary {
  long long boxes = 0;
  long long fluid_cells = 0;
  long long directions = 0;
  long long supports = 0;
  std::uint64_t hash = 0;
  double solid_volume = 0.0;
  double surface_volume = 0.0;
};

struct RouteCounts {
  long long remote_supports = 0;
  long long remote_requests = 0;
  long long sampled_requests = 0;
  std::uint64_t bounce_hash = 0;
  std::uint64_t swept_hash = 0;
  std::uint64_t direct_hash = 0;
  std::uint64_t slot_hash = 0;
  long long direct_records = 0;
};

struct VolumeCheck {
  lbm3d::ibm::SparseCellVolumes known;
  long long remote_count = 0;
};

AMREX_GPU_HOST_DEVICE lbm3d::MacroscopicState SampleMacro(int i, int j,
                                                          int k) noexcept {
  return {1.0 + 0.0001 * (i + 2 * j + 3 * k), 0.001 * (i - 12),
          0.0007 * (j - 12), 0.0003 * (k - 12)};
}

void CheckBounceHandCase() {
  lbm3d::SurfelDirectionData direction{};
  direction.triangle_id = 7;
  direction.incoming_direction = 1;
  direction.centroid = {1.0, 2.0, 3.0};
  direction.supports = {{{0, 0, 0}, 0.25, {0.0, 0.0, 0.0}},
                        {{1, 0, 0}, 0.75, {1.0, 0.0, 0.0}}};
  lbm3d::SurfelBoxData box{};
  box.box_id = 0;
  box.directions.push_back(direction);
  lbm3d::ibm::SurfelGatherPlan plan;
  plan.routes = {{0, 0, 0, 0, 0}, {0, 0, 1, 0, 0}};
  std::vector<lbm3d::ibm::SurfelSample> const samples{
      {0.2, 1.0, {0.0, 0.0, 0.0}}, {0.4, 1.0, {0.0, 0.0, 0.0}}};
  auto const result =
      lbm3d::ibm::ComputeNoSlipBounce({box}, plan, samples, {0.0, 0.0, 0.0});
  AMREX_ALWAYS_ASSERT(result.contributions.size() == 2);
  AMREX_ALWAYS_ASSERT(std::abs(result.incoming_mass - 0.35) < 1.e-14);
  AMREX_ALWAYS_ASSERT(std::abs(result.outgoing_mass - 0.35) < 1.e-14);
  AMREX_ALWAYS_ASSERT(std::abs(result.contributions[0].mass - 0.0875) < 1.e-14);
  AMREX_ALWAYS_ASSERT(std::abs(result.contributions[1].mass - 0.2625) < 1.e-14);
  AMREX_ALWAYS_ASSERT(result.contributions[0].outgoing_direction == 2);
  AMREX_ALWAYS_ASSERT(std::abs(result.body_impulse[0] - 0.7) < 1.e-14);
  AMREX_ALWAYS_ASSERT(std::abs(result.body_torque_impulse[1] - 2.1) < 1.e-14);
  AMREX_ALWAYS_ASSERT(std::abs(result.body_torque_impulse[2] + 1.4) < 1.e-14);
  std::vector<lbm3d::ibm::SurfelSample> const varying_velocity{
      {0.2, 1.0, {0.1, 0.0, 0.0}}, {0.4, 1.0, {-0.1, 0.0, 0.0}}};
  auto const scattered = lbm3d::ibm::ComputeNoSlipBounce(
      {box}, plan, varying_velocity, {0.0, 0.0, 0.0});
  AMREX_ALWAYS_ASSERT(std::abs(scattered.contributions[0].mass - 0.0803125) <
                      1.e-14);
  AMREX_ALWAYS_ASSERT(std::abs(scattered.contributions[1].mass - 0.2696875) <
                      1.e-14);
  AMREX_ALWAYS_ASSERT(std::abs(scattered.outgoing_mass - 0.35) < 1.e-14);
  AMREX_ALWAYS_ASSERT(std::abs(scattered.body_impulse[0] - 0.7) < 1.e-14);
  auto const empty =
      lbm3d::ibm::ComputeNoSlipBounce({}, {}, {}, {0.0, 0.0, 0.0});
  AMREX_ALWAYS_ASSERT(empty.contributions.empty() &&
                      empty.incoming_mass == 0.0 && empty.outgoing_mass == 0.0);
}

Summary Summarize(std::vector<lbm3d::SurfelBoxData> const& local,
                  double cell_volume, std::array<double, 3> const& center) {
  Summary result;
  result.boxes = local.size();
  for (auto const& box : local) {
    std::set<std::pair<std::uint64_t, std::array<int, 3>>> seen_surfels;
    result.fluid_cells += box.fluid_cells.size();
    for (auto const& fluid : box.fluid_cells) {
      AMREX_ALWAYS_ASSERT(std::isfinite(fluid.volume) && fluid.volume >= 0.0 &&
                          fluid.volume <= cell_volume);
      result.solid_volume += cell_volume - fluid.volume;
      std::uint64_t hash = Mix(14695981039346656037ULL, box.box_id);
      for (int cell : fluid.cell) {
        hash = Mix(hash, static_cast<std::uint64_t>(cell));
      }
      hash = Mix(hash, Bits(fluid.volume));
      for (double value : fluid.centroid) {
        hash = Mix(hash, Bits(value));
      }
      result.hash ^= hash;
    }
    result.directions += box.directions.size();
    for (auto const& direction : box.directions) {
      AMREX_ALWAYS_ASSERT(direction.incoming_direction > 0 &&
                          direction.incoming_direction < 19);
      AMREX_ALWAYS_ASSERT(std::isfinite(direction.area) &&
                          direction.area > 0.0);
      if (seen_surfels.insert({direction.triangle_id, direction.surfel_cell})
              .second) {
        double projected_centroid = 0.0;
        for (int d = 0; d < 3; ++d) {
          projected_centroid +=
              direction.normal[d] * (direction.centroid[d] - center[d]);
        }
        result.surface_volume += direction.area * projected_centroid / 3.0;
      }
      std::uint64_t hash = Mix(14695981039346656037ULL, box.box_id);
      hash = Mix(hash, direction.triangle_id);
      for (int cell : direction.surfel_cell) {
        hash = Mix(hash, static_cast<std::uint64_t>(cell));
      }
      hash = Mix(hash, direction.incoming_direction);
      for (double value : direction.centroid) {
        hash = Mix(hash, Bits(value));
      }
      for (double value : direction.normal) {
        hash = Mix(hash, Bits(value));
      }
      hash = Mix(hash, Bits(direction.area));
      result.supports += direction.supports.size();
      for (auto const& support : direction.supports) {
        AMREX_ALWAYS_ASSERT(std::isfinite(support.volume) &&
                            support.volume > 0.0);
        for (int cell : support.source_cell) {
          hash = Mix(hash, static_cast<std::uint64_t>(cell));
        }
        hash = Mix(hash, Bits(support.volume));
        for (double value : support.centroid) {
          hash = Mix(hash, Bits(value));
        }
      }
      result.hash ^= hash;
    }
  }
  Summary global;
  long long local_counts[4]{result.boxes, result.fluid_cells, result.directions,
                            result.supports};
  long long global_counts[4]{};
  BL_MPI_REQUIRE(MPI_Allreduce(local_counts, global_counts, 4, MPI_LONG_LONG,
                               MPI_SUM,
                               amrex::ParallelDescriptor::Communicator()));
  BL_MPI_REQUIRE(MPI_Allreduce(&result.hash, &global.hash, 1, MPI_UINT64_T,
                               MPI_BXOR,
                               amrex::ParallelDescriptor::Communicator()));
  double local_volumes[2]{result.solid_volume, result.surface_volume};
  double global_volumes[2]{};
  BL_MPI_REQUIRE(MPI_Allreduce(local_volumes, global_volumes, 2, MPI_DOUBLE,
                               MPI_SUM,
                               amrex::ParallelDescriptor::Communicator()));
  global.boxes = global_counts[0];
  global.fluid_cells = global_counts[1];
  global.directions = global_counts[2];
  global.supports = global_counts[3];
  global.solid_volume = global_volumes[0];
  global.surface_volume = global_volumes[1];
  return global;
}

VolumeCheck CheckVolumeExchange(std::vector<lbm3d::SurfelBoxData> const& local,
                                amrex::BoxArray const& boxes,
                                amrex::DistributionMapping const& mapping,
                                amrex::Geometry const& geometry) {
  auto known =
      lbm3d::ibm::ExchangeSurfelCellVolumes(local, boxes, mapping, geometry);
  int const my_rank = amrex::ParallelDescriptor::MyProc();
  auto const& domain = geometry.Domain();
  double cell_volume = 1.0;
  for (int axis = 0; axis < 3; ++axis) {
    cell_volume *= geometry.CellSize(axis);
  }
  std::uint64_t send_hash = 0;
  long long send_count = 0;
  for (auto const& box : local) {
    for (auto const& fluid : box.fluid_cells) {
      AMREX_ALWAYS_ASSERT(known.at(fluid.cell) == fluid.volume);
      std::set<int> recipients;
      for (int q = 1; q < lbm3d::d3q19::ndir; ++q) {
        std::array<int, 3> neighbor{fluid.cell[0] + lbm3d::d3q19::cx[q],
                                    fluid.cell[1] + lbm3d::d3q19::cy[q],
                                    fluid.cell[2] + lbm3d::d3q19::cz[q]};
        bool inside = true;
        for (int axis = 0; axis < 3; ++axis) {
          if (neighbor[axis] < domain.smallEnd(axis)) {
            inside &= geometry.isPeriodic(axis);
            neighbor[axis] += domain.length(axis);
          } else if (neighbor[axis] > domain.bigEnd(axis)) {
            inside &= geometry.isPeriodic(axis);
            neighbor[axis] -= domain.length(axis);
          }
        }
        if (!inside) {
          continue;
        }
        amrex::IntVect const index(
            AMREX_D_DECL(neighbor[0], neighbor[1], neighbor[2]));
        auto const intersections =
            boxes.intersections(amrex::Box(index, index));
        AMREX_ALWAYS_ASSERT(intersections.size() == 1);
        int const owner = mapping[intersections.front().first];
        if (owner != my_rank) {
          recipients.insert(owner);
        }
      }
      for (int recipient : recipients) {
        send_hash ^= VolumeRecordHash(recipient, fluid.cell, fluid.volume);
        ++send_count;
      }
    }
  }
  std::uint64_t receive_hash = 0;
  long long receive_count = 0;
  for (auto const& [cell, volume] : known) {
    AMREX_ALWAYS_ASSERT(std::isfinite(volume) && volume >= 0.0 &&
                        volume <= cell_volume);
    amrex::IntVect const index(AMREX_D_DECL(cell[0], cell[1], cell[2]));
    auto const intersections = boxes.intersections(amrex::Box(index, index));
    AMREX_ALWAYS_ASSERT(intersections.size() == 1);
    if (mapping[intersections.front().first] != my_rank) {
      receive_hash ^= VolumeRecordHash(my_rank, cell, volume);
      ++receive_count;
    }
  }
  std::uint64_t global_hashes[2]{send_hash, receive_hash};
  long long global_counts[2]{send_count, receive_count};
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, global_hashes, 2, MPI_UINT64_T,
                               MPI_BXOR,
                               amrex::ParallelDescriptor::Communicator()));
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, global_counts, 2, MPI_LONG_LONG,
                               MPI_SUM,
                               amrex::ParallelDescriptor::Communicator()));
  AMREX_ALWAYS_ASSERT(global_hashes[0] == global_hashes[1]);
  AMREX_ALWAYS_ASSERT(global_counts[0] == global_counts[1]);
  return {std::move(known), global_counts[1]};
}

std::uint64_t CheckSweptExchange(lbm3d::ibm::SweptVolumes const& swept,
                                 std::vector<lbm3d::SurfelBoxData> const& local,
                                 amrex::BoxArray const& boxes,
                                 amrex::DistributionMapping const& mapping,
                                 amrex::Geometry const& geometry) {
  lbm3d::ibm::SparseCellVolumes local_volumes;
  for (auto const& box : local) {
    for (auto const& fluid : box.fluid_cells) {
      local_volumes.emplace(fluid.cell, fluid.volume);
    }
  }
  double cell_volume = 1.0;
  for (int axis = 0; axis < 3; ++axis) {
    cell_volume *= geometry.CellSize(axis);
  }
  std::uint64_t local_hash = 0;
  for (auto const& [source, volume] : swept) {
    amrex::IntVect const index(
        AMREX_D_DECL(source.cell[0], source.cell[1], source.cell[2]));
    auto const intersections = boxes.intersections(amrex::Box(index, index));
    AMREX_ALWAYS_ASSERT(intersections.size() == 1);
    AMREX_ALWAYS_ASSERT(mapping[intersections.front().first] ==
                        amrex::ParallelDescriptor::MyProc());
    auto const found = local_volumes.find(source.cell);
    double const fluid_volume =
        found == local_volumes.end() ? cell_volume : found->second;
    AMREX_ALWAYS_ASSERT(volume > 0.0 && volume <= fluid_volume + 1.e-10);
    std::uint64_t hash = Mix(14695981039346656037ULL, source.direction);
    for (int cell : source.cell) {
      hash = Mix(hash, static_cast<std::uint64_t>(cell));
    }
    local_hash ^= Mix(hash, Bits(volume));
  }
  std::uint64_t global_hash = 0;
  BL_MPI_REQUIRE(MPI_Allreduce(&local_hash, &global_hash, 1, MPI_UINT64_T,
                               MPI_BXOR,
                               amrex::ParallelDescriptor::Communicator()));
  return global_hash;
}

std::pair<std::uint64_t, long long>
CheckDirectPlan(std::vector<lbm3d::ibm::DirectTransportRecord> const& direct,
                amrex::BoxArray const& boxes,
                amrex::DistributionMapping const& mapping, bool source_owned) {
  std::uint64_t local_hash = 0;
  std::set<std::pair<std::array<int, 3>, int>> seen;
  for (auto const& record : direct) {
    auto const& owned = source_owned ? record.source_cell : record.target_cell;
    amrex::IntVect const index(AMREX_D_DECL(owned[0], owned[1], owned[2]));
    auto const intersections = boxes.intersections(amrex::Box(index, index));
    AMREX_ALWAYS_ASSERT(intersections.size() == 1);
    AMREX_ALWAYS_ASSERT(mapping[intersections.front().first] ==
                        amrex::ParallelDescriptor::MyProc());
    AMREX_ALWAYS_ASSERT(
        seen.insert({record.source_cell, record.direction}).second);
    AMREX_ALWAYS_ASSERT(
        record.source_volume >= 0.0 && record.target_volume > 0.0 &&
        record.swept_volume >= 0.0 && record.direct_volume >= 0.0);
    AMREX_ALWAYS_ASSERT(std::abs(record.direct_volume + record.swept_volume -
                                 record.source_volume) < 1.e-12);
    std::uint64_t hash = Mix(14695981039346656037ULL, record.direction);
    for (int coordinate : record.source_cell) {
      hash = Mix(hash, static_cast<std::uint64_t>(coordinate));
    }
    for (int coordinate : record.target_cell) {
      hash = Mix(hash, static_cast<std::uint64_t>(coordinate));
    }
    hash = Mix(hash, Bits(record.source_volume));
    hash = Mix(hash, Bits(record.target_volume));
    hash = Mix(hash, Bits(record.swept_volume));
    local_hash ^= Mix(hash, Bits(record.direct_volume));
  }
  std::uint64_t global_hash = 0;
  long long local_count = direct.size();
  long long global_count = 0;
  BL_MPI_REQUIRE(MPI_Allreduce(&local_hash, &global_hash, 1, MPI_UINT64_T,
                               MPI_BXOR,
                               amrex::ParallelDescriptor::Communicator()));
  BL_MPI_REQUIRE(MPI_Allreduce(&local_count, &global_count, 1, MPI_LONG_LONG,
                               MPI_SUM,
                               amrex::ParallelDescriptor::Communicator()));
  return {global_hash, global_count};
}

std::uint64_t CheckGpuSamples(std::vector<lbm3d::SurfelBoxData> const& local,
                              lbm3d::ibm::SurfelGatherPlan const& plan,
                              lbm3d::LoadedCasePackage const& package,
                              amrex::Geometry const& geometry,
                              amrex::DistributionMapping const& mapping) {
  lbm3d::CaseDefinition definition;
  definition.boundary = package.boundary;
  definition.initial_condition = [](lbm3d::InitialStateWriter& writer) {
    writer.Fill([] AMREX_GPU_DEVICE(int, int, int) noexcept {
      return lbm3d::MacroscopicState{1.0, 0.0, 0.0, 0.0};
    });
  };
  amrex::AmrInfo mesh_info;
  mesh_info.blocking_factor = {package.blocking_factor};
  mesh_info.max_grid_size = {package.max_grid_size};
  lbm3d::LBM3D solver(0.1, std::move(definition), geometry, mesh_info,
                      lbm3d::GridLayout{package.boxes, mapping});
  solver.InitData();
  lbm3d::ibm::SurfelGpuSampler sampler(solver.DistributionState(),
                                       plan.sample_requests);
  lbm3d::ibm::SurfelGatherWorkspace gather_workspace(plan);
  for (int step = 0; step < 3; ++step) {
    auto const& values = lbm3d::ibm::GatherSurfelSamples(
        plan,
        [&](std::vector<lbm3d::ibm::SurfelRequest> const& requests,
            std::vector<lbm3d::ibm::SurfelSample>& samples) {
          AMREX_ALWAYS_ASSERT(requests.size() == plan.sample_requests.size());
          sampler.Sample(solver.MakePhysicalPopulationReader(),
                         solver.RelaxationTime(), samples);
        },
        gather_workspace);
    for (int route = 0; route < values.size(); ++route) {
      int const q = plan.route_requests[route].incoming_direction;
      double const weight = double(lbm3d::d3q19::weight_numerators[q]) / 36.0;
      AMREX_ALWAYS_ASSERT(
          std::abs(values[route].post_collision_population - weight) < 1.0e-12);
      AMREX_ALWAYS_ASSERT(std::abs(values[route].rho - 1.0) < 1.0e-12);
      for (double velocity : values[route].velocity) {
        AMREX_ALWAYS_ASSERT(std::abs(velocity) < 1.0e-12);
      }
    }
    if (step < 2) {
      solver.AdvanceOneStep();
    }
  }

  lbm3d::CaseDefinition nonuniform_definition;
  nonuniform_definition.boundary = package.boundary;
  nonuniform_definition.initial_condition =
      [](lbm3d::InitialStateWriter& writer) {
        writer.Fill([] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
          return SampleMacro(i, j, k);
        });
      };
  lbm3d::LBM3D nonuniform(0.1, std::move(nonuniform_definition), geometry,
                          mesh_info, lbm3d::GridLayout{package.boxes, mapping});
  nonuniform.InitData();
  lbm3d::ibm::SurfelGpuSampler nonuniform_sampler(
      nonuniform.DistributionState(), plan.sample_requests);
  auto const& samples = lbm3d::ibm::GatherSurfelSamples(
      plan,
      [&](std::vector<lbm3d::ibm::SurfelRequest> const& requests,
          std::vector<lbm3d::ibm::SurfelSample>& values) {
        AMREX_ALWAYS_ASSERT(requests.size() == plan.sample_requests.size());
        nonuniform_sampler.Sample(nonuniform.MakePhysicalPopulationReader(),
                                  nonuniform.RelaxationTime(), values);
      },
      gather_workspace);
  for (int route = 0; route < samples.size(); ++route) {
    auto const& request = plan.route_requests[route];
    auto const& cell = request.source_cell;
    int const q = request.incoming_direction;
    auto const macro = SampleMacro(cell[0], cell[1], cell[2]);
    double const weight = double(lbm3d::d3q19::weight_numerators[q]) / 36.0;
    double const expected = lbm3d::Equilibrium(
        weight, lbm3d::d3q19::cx[q], lbm3d::d3q19::cy[q], lbm3d::d3q19::cz[q],
        macro.rho, macro.ux, macro.uy, macro.uz);
    AMREX_ALWAYS_ASSERT(
        std::abs(samples[route].post_collision_population - expected) < 1.e-7);
    AMREX_ALWAYS_ASSERT(std::abs(samples[route].rho - macro.rho) < 1.e-7);
    AMREX_ALWAYS_ASSERT(std::abs(samples[route].velocity[0] - macro.ux) <
                        1.e-7);
    AMREX_ALWAYS_ASSERT(std::abs(samples[route].velocity[1] - macro.uy) <
                        1.e-7);
    AMREX_ALWAYS_ASSERT(std::abs(samples[route].velocity[2] - macro.uz) <
                        1.e-7);
  }
  std::array<double, 3> center{};
  for (int axis = 0; axis < 3; ++axis) {
    center[axis] = 0.5 * (geometry.ProbLo(axis) + geometry.ProbHi(axis));
  }
  auto const bounce =
      lbm3d::ibm::ComputeNoSlipBounce(local, plan, samples, center);
  AMREX_ALWAYS_ASSERT(bounce.contributions.size() == samples.size());
  AMREX_ALWAYS_ASSERT(bounce.maximum_direction_mass_residual < 1.e-12);
  AMREX_ALWAYS_ASSERT(std::abs(bounce.incoming_mass - bounce.outgoing_mass) <
                      1.e-10);
  std::uint64_t local_slot_hash = 0;
  for (auto const& contribution : bounce.contributions) {
    std::uint64_t hash = Mix(14695981039346656037ULL, contribution.triangle_id);
    for (int cell : contribution.surfel_cell) {
      hash = Mix(hash, static_cast<std::uint64_t>(cell));
    }
    for (int cell : contribution.target_cell) {
      hash = Mix(hash, static_cast<std::uint64_t>(cell));
    }
    hash = Mix(hash, contribution.outgoing_direction);
    local_slot_hash ^= Mix(hash, Bits(contribution.mass));
  }
  std::uint64_t global_slot_hash = 0;
  BL_MPI_REQUIRE(MPI_Allreduce(&local_slot_hash, &global_slot_hash, 1,
                               MPI_UINT64_T, MPI_BXOR,
                               amrex::ParallelDescriptor::Communicator()));
  for (bool odd_step : {false, true}) {
    auto const bounce_plan = lbm3d::ibm::BuildSurfelBounceRoutePlan(
        local, package.boxes, mapping, geometry, odd_step);
    auto const routed = lbm3d::ibm::RouteSurfelBounceMass(
        bounce_plan, bounce.contributions, geometry);
    std::uint64_t local_routed_hash = 0;
    for (auto const& record : routed) {
      amrex::IntVect const index(AMREX_D_DECL(
          record.slot_cell[0], record.slot_cell[1], record.slot_cell[2]));
      auto const intersections =
          package.boxes.intersections(amrex::Box(index, index));
      AMREX_ALWAYS_ASSERT(intersections.size() == 1);
      AMREX_ALWAYS_ASSERT(mapping[intersections.front().first] ==
                          amrex::ParallelDescriptor::MyProc());
      int const component =
          odd_step ? record.key.outgoing_direction
                   : lbm3d::d3q19::opposite[record.key.outgoing_direction];
      AMREX_ALWAYS_ASSERT(record.slot_component == component);
      std::uint64_t hash = Mix(14695981039346656037ULL, record.key.triangle_id);
      for (int cell : record.key.surfel_cell) {
        hash = Mix(hash, static_cast<std::uint64_t>(cell));
      }
      for (int cell : record.key.target_cell) {
        hash = Mix(hash, static_cast<std::uint64_t>(cell));
      }
      hash = Mix(hash, record.key.outgoing_direction);
      local_routed_hash ^= Mix(hash, Bits(record.mass));
    }
    std::uint64_t global_routed_hash = 0;
    BL_MPI_REQUIRE(MPI_Allreduce(&local_routed_hash, &global_routed_hash, 1,
                                 MPI_UINT64_T, MPI_BXOR,
                                 amrex::ParallelDescriptor::Communicator()));
    AMREX_ALWAYS_ASSERT(global_routed_hash == global_slot_hash);
    long long const local_count = routed.size();
    long long global_count = 0;
    BL_MPI_REQUIRE(MPI_Allreduce(&local_count, &global_count, 1, MPI_LONG_LONG,
                                 MPI_SUM,
                                 amrex::ParallelDescriptor::Communicator()));
    long long expected_count = 0;
    long long const local_expected = bounce.contributions.size();
    BL_MPI_REQUIRE(MPI_Allreduce(&local_expected, &expected_count, 1,
                                 MPI_LONG_LONG, MPI_SUM,
                                 amrex::ParallelDescriptor::Communicator()));
    AMREX_ALWAYS_ASSERT(global_count == expected_count);
  }
  std::uint64_t local_hash = 0;
  for (auto const& contribution : bounce.contributions) {
    std::uint64_t hash = Mix(14695981039346656037ULL, contribution.triangle_id);
    for (int cell : contribution.target_cell) {
      hash = Mix(hash, static_cast<std::uint64_t>(cell));
    }
    hash = Mix(hash, contribution.incoming_direction);
    hash = Mix(hash, contribution.outgoing_direction);
    local_hash ^= Mix(hash, Bits(contribution.mass));
  }
  std::uint64_t global_hash = 0;
  BL_MPI_REQUIRE(MPI_Allreduce(&local_hash, &global_hash, 1, MPI_UINT64_T,
                               MPI_BXOR,
                               amrex::ParallelDescriptor::Communicator()));
  return global_hash;
}

RouteCounts CheckRoutes(std::vector<lbm3d::SurfelBoxData> const& local,
                        amrex::BoxArray const& boxes,
                        amrex::DistributionMapping const& mapping,
                        lbm3d::LoadedCasePackage const& package,
                        amrex::Geometry const& geometry,
                        lbm3d::ibm::SparseCellVolumes const& nearby_volumes) {
  auto const plan = lbm3d::ibm::BuildSurfelGatherPlan(local, boxes, mapping);
  auto const& routes = plan.routes;
  long long support_count = 0;
  for (auto const& box : local) {
    for (auto const& direction : box.directions) {
      support_count += direction.supports.size();
    }
  }
  AMREX_ALWAYS_ASSERT(routes.size() == support_count);
  long long remote_supports = 0;
  for (auto const& route : routes) {
    auto const& support = local[route.local_box_index]
                              .directions[route.direction_index]
                              .supports[route.support_index];
    auto const& cell = support.source_cell;
    amrex::IntVect const index(AMREX_D_DECL(cell[0], cell[1], cell[2]));
    AMREX_ALWAYS_ASSERT(boxes[route.source_box_id].contains(index));
    AMREX_ALWAYS_ASSERT(route.source_rank == mapping[route.source_box_id]);
    remote_supports += route.source_rank != amrex::ParallelDescriptor::MyProc();
  }
  AMREX_ALWAYS_ASSERT(plan.outgoing_route_indices.size() <= remote_supports);
  lbm3d::ibm::SurfelGatherWorkspace gather_workspace(plan);
  auto const& samples = lbm3d::ibm::GatherSurfelSamples(
      plan,
      [&](std::vector<lbm3d::ibm::SurfelRequest> const& requests,
          std::vector<lbm3d::ibm::SurfelSample>& values) {
        AMREX_ALWAYS_ASSERT(requests.size() == values.size());
        for (int request = 0; request < requests.size(); ++request) {
          auto const& cell = requests[request].source_cell;
          int const direction = requests[request].incoming_direction;
          amrex::IntVect const index(AMREX_D_DECL(cell[0], cell[1], cell[2]));
          auto const intersections =
              boxes.intersections(amrex::Box(index, index));
          AMREX_ALWAYS_ASSERT(intersections.size() == 1);
          AMREX_ALWAYS_ASSERT(mapping[intersections.front().first] ==
                              amrex::ParallelDescriptor::MyProc());
          double const value = 1000000.0 * cell[0] + 1000.0 * cell[1] +
                               cell[2] + 0.01 * direction;
          values[request] = {
              value, value + 1.0, {value + 2.0, value + 3.0, value + 4.0}};
        }
      },
      gather_workspace);
  AMREX_ALWAYS_ASSERT(samples.size() == routes.size());
  for (int route = 0; route < routes.size(); ++route) {
    auto const& request = plan.route_requests[route];
    auto const& cell = request.source_cell;
    double const value = 1000000.0 * cell[0] + 1000.0 * cell[1] + cell[2] +
                         0.01 * request.incoming_direction;
    AMREX_ALWAYS_ASSERT(samples[route].post_collision_population == value);
    AMREX_ALWAYS_ASSERT(samples[route].rho == value + 1.0);
    for (int component = 0; component < 3; ++component) {
      AMREX_ALWAYS_ASSERT(samples[route].velocity[component] ==
                          value + 2.0 + component);
    }
  }
  long long local_counts[3]{
      remote_supports,
      static_cast<long long>(plan.outgoing_route_indices.size()),
      static_cast<long long>(plan.sample_requests.size())};
  long long global_counts[3]{};
  BL_MPI_REQUIRE(MPI_Allreduce(local_counts, global_counts, 3, MPI_LONG_LONG,
                               MPI_SUM,
                               amrex::ParallelDescriptor::Communicator()));
  std::uint64_t const bounce_hash =
      CheckGpuSamples(local, plan, package, geometry, mapping);
  auto const swept = lbm3d::ibm::ExchangeSurfelSweptVolumes(local, plan);
  std::uint64_t const swept_hash =
      CheckSweptExchange(swept, local, boxes, mapping, geometry);
  auto const direct = lbm3d::ibm::BuildSurfelDirectPlan(
      nearby_volumes, swept, boxes, mapping, geometry);
  auto const [direct_hash, direct_count] =
      CheckDirectPlan(direct, boxes, mapping, true);
  auto const odd_plan =
      lbm3d::ibm::BuildOddDirectRoutePlan(direct, boxes, mapping, geometry);
  auto const& odd_direct = odd_plan.records;
  auto const [odd_hash, odd_count] =
      CheckDirectPlan(odd_direct, boxes, mapping, false);
  AMREX_ALWAYS_ASSERT(odd_hash == direct_hash && odd_count == direct_count);
  std::array<double, 3> center{};
  for (int axis = 0; axis < 3; ++axis) {
    center[axis] = 0.5 * (geometry.ProbLo(axis) + geometry.ProbHi(axis));
  }
  auto const bounce =
      lbm3d::ibm::ComputeNoSlipBounce(local, plan, samples, center);
  std::vector<double> source_post_collision;
  source_post_collision.reserve(direct.size());
  for (auto const& record : direct) {
    auto const& cell = record.source_cell;
    source_post_collision.push_back(1000000.0 * cell[0] + 1000.0 * cell[1] +
                                    cell[2] + 0.01 * record.direction);
  }
  auto const odd_post_collision =
      lbm3d::ibm::RouteOddDirectPostCollision(odd_plan, source_post_collision);
  for (int index = 0; index < odd_direct.size(); ++index) {
    auto const& record = odd_direct[index];
    auto const& cell = record.source_cell;
    double const expected = 1000000.0 * cell[0] + 1000.0 * cell[1] + cell[2] +
                            0.01 * record.direction;
    AMREX_ALWAYS_ASSERT(odd_post_collision[index] == expected);
  }
  std::uint64_t parity_hash = 0;
  for (bool odd_step : {false, true}) {
    auto const bounce_plan = lbm3d::ibm::BuildSurfelBounceRoutePlan(
        local, boxes, mapping, geometry, odd_step);
    auto const routed = lbm3d::ibm::RouteSurfelBounceMass(
        bounce_plan, bounce.contributions, geometry);
    auto const& records = odd_step ? odd_direct : direct;
    auto const& post_collision =
        odd_step ? odd_post_collision : source_post_collision;
    auto const slot_plan = lbm3d::ibm::BuildSurfelSlotPlan(
        records, lbm3d::ibm::BounceSlotAddresses(bounce_plan, geometry),
        odd_step);
    auto const values =
        lbm3d::ibm::AssembleSurfelSlotValues(slot_plan, post_collision, routed);
    AMREX_ALWAYS_ASSERT(values.size() == records.size());
    std::uint64_t local_hash = 0;
    for (auto const& value : values) {
      std::uint64_t hash = Mix(14695981039346656037ULL, value.direction);
      for (int cell : value.target_cell) {
        hash = Mix(hash, static_cast<std::uint64_t>(cell));
      }
      local_hash ^= Mix(hash, Bits(value.population));
    }
    std::uint64_t global_hash = 0;
    BL_MPI_REQUIRE(MPI_Allreduce(&local_hash, &global_hash, 1, MPI_UINT64_T,
                                 MPI_BXOR,
                                 amrex::ParallelDescriptor::Communicator()));
    if (odd_step) {
      AMREX_ALWAYS_ASSERT(global_hash == parity_hash);
    } else {
      parity_hash = global_hash;
    }
  }
  return {global_counts[0], global_counts[1], global_counts[2], bounce_hash,
          swept_hash,       direct_hash,      parity_hash,      direct_count};
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    CheckBounceHandCase();
    std::string directory;
    amrex::ParmParse("package").get("path", directory);
    auto const package = lbm3d::ReadCasePackage(directory);
    AMREX_ALWAYS_ASSERT(package.has_surfels);
    auto const mapping = lbm3d::SelectCaseMapping(package);
    auto const geometry = lbm3d::CaseGeometry(package);
    double cell_volume = 1.0;
    std::array<double, 3> center{};
    for (int d = 0; d < 3; ++d) {
      cell_volume *= geometry.CellSize(d);
      center[d] = 0.5 * (geometry.ProbLo(d) + geometry.ProbHi(d));
    }
    auto const original_boxes =
        lbm3d::ReadSurfelBoxes(directory, package.boxes, mapping);
    for (auto const& box : original_boxes) {
      auto const fluid_only =
          lbm3d::ReadSurfelFluidCells(directory, box.box_id);
      AMREX_ALWAYS_ASSERT(fluid_only.size() == box.fluid_cells.size());
      for (std::size_t index = 0; index < fluid_only.size(); ++index) {
        AMREX_ALWAYS_ASSERT(fluid_only[index].cell ==
                            box.fluid_cells[index].cell);
        AMREX_ALWAYS_ASSERT(fluid_only[index].volume ==
                            box.fluid_cells[index].volume);
        AMREX_ALWAYS_ASSERT(fluid_only[index].centroid ==
                            box.fluid_cells[index].centroid);
      }
    }
    auto const original = Summarize(original_boxes, cell_volume, center);
    VolumeCheck const original_volume_exchange =
        CheckVolumeExchange(original_boxes, package.boxes, mapping, geometry);
    RouteCounts const original_routes =
        CheckRoutes(original_boxes, package.boxes, mapping, package, geometry,
                    original_volume_exchange.known);
    amrex::Vector<int> owners = mapping.ProcessorMap();
    for (int box = 0; box < owners.size(); ++box) {
      owners[box] = (box + 1) % amrex::ParallelDescriptor::NProcs();
    }
    amrex::DistributionMapping const alternate(owners);
    auto const remapped_boxes =
        lbm3d::ReadSurfelBoxes(directory, package.boxes, alternate);
    auto const remapped = Summarize(remapped_boxes, cell_volume, center);
    VolumeCheck const remapped_volume_exchange =
        CheckVolumeExchange(remapped_boxes, package.boxes, alternate, geometry);
    RouteCounts const remapped_routes =
        CheckRoutes(remapped_boxes, package.boxes, alternate, package, geometry,
                    remapped_volume_exchange.known);
    AMREX_ALWAYS_ASSERT(original.boxes == package.boxes.size());
    AMREX_ALWAYS_ASSERT(original.fluid_cells > 0 && original.directions > 0 &&
                        original.supports > 0);
    AMREX_ALWAYS_ASSERT(original.boxes == remapped.boxes);
    AMREX_ALWAYS_ASSERT(original.fluid_cells == remapped.fluid_cells);
    AMREX_ALWAYS_ASSERT(original.directions == remapped.directions);
    AMREX_ALWAYS_ASSERT(original.supports == remapped.supports);
    AMREX_ALWAYS_ASSERT(original.hash == remapped.hash);
    AMREX_ALWAYS_ASSERT(original_routes.bounce_hash ==
                        remapped_routes.bounce_hash);
    AMREX_ALWAYS_ASSERT(original_routes.swept_hash ==
                        remapped_routes.swept_hash);
    AMREX_ALWAYS_ASSERT(original_routes.direct_hash ==
                        remapped_routes.direct_hash);
    AMREX_ALWAYS_ASSERT(original_routes.slot_hash == remapped_routes.slot_hash);
    AMREX_ALWAYS_ASSERT(original_routes.direct_records ==
                        remapped_routes.direct_records);
    AMREX_ALWAYS_ASSERT(
        std::abs(original.solid_volume - original.surface_volume) < 1.0e-10);
    AMREX_ALWAYS_ASSERT(
        std::abs(original.solid_volume - remapped.solid_volume) < 1.0e-10);
    if (amrex::ParallelDescriptor::NProcs() > 1) {
      AMREX_ALWAYS_ASSERT(remapped_routes.remote_supports > 0);
      AMREX_ALWAYS_ASSERT(original_volume_exchange.remote_count > 0 &&
                          remapped_volume_exchange.remote_count > 0);
    }
    amrex::Print()
        << "SURFEL_PACKAGE ranks=" << amrex::ParallelDescriptor::NProcs()
        << " boxes=" << original.boxes
        << " fluid_cells=" << original.fluid_cells
        << " directions=" << original.directions
        << " supports=" << original.supports << " hash=" << std::hex
        << original.hash << std::dec
        << " solid_volume=" << std::setprecision(17) << original.solid_volume
        << " remote_supports=" << original_routes.remote_supports
        << " remapped_remote_supports=" << remapped_routes.remote_supports
        << " remote_requests=" << original_routes.remote_requests
        << " remapped_remote_requests=" << remapped_routes.remote_requests
        << " sampled_requests=" << original_routes.sampled_requests
        << " remapped_sampled_requests=" << remapped_routes.sampled_requests
        << " bounce_hash=" << std::hex << original_routes.bounce_hash
        << " swept_hash=" << original_routes.swept_hash << std::dec
        << " direct_hash=" << std::hex << original_routes.direct_hash
        << std::dec << " direct_records=" << original_routes.direct_records
        << " remote_volumes=" << original_volume_exchange.remote_count
        << " remapped_remote_volumes=" << remapped_volume_exchange.remote_count
        << '\n';
  }
  amrex::Finalize();
}
