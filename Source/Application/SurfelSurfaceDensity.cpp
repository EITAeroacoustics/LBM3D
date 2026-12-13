#include "ScientificOutput.H"
#include <AMReX_BLProfiler.H>
#include "SurfelSurfaceDensity.H"

#include <CasePackage.H>
#include <PhysicalPopulations.H>
#include <SurfelPackage.H>
#include <LBM3D.H>

#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_BoxList.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>
#include <AMReX_Math.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace lbm3d {

std::string ReadSurfelSurfaceDensityPath() {
  std::string path;
  amrex::ParmParse("lbm3d").query("surfel_density_path", path);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      path.empty() || IsScientificOutput(path) ||
          std::filesystem::path(path).extension() == ".pvtp",
      "lbm3d.surfel_density_path must end in .pvtp, .xdmf or .h5.");
  return path;
}

namespace {

constexpr int stencil_radius_cells = 2;
constexpr int density_ghost_cells = stencil_radius_cells + 1;
constexpr double affine_pivot_roundoff_ulps = 64.0;

struct VertexRequest {
  std::array<double, 3> position;
  std::array<int, 3> first;
  std::array<int, 3> last;
};

std::string PieceName(std::string const& path, int rank) {
  std::filesystem::path const output(path);
  return output.stem().string() + "_rank" + std::to_string(rank) + ".vtp";
}

std::vector<int> NeededBoxes(amrex::BoxArray const& boxes,
                             std::vector<SurfelBoxData> const& local_facets) {
  std::vector<int> active(boxes.size(), 0);
  for (SurfelBoxData const& box : local_facets) {
    active[box.box_id] = !box.facets.empty();
  }
  int const status =
      MPI_Allreduce(MPI_IN_PLACE, active.data(), boxes.size(), MPI_INT, MPI_MAX,
                    amrex::ParallelDescriptor::Communicator());
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(status == MPI_SUCCESS,
                                   "MPI_Allreduce failed for Surfel boxes.");
  std::vector<int> needed(boxes.size(), 0);
  for (int box_id = 0; box_id < boxes.size(); ++box_id) {
    if (!active[box_id]) {
      continue;
    }
    amrex::Box search = boxes[box_id];
    search.grow(density_ghost_cells);
    std::vector<std::pair<int, amrex::Box>> intersections;
    boxes.intersections(search, intersections);
    for (auto const& intersection : intersections) {
      needed[intersection.first] = 1;
    }
  }
  return needed;
}

amrex::MultiFab MakeDensityShell(LBM3D const& solver,
                                 std::string const& package_directory,
                                 int finest_level,
                                 std::vector<int> const& needed,
                                 std::vector<int>& selected_to_original) {
  auto const& distribution = solver.DistributionState();
  auto const& boxes = distribution.boxArray();
  auto const& mapping = distribution.DistributionMap();
  amrex::BoxList selected_boxes;
  for (int box_id = 0; box_id < boxes.size(); ++box_id) {
    if (needed[box_id]) {
      selected_to_original.push_back(box_id);
      selected_boxes.push_back(boxes[box_id]);
    }
  }
  amrex::BoxArray const patches(std::move(selected_boxes));
  amrex::MultiFab rho(
      patches, amrex::MakeSimilarDM(patches, boxes, mapping, amrex::IntVect(0)),
      1, density_ghost_cells);
  rho.setVal(std::numeric_limits<double>::quiet_NaN());
  auto const physical = solver.MakePhysicalPopulationReader();
  auto const original_arrays = distribution.const_arrays();
  for (amrex::MFIter mfi(rho, false); mfi.isValid(); ++mfi) {
    int const original_box = selected_to_original[mfi.index()];
    int const original_local_box = distribution.localindex(original_box);
    auto const field = original_arrays[original_local_box];
    auto const output = rho[mfi].array();
    amrex::ParallelFor(
        mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
          output(i, j, k) =
              physical.ReadMoments(field, original_local_box, i, j, k).rho;
        });
    // The package records every solid or cut cell in the surface bounds.
    // Only complete fluid cells participate in point reconstruction.
    auto const fluid_records = ReadRefinedSurfelFluidCells(
        package_directory, finest_level, original_box);
    if (!fluid_records.empty()) {
      std::vector<std::array<int, 3>> excluded_cells;
      excluded_cells.reserve(fluid_records.size());
      for (auto const& record : fluid_records) {
        amrex::IntVect const cell(
            AMREX_D_DECL(record.cell[0], record.cell[1], record.cell[2]));
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            mfi.validbox().contains(cell),
            "Surfel fluid-cell record lies outside its grid box; regenerate "
            "the case package.");
        excluded_cells.push_back(record.cell);
      }
      amrex::Gpu::DeviceVector<std::array<int, 3>> device_cells(
          excluded_cells.size());
      amrex::Gpu::copy(amrex::Gpu::hostToDevice, excluded_cells.begin(),
                       excluded_cells.end(), device_cells.begin());
      auto const* cells = device_cells.data();
      double const invalid = std::numeric_limits<double>::quiet_NaN();
      amrex::ParallelFor(static_cast<int>(excluded_cells.size()),
                         [=] AMREX_GPU_DEVICE(int index) noexcept {
                           auto const& cell = cells[index];
                           output(cell[0], cell[1], cell[2]) = invalid;
                         });
      amrex::Gpu::streamSynchronizeAll();
    }
  }
  rho.FillBoundary();
  return rho;
}

AMREX_GPU_DEVICE double
ReconstructVertex(VertexRequest const& request,
                  amrex::Array4<amrex::Real const> const& density,
                  amrex::GpuArray<amrex::Real, 3> const& origin,
                  amrex::GpuArray<amrex::Real, 3> const& cell_size,
                  amrex::GpuArray<int, 3> const& domain_first) noexcept {
  // Weighted affine fit on complete fluid-cell centers. The stencil is
  // determined only by the vertex coordinate, so neighboring facets give
  // the same value to a shared geometric vertex.
  double system[4][5]{};
  int sample_count = 0;
  for (int k = request.first[2]; k <= request.last[2]; ++k) {
    for (int j = request.first[1]; j <= request.last[1]; ++j) {
      for (int i = request.first[0]; i <= request.last[0]; ++i) {
        double const delta[3] = {
            origin[0] + (i - domain_first[0] + 0.5) * cell_size[0] -
                request.position[0],
            origin[1] + (j - domain_first[1] + 0.5) * cell_size[1] -
                request.position[1],
            origin[2] + (k - domain_first[2] + 0.5) * cell_size[2] -
                request.position[2]};
        double const rho = density(i, j, k);
        if (!amrex::Math::isfinite(rho)) {
          continue;
        }
        double const basis[4] = {1.0, delta[0] / cell_size[0],
                                 delta[1] / cell_size[1],
                                 delta[2] / cell_size[2]};
        double const distance_squared =
            basis[1] * basis[1] + basis[2] * basis[2] + basis[3] * basis[3];
        double const weight = 1.0 / (1.0 + distance_squared);
        for (int row = 0; row < 4; ++row) {
          for (int column = 0; column < 4; ++column) {
            system[row][column] += weight * basis[row] * basis[column];
          }
          system[row][4] += weight * basis[row] * rho;
        }
        ++sample_count;
      }
    }
  }
  if (sample_count < 4) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  for (int column = 0; column < 4; ++column) {
    int pivot = column;
    for (int row = column + 1; row < 4; ++row) {
      if (amrex::Math::abs(system[row][column]) >
          amrex::Math::abs(system[pivot][column])) {
        pivot = row;
      }
    }
    if (amrex::Math::abs(system[pivot][column]) <=
        affine_pivot_roundoff_ulps * std::numeric_limits<double>::epsilon() *
            system[0][0]) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    if (pivot != column) {
      for (int entry = column; entry < 5; ++entry) {
        double const swap = system[pivot][entry];
        system[pivot][entry] = system[column][entry];
        system[column][entry] = swap;
      }
    }
    double const diagonal = system[column][column];
    for (int entry = column; entry < 5; ++entry) {
      system[column][entry] /= diagonal;
    }
    for (int row = column + 1; row < 4; ++row) {
      double const multiple = system[row][column];
      for (int entry = column; entry < 5; ++entry) {
        system[row][entry] -= multiple * system[column][entry];
      }
    }
  }
  for (int row = 3; row >= 1; --row) {
    for (int column = 0; column < row; ++column) {
      system[column][4] -= system[column][row] * system[row][4];
    }
  }
  return system[0][4];
}

std::vector<double> SampleVertices(LBM3D const& solver,
                                   amrex::MultiFab const& density,
                                   int selected_box,
                                   SurfelBoxData const& facets) {
  auto const geometry = solver.DomainGeometry();
  auto const cell_size = geometry.CellSizeArray();
  auto const& owning_box = solver.DistributionState().boxArray()[facets.box_id];
  std::vector<VertexRequest> requests;
  for (SurfelFacetData const& facet : facets.facets) {
    for (int axis = 0; axis < 3; ++axis) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          facet.surfel_cell[axis] >= owning_box.smallEnd(axis) &&
              facet.surfel_cell[axis] <= owning_box.bigEnd(axis),
          "Surfel facet cell lies outside its grid box; regenerate the case "
          "package.");
    }
    for (auto const& vertex : facet.vertices) {
      VertexRequest request{vertex, {}, {}};
      for (int axis = 0; axis < 3; ++axis) {
        double const offset =
            (vertex[axis] - geometry.ProbLo(axis)) / cell_size[axis];
        double const facet_offset =
            double(facet.surfel_cell[axis]) - geometry.Domain().smallEnd(axis);
        // At a grid face the two outermost centers are equidistant.
        // Include both, so reflection about a grid plane preserves the fit.
        constexpr double grid_roundoff_ulps = 16.;
        double const scale =
            std::max({1., std::abs(offset),
                      std::abs(geometry.ProbLo(axis)) / cell_size[axis]});
        double const tolerance =
            grid_roundoff_ulps * std::numeric_limits<double>::epsilon() * scale;
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            std::isfinite(offset) && tolerance < 0.5 &&
                offset >= facet_offset - tolerance &&
                offset <= facet_offset + 1. + tolerance,
            "EB2 facet vertex lies outside its recorded cell.");
        int const base = geometry.Domain().smallEnd(axis);
        request.first[axis] = base +
                              static_cast<int>(std::ceil(offset - tolerance)) -
                              1 - stencil_radius_cells;
        request.last[axis] = base +
                             static_cast<int>(std::floor(offset + tolerance)) +
                             stencil_radius_cells;
      }
      requests.push_back(request);
    }
  }
  if (requests.empty()) {
    return {};
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      requests.size() <= std::size_t(std::numeric_limits<int>::max()),
      "Surfel surface box has too many vertices for one GPU launch.");
  amrex::Gpu::DeviceVector<VertexRequest> device_requests(requests.size());
  amrex::Gpu::DeviceVector<double> device_values(requests.size());
  amrex::Gpu::copy(amrex::Gpu::hostToDevice, requests.begin(), requests.end(),
                   device_requests.begin());
  amrex::GpuArray<amrex::Real, 3> origin{geometry.ProbLo(0), geometry.ProbLo(1),
                                         geometry.ProbLo(2)};
  amrex::GpuArray<int, 3> domain_first{geometry.Domain().smallEnd(0),
                                       geometry.Domain().smallEnd(1),
                                       geometry.Domain().smallEnd(2)};
  auto const values = density.const_arrays();
  auto const field = values[density.localindex(selected_box)];
  auto const* input = device_requests.data();
  double* output = device_values.data();
  amrex::ParallelFor(static_cast<int>(requests.size()),
                     [=] AMREX_GPU_DEVICE(int index) noexcept {
                       output[index] =
                           ReconstructVertex(input[index], field, origin,
                                             cell_size, domain_first);
                     });
  amrex::Gpu::PinnedVector<double> host_values(requests.size());
  amrex::Gpu::copy(amrex::Gpu::deviceToHost, device_values.begin(),
                   device_values.end(), host_values.begin());
  amrex::Gpu::streamSynchronizeAll();
  std::vector<double> sampled(host_values.begin(), host_values.end());
  for (double rho : sampled) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::isfinite(rho) && rho > 0.0,
        "Surfel vertex density reconstruction failed; check finest-level "
        "fluid-side support and the final distribution state.");
  }
  return sampled;
}

void WritePiece(std::string const& path,
                std::vector<SurfelBoxData> const& local_facets,
                std::vector<std::vector<double>> const& densities) {
  std::size_t polygon_count = 0;
  std::size_t vertex_count = 0;
  for (auto const& box : local_facets) {
    polygon_count += box.facets.size();
    for (auto const& facet : box.facets) {
      vertex_count += facet.vertices.size();
    }
  }
  std::ofstream output(path);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(output.good(),
                                   "Cannot create Surfel VTK piece: " + path);
  output << std::setprecision(17) << "<?xml version=\"1.0\"?>\n"
         << "<VTKFile type=\"PolyData\" version=\"0.1\" "
            "byte_order=\"LittleEndian\">\n"
         << "<PolyData><Piece NumberOfPoints=\"" << vertex_count
         << "\" NumberOfVerts=\"0\" NumberOfLines=\"0\" "
            "NumberOfStrips=\"0\" NumberOfPolys=\""
         << polygon_count << "\">\n"
         << "<Points><DataArray type=\"Float64\" NumberOfComponents=\"3\" "
            "format=\"ascii\">\n";
  for (auto const& box : local_facets) {
    for (auto const& facet : box.facets) {
      for (auto const& vertex : facet.vertices) {
        output << vertex[0] << ' ' << vertex[1] << ' ' << vertex[2] << '\n';
      }
    }
  }
  output << "</DataArray></Points>\n<Polys>\n"
         << "<DataArray type=\"Int64\" Name=\"connectivity\" "
            "format=\"ascii\">\n";
  for (std::size_t vertex = 0; vertex < vertex_count; ++vertex) {
    output << vertex << '\n';
  }
  output << "</DataArray>\n<DataArray type=\"Int64\" Name=\"offsets\" "
            "format=\"ascii\">\n";
  std::size_t offset = 0;
  for (auto const& box : local_facets) {
    for (auto const& facet : box.facets) {
      offset += facet.vertices.size();
      output << offset << '\n';
    }
  }
  output << "</DataArray></Polys>\n<PointData Scalars=\"rho\">\n"
         << "<DataArray type=\"Float64\" Name=\"rho\" "
            "format=\"ascii\">\n";
  for (auto const& box_values : densities) {
    for (double rho : box_values) {
      output << rho << '\n';
    }
  }
  output << "</DataArray></PointData>\n</Piece></PolyData></VTKFile>\n";
  output.close();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(output.good(),
                                   "Cannot finish Surfel VTK piece: " + path);
}

void WriteParallelHeader(std::string const& path, int ranks) {
  std::ofstream output(path);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      output.good(), "Cannot create parallel Surfel VTK: " + path);
  output << "<?xml version=\"1.0\"?>\n"
         << "<VTKFile type=\"PPolyData\" version=\"0.1\" "
            "byte_order=\"LittleEndian\">\n"
         << "<PPolyData GhostLevel=\"0\">\n"
         << "<PPointData Scalars=\"rho\"><PDataArray type=\"Float64\" "
            "Name=\"rho\"/></PPointData>\n"
         << "<PPoints><PDataArray type=\"Float64\" "
            "NumberOfComponents=\"3\"/></PPoints>\n";
  for (int rank = 0; rank < ranks; ++rank) {
    output << "<Piece Source=\"" << PieceName(path, rank) << "\"/>\n";
  }
  output << "</PPolyData></VTKFile>\n";
  output.close();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      output.good(), "Cannot finish parallel Surfel VTK: " + path);
}

} // namespace

void WriteSurfelSurfaceDensity(LBM3D const& finest,
                               LoadedCasePackage const& package,
                               std::string const& package_directory,
                               std::string const& output_path, int first_step) {
  BL_PROFILE("LBM.WriteSurfelSurfaceDensity");
  auto const& boxes = finest.DistributionState().boxArray();
  auto const& mapping = finest.DistributionState().DistributionMap();
  auto local_facets =
      ReadRefinedSurfelFacetBoxes(package_directory, package, mapping);
  std::vector<int> const needed = NeededBoxes(boxes, local_facets);
  std::vector<int> selected_to_original;
  amrex::MultiFab density =
      MakeDensityShell(finest, package_directory, package.surfel_level, needed,
                       selected_to_original);
  std::vector<int> original_to_selected(boxes.size(), -1);
  for (int selected = 0; selected < selected_to_original.size(); ++selected) {
    original_to_selected[selected_to_original[selected]] = selected;
  }
  std::vector<std::vector<double>> samples;
  samples.reserve(local_facets.size());
  for (SurfelBoxData const& box : local_facets) {
    samples.push_back(
        SampleVertices(finest, density, original_to_selected[box.box_id], box));
  }
  if (IsScientificOutput(output_path))
    return WriteSurfaceXdmf(output_path, finest,
                            finest.Step() >> package.surfel_level, local_facets,
                            samples, first_step);
  int const rank = amrex::ParallelDescriptor::MyProc();
  std::filesystem::path const piece_path =
      std::filesystem::path(output_path).parent_path() /
      PieceName(output_path, rank);
  WritePiece(piece_path.string(), local_facets, samples);
  amrex::ParallelDescriptor::Barrier();
  if (amrex::ParallelDescriptor::IOProcessor()) {
    WriteParallelHeader(output_path, amrex::ParallelDescriptor::NProcs());
  }
  amrex::ParallelDescriptor::Barrier();
  amrex::Print() << "LBM_SURFEL_DENSITY path=" << output_path
                 << " sampling=fluid_side_affine_vertex\n";
}

} // namespace lbm3d
