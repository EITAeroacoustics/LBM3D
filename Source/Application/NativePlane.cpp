#include "ScientificOutput.H"
#include "OutputMask.H"
#include <AMReX_BLProfiler.H>
#include "SamplePlane.H"
#include <LBM3D.H>
#include <Moments.H>
#include <PhysicalPopulations.H>
#include <AMReX_BoxList.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>
#include <AMReX_Print.H>
#include <filesystem>
#include <fstream>
#include <iomanip>

namespace lbm3d {
namespace {
void WritePiece(std::ostream& out, std::vector<PlaneCell> const& cells,
                int axis) {
  auto n = cells.size();
  out << std::setprecision(17)
      << "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" "
         "byte_order=\"LittleEndian\"><UnstructuredGrid><Piece "
         "NumberOfPoints=\""
      << 4 * n << "\" NumberOfCells=\"" << n
      << "\">\n<Points><DataArray type=\"Float64\" NumberOfComponents=\"3\" "
         "format=\"ascii\">\n";
  for (auto const& p : cells)
    for (int v : {0, 1, 3, 2}) {
      for (int d = 0; d < 3; ++d) {
        int bit = d == (axis + 1) % 3 ? 1 : 2;
        out << p.x[d] + (d != axis && (v & bit) ? p.width[d] : 0.) << ' ';
      }
      out << '\n';
    }
  out << "</DataArray></Points><Cells><DataArray type=\"Int64\" "
         "Name=\"connectivity\" format=\"ascii\">";
  for (std::size_t i = 0; i < 4 * n; ++i)
    out << i << ' ';
  out << "</DataArray><DataArray type=\"Int64\" Name=\"offsets\" "
         "format=\"ascii\">";
  for (std::size_t i = 1; i <= n; ++i)
    out << 4 * i << ' ';
  out << "</DataArray><DataArray type=\"UInt8\" Name=\"types\" "
         "format=\"ascii\">";
  for (std::size_t i = 0; i < n; ++i)
    out << "9 ";
  out << "</DataArray></Cells><CellData Scalars=\"rho\" "
         "Vectors=\"velocity\"><DataArray type=\"Float64\" Name=\"rho\" "
         "format=\"ascii\">";
  for (auto const& p : cells)
    out << p.rho << ' ';
  out << "</DataArray><DataArray type=\"Float64\" Name=\"velocity\" "
         "NumberOfComponents=\"3\" format=\"ascii\">";
  for (auto const& p : cells)
    out << p.u[0] << ' ' << p.u[1] << ' ' << p.u[2] << '\n';
  out << "</DataArray><DataArray type=\"Int32\" Name=\"refinement_level\" "
         "format=\"ascii\">";
  for (auto const& p : cells)
    out << p.level << ' ';
  out << "</DataArray><DataArray type=\"Float64\" Name=\"cell_width\" "
         "format=\"ascii\">";
  for (auto const& p : cells)
    out << p.width[0] << ' ';
  out << "</DataArray></CellData></Piece></UnstructuredGrid></VTKFile>\n";
}
} // namespace
void WriteNativePlane(std::vector<LBM3D const*> const& levels,
                      std::vector<amrex::BoxArray> const& covered, int axis,
                      int index, std::string const& path, OutputMask* mask,
                      int first_step) {
  BL_PROFILE("LBM.WriteNativePlane");
  namespace mpi = amrex::ParallelDescriptor;
  auto const& fine = levels.back()->DomainGeometry();
  int offset = index - fine.Domain().smallEnd(axis);
  double position = fine.ProbLo(axis) + (offset + 0.5) * fine.CellSize(axis);
  std::vector<PlaneCell> cells;
  for (int level = 0; level < int(levels.size()); ++level) {
    auto const& solver = *levels[level];
    auto const& geom = solver.DomainGeometry();
    auto const& state = solver.DistributionState();
    auto reader = solver.MakePhysicalPopulationReader();
    int plane =
        geom.Domain().smallEnd(axis) + (offset >> (levels.size() - 1 - level));
    for (amrex::MFIter mfi(state, false); mfi.isValid(); ++mfi) {
      auto slice = mfi.validbox();
      if (plane < slice.smallEnd(axis) || plane > slice.bigEnd(axis))
        continue;
      slice.setRange(axis, plane);
      amrex::BoxList visible;
      if (level < int(covered.size()))
        covered[level].complementIn(visible, slice);
      else
        visible.push_back(slice);
      auto field = state[mfi].const_array();
      int local = state.localindex(mfi.index());
      for (auto const& box : visible) {
        amrex::Gpu::DeviceVector<Moments> device(box.numPts());
        auto values = device.data();
        auto const dx = geom.CellSizeArray();
        auto masks = mask ? mask->Slice(level, mfi.index(), mfi.validbox(), box,
                                        dx[0] * dx[1] * dx[2])
                          : std::vector<CellMask>{};
        amrex::Gpu::DeviceVector<CellMask> device_masks(masks.size());
        if (!masks.empty())
          amrex::Gpu::copy(amrex::Gpu::hostToDevice, masks.begin(), masks.end(),
                           device_masks.begin());
        CellMask const* flags = masks.empty() ? nullptr : device_masks.data();
        amrex::ParallelFor(
            box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
              auto q = box.index(amrex::IntVect(i, j, k));
              if (flags && flags[q].kind == 1) {
                values[q] = Moments{};
                return;
              }
              values[q] = reader.ReadMoments(field, local, i, j, k);
            });
        std::vector<Moments> host(box.numPts());
        amrex::Gpu::copy(amrex::Gpu::deviceToHost, device.begin(), device.end(),
                         host.begin());
        for (amrex::Long q = 0; q < box.numPts(); ++q) {
          auto iv = box.atOffset(q);
          auto const& m = host[q];
          PlaneCell p{{}, {}, m.rho, {m.ux, m.uy, m.uz}, level};
          p.iv = {iv[0], iv[1], iv[2]};
          p.block = mfi.index();
          if (!masks.empty()) {
            if (masks[q].kind == 1)
              continue;
            p.kind = masks[q].kind;
            p.fraction = masks[q].fraction;
          }
          for (int d = 0; d < 3; ++d) {
            p.width[d] = geom.CellSize(d);
            p.x[d] = d == axis
                         ? position
                         : geom.ProbLo(d) +
                               (iv[d] - geom.Domain().smallEnd(d)) * p.width[d];
          }
          cells.push_back(p);
        }
      }
    }
  }
  if (IsScientificOutput(path))
    return WritePlaneXdmf(path, levels, covered, axis, index, cells,
                          first_step);
  std::filesystem::path file(path);
  auto stem = file.stem().string();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(stem.find_first_of("<>&\"") ==
                                       std::string::npos,
                                   "Invalid XML plane filename.");
  auto piece = [&](int rank) {
    return stem + "_" + std::to_string(rank) + ".vtu";
  };
  int failed = 0;
  if (mpi::IOProcessor()) {
    std::error_code ec;
    if (std::filesystem::is_regular_file(file))
      std::filesystem::remove(file, ec);
    failed = bool(ec);
  }
  mpi::ReduceIntMax(failed);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!failed,
                                   "Cannot clear previous plane index.");
  if (!cells.empty()) {
    std::ofstream out(file.parent_path() / piece(mpi::MyProc()));
    WritePiece(out, cells, axis);
    out.close();
    failed = !out;
  }
  mpi::ReduceIntMax(failed);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!failed,
                                   "Failed to write native plane piece.");
  int active = !cells.empty();
  std::vector<int> ranks(mpi::NProcs());
  mpi::Gather(&active, 1, ranks.data(), 1, mpi::IOProcessorNumber());
  amrex::Long count = cells.size();
  mpi::ReduceLongSum(count);
  if (mpi::IOProcessor()) {
    std::ofstream out(path + ".tmp");
    out << R"(<VTKFile type="PUnstructuredGrid" version="0.1" byte_order="LittleEndian"><PUnstructuredGrid GhostLevel="0"><PCellData Scalars="rho" Vectors="velocity"><PDataArray type="Float64" Name="rho"/><PDataArray type="Float64" Name="velocity" NumberOfComponents="3"/><PDataArray type="Int32" Name="refinement_level"/><PDataArray type="Float64" Name="cell_width"/></PCellData><PPoints><PDataArray type="Float64" NumberOfComponents="3"/></PPoints>)";
    for (int r = 0; r < mpi::NProcs(); ++r)
      if (ranks[r])
        out << "<Piece Source=\"" << piece(r) << "\"/>";
    out << "</PUnstructuredGrid></VTKFile>\n";
    out.close();
    failed = !out || std::rename((path + ".tmp").c_str(), path.c_str()) != 0;
  }
  mpi::ReduceIntMax(failed);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!failed,
                                   "Cannot publish native plane index.");
  amrex::Print() << "LBM_SAMPLE_PLANE path=" << path << " axis=" << axis
                 << " finest_index=" << index
                 << " physical_position=" << position << " cells=" << count
                 << '\n';
}
} // namespace lbm3d
