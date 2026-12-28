#include <ArchiveCollectives.H>
#include "GridStaging.H"
#include "ScientificFields.H"
#include <ArrayCapacity.H>
#include <CollectiveCallback.H>

#include <AMReX_Arena.H>
#include <AMReX_AsyncOut.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_PlotFileUtil.H>
#include <AMReX_Print.H>
#include <AMReX_VisMF.H>

#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace lbm3d {
namespace {
namespace pd = amrex::ParallelDescriptor;
namespace fs = std::filesystem;
using amrex::VisMF;
constexpr auto names = GridFields{}.ComponentNames();
constexpr int components = names.size();
static_assert(sizeof(amrex::Real) == 8 && components == 9);

// VTK and yt expect per-FAB headers. Avoid VisMF's additional rank-sized
// combined buffer and restore both global options after synchronous output.
struct PlotOptions {
  VisMF::Header::Version version = VisMF::GetHeaderVersion();
  bool combine = VisMF::GetUseSingleWrite();
  PlotOptions() {
    VisMF::SetHeaderVersion(VisMF::Header::Version_v1);
    VisMF::SetUseSingleWrite(false);
  }
  ~PlotOptions() {
    VisMF::SetUseSingleWrite(combine);
    VisMF::SetHeaderVersion(version);
  }
};

// VisMF::Check opens every FAB and checks the magic, not the last byte.
// Use the official native header encoder and verify the level byte count.
void CheckTrailer(fs::path const& file, std::string const& expected) {
  if (!case_io::FitsBroadcastText(fs::file_size(file)))
    throw std::length_error("Plotfile header exceeds AMReX broadcast limit " +
                            file.string());
  std::ifstream in(file, std::ios::binary);
  auto const length = static_cast<std::streamoff>(expected.size());
  std::string tail(expected.size(), '\0');
  if (!in.seekg(-length, std::ios::end).read(tail.data(), length) ||
      tail != expected)
    throw std::runtime_error("Incomplete Plotfile header " + file.string());
}

void CheckFiles(std::string const& path, std::span<VolumeLevel const> levels) {
  CheckTrailer(fs::path(path) / "Header",
               amrex::MultiFabHeaderPath(int(levels.size()) - 1) + "\n");
  auto const& encoder = amrex::FArrayBox::getFABio();
  for (int lev = 0; lev < int(levels.size()); ++lev) {
    fs::path dir = amrex::LevelFullPath(lev, path);
    CheckTrailer(dir / "Cell_H", ",\n\n");
    std::size_t expected = 0, written = 0;
    auto const& boxes = levels[lev].boxes;
    for (int id = 0; id < boxes.size(); ++id) {
      std::ostringstream header;
      amrex::FArrayBox fab(boxes[id], components, false);
      encoder.write_header(header, fab, components);
      expected = ArrayCapacity::Sum(expected, VolumePayload(boxes[id]));
      expected = ArrayCapacity::Sum(expected, header.view().size());
    }
    for (auto const& file : fs::directory_iterator(dir))
      if (file.path().filename().string().starts_with("Cell_D_"))
        written = ArrayCapacity::Sum(written, file.file_size());
    if (expected > ArrayCapacity::limit || written != expected)
      throw std::runtime_error("Incomplete Plotfile data " + dir.string());
  }
}
} // namespace

void WriteGridPlotfile(std::string const& path,
                       std::span<VolumeLevel const> levels,
                       VolumeSamples const& sample, std::size_t max_bytes) {
  if (levels.empty() || levels.size() > detail::max_clock_levels)
    throw std::runtime_error("Invalid Plotfile level count");
  auto const comm = pd::Communicator();
  int const step = levels.front().step;
  std::size_t bytes = 0, minmax_bytes = 0;
  amrex::Vector<amrex::MultiFab> fields;
  amrex::Vector<amrex::MultiFab const*> data;
  amrex::Vector<amrex::Geometry> geometry;
  amrex::Vector<int> steps;
  amrex::Vector<amrex::IntVect> ratios;
  amrex::Vector<std::string> variables;
  detail::CollectiveCallback(comm, "Plotfile preflight", step, [&] {
    if (amrex::AsyncOut::UseAsyncOut() ||
        amrex::FArrayBox::getFormat() != amrex::FABio::FAB_NATIVE)
      throw std::runtime_error("Plotfile requires synchronous native FP64 I/O");
    bytes = detail::StagingBytes(levels, pd::MyProc(), true);
    for (auto const& grid : levels) {
      minmax_bytes =
          std::max(minmax_bytes,
                   ArrayCapacity::Bytes(grid.boxes.size(),
                                        2 * components * sizeof(amrex::Real)));
      geometry.push_back(grid.geometry);
      steps.push_back(grid.step);
    }
    if (bytes > ArrayCapacity::limit || bytes > max_bytes)
      throw std::runtime_error(
          "Plotfile staging budget exceeded: " + std::to_string(bytes) + " > " +
          std::to_string(max_bytes));
    fields.resize(levels.size());
    data = amrex::GetVecOfConstPtrs(fields);
    variables.assign(names.begin(), names.end());
    ratios.assign(levels.size() - 1, amrex::IntVect(2));
  });
  detail::CollectiveCallback(comm, "Plotfile staging", step, [&] {
    try {
      for (int lev = 0; lev < int(levels.size()); ++lev) {
        auto const& grid = levels[lev];
        fields[lev].define(grid.boxes, grid.mapping, components, 0,
                           amrex::MFInfo().SetArena(amrex::The_Cpu_Arena()));
      }
    } catch (...) {
      // AMReX teams can still be inside a shared window allocation.
      if (pd::TeamSize() > 1)
        amrex::Abort("Plotfile team allocation failed on rank " +
                     std::to_string(pd::MyProc()));
      throw;
    }
    for (auto const& field : fields)
      if (field.nGrowVect() != amrex::IntVect(0) ||
          !field.arena()->isHostAccessible())
        throw std::runtime_error("Invalid Plotfile staging arena or ghosts");

    detail::PackVolume(
        levels, sample, pd::MyProc(),
        [&](int lev, int id) { return fields[lev][id].dataPtr(); },
        [](std::size_t) {});
    // The AMReX directory builder otherwise renames an existing output.
    if (pd::IOProcessor() && fs::exists(fs::symlink_status(path)))
      throw std::runtime_error("Plotfile destination exists: " + path);
  });

  amrex::AllPrint() << "LBM_PLOTFILE rank=" << pd::MyProc()
                    << " staging_bytes=" << bytes
                    << " max_staging_bytes=" << max_bytes
                    << " level_minmax_payload_bytes=" << minmax_bytes << '\n';
  try {
    PlotOptions options;
    amrex::WriteMultiLevelPlotfile(path, int(levels.size()), data, variables,
                                   geometry, levels.front().time, steps,
                                   ratios);
  } catch (...) {
    // A peer can still be inside AMReX file scheduling. Never vote here.
    amrex::Abort("Plotfile write failed on rank " +
                 std::to_string(pd::MyProc()) + " " + path);
  }
  fields.clear();
  pd::Barrier();
  detail::CollectiveCallback(comm, "Plotfile verification", step, [&] {
    if (pd::IOProcessor())
      CheckFiles(path, levels);
  });
}
} // namespace lbm3d
