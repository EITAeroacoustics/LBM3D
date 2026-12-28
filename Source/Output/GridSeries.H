#ifndef LBM3D_GRID_SERIES_H_
#define LBM3D_GRID_SERIES_H_

#include "VolumeFormat.H"
#include "VolumeTiles.H"
#include <ArrayCapacity.H>
#include <CollectiveCallback.H>
#include <StagedTextFile.H>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <memory>
#include <stdexcept>

namespace lbm3d {

// One exclusively owned directory per segment, including a final snapshot.
// A reader must see Complete. A failed segment retains its private index
// for diagnosis and cannot overwrite an existing output on a retry.
class GridSeries {
  std::unique_ptr<StagedTextFile> index;
  int last = -1;

public:
  template <class Visit>
  void Write(VolumeRequest const& request, std::span<VolumeLevel const> levels,
             Visit const& visit) {
    namespace pd = amrex::ParallelDescriptor;
    namespace fs = std::filesystem;
    int const step = levels.front().step;
    AMREX_ALWAYS_ASSERT(step > last);
    std::string path;
    VolumeSamples sample;
    detail::CollectiveCallback(
        pd::Communicator(), "volume directory", step, [&] {
          sample = visit;
          auto const root = request.Directory();
          path = root + "/Step_" + std::to_string(step);
          if (!pd::IOProcessor())
            return;
          if (!index) {
            index = std::make_unique<StagedTextFile>();
            if (!fs::create_directory(root) ||
                !index->Create(root + "/Complete.tmp"))
              throw std::runtime_error("Cannot reserve volume directory " +
                                       root);
            index->Stream()
                << "EXAFLOW_VOLUME_2 "
                << (request.format == VolumeFormat::Plotfile ? "plotfile"
                                                             : "cgns")
                << '\n'
                << std::setprecision(std::numeric_limits<double>::max_digits10);
          }
          if (index->FlushAndCheck() < 0 ||
              fs::exists(fs::symlink_status(path)) ||
              (request.format == VolumeFormat::Cgns &&
               !fs::create_directory(path)))
            throw std::runtime_error("Cannot reserve volume frame " + path);
        });
    if (request.format == VolumeFormat::Plotfile)
      WriteGridPlotfile(path, levels, sample, request.MaxBytes());
#if LBM_ENABLE_CGNS
    else if (request.format == VolumeFormat::Cgns)
      WriteGridCgns(path, levels, sample, request.MaxBytes());
#endif
    else
      throw std::logic_error("Unsupported volume writer");

    detail::CollectiveCallback(pd::Communicator(), "volume frame", step, [&] {
      if (!pd::IOProcessor())
        return;
      index->Stream() << step << ' ' << levels.front().time << ' '
                      << levels.size() << ' ' << pd::NProcs() << '\n';
      if (index->FlushAndCheck() < 0)
        throw std::runtime_error("Cannot register volume frame " + path);
    });
    last = step;
  }

  void Publish(VolumeRequest const& request) {
    namespace pd = amrex::ParallelDescriptor;
    detail::CollectiveCallback(
        pd::Communicator(), "volume publication", last, [&] {
          if (pd::IOProcessor() &&
              (!index || !index->Finish(request.Directory() + "/Complete")))
            throw std::runtime_error("Cannot publish volume " + request.prefix);
        });
  }
};
} // namespace lbm3d
#endif
