#ifndef LBM3D_SURFACE_SERIES_H_
#define LBM3D_SURFACE_SERIES_H_
#include <SurfaceData.H>
#include <memory>
#include <string>
#include <vector>
#include <functional>
namespace lbm3d::surface {
using SaveRecord = std::function<void(std::string)>;
std::unique_ptr<Receiver> MakeSeries(std::string path, SamplingWindow window,
                                     double dt, std::vector<QuadSurface> boxes,
                                     int start, bool restart,
                                     std::string const& record, SaveRecord save,
                                     bool report_storage = false,
                                     int overlap_until = 0);
} // namespace lbm3d::surface
#endif
