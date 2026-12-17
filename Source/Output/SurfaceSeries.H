#ifndef LBM3D_SURFACE_SERIES_H_
#define LBM3D_SURFACE_SERIES_H_
#include <SurfaceData.H>
#include <memory>
#include <functional>
namespace lbm3d::surface {
using SaveRecord = std::function<void(std::string)>;
std::unique_ptr<Receiver> MakeSeries(std::string path, SamplingWindow window,
                                     double dt, std::vector<QuadSurface> boxes,
                                     int start, bool restart,
                                     std::string const& record,
                                     SaveRecord save);
} // namespace lbm3d::surface
#endif
