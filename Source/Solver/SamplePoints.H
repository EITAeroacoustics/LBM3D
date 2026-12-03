#ifndef LBM3D_SAMPLE_POINTS_H_
#define LBM3D_SAMPLE_POINTS_H_

#include <string>
#include <vector>

namespace lbm3d {

class LBM3D;

// Input CSV: x,y,z header and one physical coordinate per row. Sample the
// finest valid level at each point. The output records the containing cell's
// center and macroscopic state, not an interpolated value at the request.
void WriteSamplePoints(std::vector<LBM3D const*> const& levels,
                       std::string const& input_path,
                       std::string const& output_path);

} // namespace lbm3d

#endif
