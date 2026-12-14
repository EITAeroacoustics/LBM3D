#ifndef LBM3D_SAMPLE_POINTS_H_
#define LBM3D_SAMPLE_POINTS_H_

#include <string>
#include <vector>

namespace amrex {
class Geometry;
} // namespace amrex

namespace lbm3d {

class LBM3D;
class OutputMask;

// Root rank streams and validates the CSV before a long run starts.
void ValidateSamplePointsInput(std::string const& input_path,
                               amrex::Geometry const& geometry);

// Input CSV: x,y,z header and one physical coordinate per row. Sample the
// finest valid level at each point. The output records the containing cell's
// center and macroscopic state, not an interpolated value at the request.
// Requests are processed in bounded batches while preserving CSV order.
void WriteSamplePoints(std::vector<LBM3D const*> const& levels,
                       std::string const& input_path,
                       std::string const& output_path, OutputMask& mask);

} // namespace lbm3d

#endif
