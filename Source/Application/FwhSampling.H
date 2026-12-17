#ifndef LBM3D_FWH_SAMPLING_H_
#define LBM3D_FWH_SAMPLING_H_
#include <FwhInput.H>
#include <FwhPackage.H>
#include <functional>
#include <memory>
#include <vector>

namespace lbm3d {
class LBM3D;
class Checkpoint;
class OutputMask;
namespace fwh {
struct Clock {
  std::int64_t start, end, interval;
  bool Due(std::int64_t step) const {
    return step >= start && step <= end && (step - start) % interval == 0;
  }
};
Clock MakeClock(input::FwhGroup const&, int level, double dt);
struct Surface {
  std::string name;
  std::int64_t first, global_count;
  std::vector<case_io::FwhPoint> points;
  case_io::FwhMesh mesh;
};
struct Group {
  std::string name;
  int level;
  Clock clock;
  std::vector<Surface> surfaces;
  std::int64_t rounds = 1, row_limit = INT64_MAX;
};
struct Macro {
  double rho, ux, uy, uz;
};
// Borrowed device storage. The receiver must consume it on the current
// AMReX stream before returning. A rank with zero rows also receives every
// round, including empty ones.
using Receiver =
    std::function<void(Group const&, LBM3D const&, Macro const*, std::size_t)>;
struct Request {
  std::vector<input::FwhGroup> groups;
  Receiver receive;
  // Configure bounded result slots before upload. Publish geometry only
  // after all plans, including remote fluid support, have been validated.
  std::function<void(std::vector<Group*> const&)> configure, ready;
  std::function<void(Checkpoint&)> bind_checkpoint;
  // In-memory receivers may inspect stencils. Archive writers consume them
  // only through ready(), after device upload and before the first frame.
  bool retain_points = true;
};

struct Statistics {
  std::int64_t rows = 0, links = 0, sources = 0, send = 0, receive = 0,
               local_rows = 0, device_bytes = 0, pinned_bytes = 0,
               send_peers = 0, receive_peers = 0, released_bytes = 0;
};
struct LevelPlan;
class Sampling {
public:
  Sampling(std::string const& directory, LoadedCasePackage const&,
           std::vector<amrex::DistributionMapping> const&, OutputMask const&,
           Request const&);
  ~Sampling();
  // InitData may have restored a checkpoint. Only a fresh absolute zero
  // receives an initial event. No synthetic frame at shutdown.
  void Initialize(std::vector<LBM3D const*> const&, bool restarting);
  void Complete(int level, LBM3D const&);
  void Report() const;
  Statistics Stats(int level) const;

private:
  std::vector<std::unique_ptr<LevelPlan>> m_levels;
  Receiver m_receive;
};
} // namespace fwh
} // namespace lbm3d
#endif
