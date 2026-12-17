#include "Resources.H"
#include <climits>
#include <iomanip>
#include <iostream>
#include <sys/statvfs.h>

namespace eit {
namespace {
Bytes Add(Bytes a, Bytes b) {
  Require(b <= UINT64_MAX - a, "postprocessing byte count overflow");
  return a + b;
}
Bytes Product(Bytes a, Bytes b) {
  Require(!b || a <= UINT64_MAX / b, "postprocessing byte count overflow");
  return a * b;
}
Bytes GeometryBytes(Bytes panels, Bytes links) {
  // Geometry phase includes previous mesh, sparse IDs, vertex coordinates,
  // edge bins and received edges. Variable hash skew is an estimate.
  Bytes geometry = Add(Product(256, panels), Product(128, links));
  if (ranks > 1)
    geometry = Add(geometry,
                   Add(Product(128, ranks),
                       std::min<Bytes>(16 * 1024 * 1024, Product(32, links))));
  return geometry;
}
Bytes FixedBytes(Job const& job) {
  Bytes bytes = Add(Product(sizeof(Index), job.bins.capacity()),
                    Product(sizeof(Point), job.observers.capacity()));
  bytes = Add(bytes, Product(sizeof(std::string), job.observer_ids.capacity()));
  bytes = Add(bytes, Product(sizeof(int), job.observer_lines.capacity()));
  if (!job.verify)
    bytes = Add(bytes, Product(job.observers.size(),
                               sizeof(Receiver) + 2 * sizeof(double)));
  for (auto const& id : job.observer_ids)
    bytes = Add(bytes, Product(job.verify ? 1 : 2, id.capacity() + 1));
  return bytes;
}
double Dot(Point const& a, Point const& b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
} // namespace

void CheckGeometryBudget(std::string const& name, Job const& job, Bytes panels,
                         Bytes links) {
  auto limit = job.limit;
  if (!limit)
    return;
  Bytes estimate = Add(FixedBytes(job), GeometryBytes(panels, links));
  Require(estimate <= limit,
          "surface=" + name +
              " geometry_estimate_bytes=" + std::to_string(estimate) +
              " exceeds resources.max_memory_mib_per_rank limit_bytes=" +
              std::to_string(limit) +
              ", increase MPI ranks or the memory budget");
}

std::string Location(std::string const& name, std::size_t index,
                     Job const& job) {
  auto const& point = job.observers[index];
  std::ostringstream out;
  out << "surface=" << name << " observer=" << index
      << " id=" << job.observer_ids[index]
      << " csv=" << job.observer_file.string() << ":"
      << job.observer_lines[index] << " position=(" << std::setprecision(17)
      << point[0] << "," << point[1] << "," << point[2] << ")";
  return out.str();
}

// Signed solid angle of the oriented centroid fan. Normalizing the rays
// keeps the atan2 arguments bounded. Reject ambiguous on-triangle limits.
void Winding::Add(Point const& eye, double const* a, double const* b,
                  double const* c) {
  auto direction = [&](double const* vertex) {
    Point ray{};
    for (int d = 0; d < 3; ++d)
      ray[d] = vertex[d] - eye[d];
    double length = std::hypot(ray[0], ray[1], ray[2]);
    if (!(length > 0 && std::isfinite(length))) {
      boundary = 1;
      return Point{};
    }
    for (auto& x : ray)
      x /= length;
    return ray;
  };
  auto u = direction(a), v = direction(b), w = direction(c);
  Point cross{v[1] * w[2] - v[2] * w[1], v[2] * w[0] - v[0] * w[2],
              v[0] * w[1] - v[1] * w[0]};
  double numerator = Dot(u, cross),
         denominator = 1 + Dot(u, v) + Dot(v, w) + Dot(w, u);
  constexpr double tolerance = 128 * std::numeric_limits<double>::epsilon();
  if (std::abs(numerator) <= tolerance && denominator <= tolerance)
    boundary = 1;
  angle += 2 * std::atan2(numerator, denominator);
}

void CheckWinding(std::string const& name, Job const& job,
                  std::vector<Winding> const& winding) {
  auto const& points = job.observers;
  Require(points.size() <= INT_MAX / 2, "too many observers");
  std::vector<double> sums;
  for (auto const& item : winding) {
    sums.push_back(item.angle);
    sums.push_back(item.boundary);
  }
  Require(MPI_Allreduce(MPI_IN_PLACE, sums.data(), sums.size(), MPI_DOUBLE,
                        MPI_SUM, MPI_COMM_WORLD) == MPI_SUCCESS,
          "observer winding reduction");
  for (std::size_t i = 0; i < points.size(); ++i) {
    double turns = std::abs(sums[2 * i]) / (4 * std::acos(-1.));
    if (sums[2 * i + 1] || !(turns < 1.e-7))
      throw std::runtime_error(Location(name, i, job) +
                               (sums[2 * i + 1]
                                    ? " on surface or numerically ambiguous"
                                : turns > .5 ? " inside surface"
                                             : " unresolved winding") +
                               ", move observer outside the closed surface");
  }
}

void Budget::Surface(std::string const& name, Job const& job, Index panels,
                     Index links, Index batch, Index width, Index frames,
                     std::vector<Receiver> const& receivers, bool repeated) {
  bool spectral = !job.bins.empty();
  Bytes buffers = 0, output = 0;
  for (auto const& receiver : receivers) {
    Bytes spread =
        spectral ? 0 : receiver.first - Difference(job.scheme).before;
    buffers = Add(buffers, spectral ? Product(32, job.bins.size())
                                    : Product(16, batch + width + spread + 1));
    output =
        Add(output, spectral ? Product(64, job.bins.size())
                             : Product(32, receiver.last - receiver.first));
  }
  payload = Add(payload, output);
  allowance = Add(allowance, Add(4096, Product(16384, receivers.size())));
  // Surfaces are processed serially. Sum concurrently live arrays locally,
  // then take the rank maximum, not the sum of independent rank maxima.
  Bytes samples = Product(Product(32, panels), batch + width);
  // Per panel: spectral Ray (80 B) or Radiation (88 B) using the in-place
  // source history. Only one observer is active.
  Bytes radiation = spectral ? Add(Product(80, panels), Product(16, batch))
                             : Product(88, panels);
  Bytes reduction =
      spectral ? Product(40, job.bins.size()) : Product(24, batch);
  Bytes fixed = FixedBytes(job);
  Bytes geometry = GeometryBytes(panels, links);
  Bytes mesh = Product(64, panels);
  Bytes axis = Product(AxisRows(frames), sizeof(double) + sizeof(Index));
  // The axis slab coexists with the previous batch capacity, including
  // history, but is released before the new batch grows or integrates.
  Bytes read = Add(mesh, Add(samples, std::max(samples, axis)));
  Bytes integrate =
      job.verify ? 0 : Add(mesh, Add(samples, std::max(radiation, reduction)));
  Bytes rebind = Add(geometry, Product(64 * width, panels));
  // A stationary segment can reuse exp(-i omega delay) across batches.
  // Cap this optional working set per rank, including when no limit was set.
  // It lives through reads, never through geometry loading or repartition.
  Bytes active = Add(Add(fixed, buffers), std::max(read, integrate));
  Bytes cache = 0;
  auto& count = cached_receivers[name];
  count = 0;
  if (spectral && repeated && !job.verify && panels) {
    constexpr Bytes cache_cap = 16 * 1024 * 1024;
    Bytes room =
        job.limit ? std::min(cache_cap, job.limit - std::min(active, job.limit))
                  : cache_cap;
    Bytes per_panel = Product(sizeof(std::complex<double>), job.bins.size());
    if (Bytes(panels) <= room / per_panel) {
      Bytes stride = Product(per_panel, panels);
      count = std::min<Bytes>(receivers.size(), room / stride);
      cache = Product(count, stride);
    }
  }
  Bytes work = std::max(Add(active, cache), Add(Add(fixed, buffers), rebind));
  Bytes local = std::max(job.csv_peak, work);
  Bytes values[] = {local, samples, geometry, cache};
  Require(MPI_Allreduce(MPI_IN_PLACE, values, 4, MPI_UINT64_T, MPI_MAX,
                        MPI_COMM_WORLD) == MPI_SUCCESS,
          "memory budget reduction");
  peak = std::max(peak, values[0]);
  if (!rank)
    std::cout << "EITFWH_MEMORY surface=" << name
              << " peak_rank_bytes=" << values[0]
              << " sample_bytes=" << values[1]
              << " geometry_estimate_bytes=" << values[2]
              << " receiver_bytes=" << buffers << " output_bytes=" << output
              << " axis_bytes=" << axis << " csv_peak_bytes=" << job.csv_peak
              << " phase_cache_bytes=" << values[3] << " status=estimate\n";
  Require(!job.limit || values[0] <= job.limit,
          "surface=" + name +
              " estimated peak_rank_bytes=" + std::to_string(values[0]) +
              " exceeds resources.max_memory_mib_per_rank limit_bytes=" +
              std::to_string(job.limit) +
              (job.verify ? ", reduce input.batch_frames or increase the "
                            "verification budget"
                          : ", reduce input.batch_frames, observers or bins"));
}

void Budget::CheckOutput(fs::path const& target) const {
  auto parent = fs::canonical(fs::absolute(target).parent_path());
  Bytes required = Add(payload, allowance);
  Bytes storage[2] = {};
  if (!rank) {
    struct statvfs info{};
    if (!statvfs(parent.c_str(), &info) && info.f_frsize &&
        info.f_bavail != static_cast<fsblkcnt_t>(-1)) {
      storage[0] = 1;
      storage[1] = info.f_bavail > UINT64_MAX / info.f_frsize
                       ? UINT64_MAX
                       : info.f_bavail * info.f_frsize;
    }
    std::cout << "EITFWH_STORAGE parent=" << parent
              << " payload_bytes=" << payload
              << " metadata_allowance=" << allowance
              << " required_bytes=" << required << " available_bytes="
              << (storage[0] ? std::to_string(storage[1]) : "unknown")
              << " peak_rank_bytes=" << peak << " quota=unknown status="
              << (!storage[0]             ? "unknown"
                  : storage[1] < required ? "insufficient"
                                          : "estimate")
              << std::endl;
  }
  Require(MPI_Bcast(storage, 2, MPI_UINT64_T, 0, MPI_COMM_WORLD) == MPI_SUCCESS,
          "storage check broadcast");
  if (storage[0] && storage[1] < required)
    throw std::runtime_error(
        "output.file=" + target.string() +
        " insufficient disk space deficit_bytes=" +
        std::to_string(required - storage[1]) +
        ", change output directory or reduce receivers/bins");
}
} // namespace eit
