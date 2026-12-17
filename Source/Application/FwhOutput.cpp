#include "FwhStorage.H"
#include <sys/stat.h>
#include "FwhOutput.H"
#include "../CaseIO/FwhIntegrity.H"
#include "FwhSeries.H"
#include <FixedHierarchyDriver.H>
#include <SolverParameters.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <AMReX_ParmParse.H>
#include <algorithm>
#include <cmath>
#include <climits>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <fcntl.h>
#include <unistd.h>

namespace lbm3d::fwh {
namespace mpi = amrex::ParallelDescriptor;
namespace fs = std::filesystem;
namespace {
void Require(bool ok, std::string const& reason) {
  if (!ok)
    amrex::Abort("FW-H: " + reason);
}
Count Sum(Count a, Count b) {
  Require(a >= 0 && b >= 0 && b <= INT64_MAX - a, "storage budget overflow");
  return a + b;
}
Count Ceil(Count n, Count d) { return n / d + (n % d != 0); }
Count Product(Count a, Count b) {
  Require(!a || b <= INT64_MAX / a, "output size overflow");
  return a * b;
}
// Tuning targets, not storage or machine limits. A single frame can exceed
// either target. Only an explicitly supplied per-rank budget is binding.
constexpr Count default_buffer_bytes = Count(64) << 20;
constexpr Count volume_bytes = Count(1) << 30;
constexpr Count max_volume_frames = 65536;
constexpr Count max_auto_batch = 32;

struct BufferPlan {
  Count local_rows, cap;
  bool automatic;
};

// Budget the actual co-resident groups on this rank, not a sum of group
// maxima from different ranks. Give automatic groups the same frame count
// until a group saturates. All ranks must agree on collective write times.
Count PlanBatches(std::vector<BufferPlan> const& plans, Count budget,
                  bool strict) {
  auto required = [&](Count frames) {
    Count rows = 0;
    for (auto const& plan : plans) {
      auto n = plan.automatic ? std::min(frames, plan.cap) : plan.cap;
      rows = Sum(rows, Product(plan.local_rows, n));
    }
    return Product(rows, sizeof(Macro));
  };
  Count low = 1, high = max_auto_batch;
  while (low < high) {
    auto mid = (low + high + 1) / 2;
    if (required(mid) <= budget)
      low = mid;
    else
      high = mid - 1;
  }
  // Combine the strict minimum and the smallest feasible batch in one
  // reduction. This is done once during planning, never in the sample loop.
  Count bounds[] = {required(1), -low};
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, bounds, 2, MPI_INT64_T, MPI_MAX,
                               mpi::Communicator()));
  Require(!strict || bounds[0] <= budget,
          "fwh.max_buffer_mib_per_rank insufficient: minimum_bytes=" +
              std::to_string(bounds[0]) +
              " limit_bytes=" + std::to_string(budget) +
              "; reduce explicit batch_frames, increase budget or redistribute "
              "rows");
  return -bounds[1];
}

// Count partial end intervals explicitly. Every interior checkpoint window
// has either floor(period/N) frames or one more, independent of phase.
Count Parts(Count count, Count start, Count period, Count interval,
            Count limit) {
  if (!period || count <= 1)
    return Ceil(count, limit);
  auto last = start + (count - 1) * interval;
  if (last == 0)
    return 1;
  auto first_boundary = std::max<Count>(1, Ceil(start, period)) * period;
  if (last <= first_boundary)
    return Ceil(count, limit);
  auto full = (last - 1) / period - first_boundary / period;
  auto head = (first_boundary - start) / interval + 1;
  auto tail = Ceil(last - first_boundary - full * period, interval);
  auto small = period / interval,
       large_count = count - head - tail - full * small;
  return Ceil(head, limit) + Ceil(tail, limit) +
         (full - large_count) * Ceil(small, limit) +
         large_count * Ceil(small + 1, limit);
}
std::string Hex(std::uint64_t hash) {
  std::ostringstream out;
  out << std::hex << std::setfill('0') << std::setw(16) << hash;
  return out.str();
}
struct Digest {
  std::uint64_t value = 14695981039346656037ULL;
  void Add(std::uint64_t key) { value = (value ^ key) * 1099511628211ULL; }
  void Text(std::string const& text) {
    Add(text.size());
    for (unsigned char c : text)
      Add(c);
  }
};
void Layout(Series& s, Group const& group) {
  Digest geometry;
  geometry.Text("V2-centroid-rho-ux-uy-uz");
  geometry.Text(group.name);
  geometry.Add(group.level);
  using Pair = std::array<Count, 2>;
  std::vector<Pair> sizes, starts, totals;
  for (auto const& face : group.surfaces) {
    geometry.Text(face.name);
    geometry.Text(face.mesh.identity);
    sizes.push_back(
        {Count(face.points.size()), Count(face.mesh.connectivity.size())});
  }
  Require(sizes.size() <= INT_MAX / 2, "too many selected surfaces");
  starts.resize(sizes.size());
  totals.resize(sizes.size());
  static_assert(sizeof(Pair) == 2 * sizeof(Count));
  int n = 2 * sizes.size();
  BL_MPI_REQUIRE(MPI_Exscan(sizes.data(), starts.data(), n, MPI_INT64_T,
                            MPI_SUM, mpi::Communicator()));
  BL_MPI_REQUIRE(MPI_Allreduce(sizes.data(), totals.data(), n, MPI_INT64_T,
                               MPI_SUM, mpi::Communicator()));
  if (!mpi::MyProc())
    std::fill(starts.begin(), starts.end(), Pair{});
  std::uint64_t digest = 0;
  for (std::size_t j = 0; j < sizes.size(); ++j) {
    auto const& face = group.surfaces[j];
    auto const& mesh = face.mesh;
    auto [first, link] = starts[j];
    Require(face.first == s.rows && totals[j][0] == face.global_count &&
                Sum(first, sizes[j][0]) <= face.global_count &&
                Sum(link, sizes[j][1]) <= totals[j][1],
            "invalid file spans");
    s.spans.push_back({Sum(s.rows, first), sizes[j][0], link, totals[j][1]});
    s.rows = Sum(s.rows, face.global_count);
    Require(s.rows <= (Count(1) << 53), "archive row count out of range");
    s.local = Sum(s.local, sizes[j][0]);
    for (std::size_t i = 0; i < face.points.size(); ++i) {
      Digest row;
      row.Add(j);
      row.Add(first + i);
      row.Add(face.points[i].id);
      row.Add(link + mesh.offsets[i]);
      Count end =
          i + 1 < face.points.size() ? mesh.offsets[i + 1] : sizes[j][1];
      for (Count k = mesh.offsets[i]; k < end; ++k)
        row.Add(mesh.connectivity[k]);
      digest ^= row.value;
    }
    for (std::size_t i = 0; i < mesh.vertex_ids.size(); ++i) {
      Digest row;
      row.Add(j);
      row.Add(mesh.vertex_begin + i);
      row.Add(mesh.vertex_ids[i]);
      row.Add(UINT64_MAX);
      digest ^= row.value;
    }
  }
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, &digest, 1, MPI_UINT64_T, MPI_BXOR,
                               mpi::Communicator()));
  s.geometry = "g1-" + Hex(geometry.value);
  geometry.Add(digest);
  s.layout = "l1-" + Hex(geometry.value);
  BL_MPI_REQUIRE(MPI_Allreduce(&s.local, &s.peak, 1, MPI_INT64_T, MPI_MAX,
                               mpi::Communicator()));
}
} // namespace
void RootAction(std::function<void()> const& action) {
  int success = 1;
  if (mpi::IOProcessor())
    try {
      action();
    } catch (std::exception const& error) {
      std::cerr << "FW-H publication failed: " << error.what() << std::endl;
      success = 0;
    }
  mpi::Bcast(&success, 1, mpi::IOProcessorNumber());
  Require(success, "publication failed, no complete segment");
}
void Publish(std::string const& path) {
  RootAction([&]() {
    fs::create_hard_link(path + ".partial", path);
    // The link is the commit point. A leftover temporary name is harmless.
    std::error_code error;
    fs::remove(path + ".partial", error);
    if (error)
      amrex::Print() << "FW-H: cannot remove " << path
                     << ".partial: " << error.message() << "\n";
  });
}
Output::Output(input::FwhOutput const& settings,
               LoadedCasePackage const& package,
               SolverParameters const& parameters, bool check,
               std::function<void(std::string const&)> report)
    : m_report(std::move(report)), m_requested(settings.groups),
      m_options(settings), m_dt(LevelGeometry(package, 0).CellSize(0)),
      m_check(check), m_explicit(settings.density.has_value()) {
  if (!m_options.density && m_options.restart_mode != "continue") {
    Require(HasOpenBoundary(package.boundary),
            "set fwh.reference_density and fwh.reference_velocity for closed "
            "or periodic boundaries");
    m_options.density = package.boundary.reference_density;
    for (int i = 0; i < 3; ++i)
      m_options.velocity[i] = package.boundary.reference_velocity[i];
  }
  if (m_options.restart_mode != "continue")
    ValidateReferences();
  int interval = 0;
  amrex::ParmParse("checkpoint").query("interval", interval);
  m_checkpoint = interval;
  if (amrex::ParmParse("checkpoint").query("prefix", m_prefix))
    CheckpointPayload(package, m_even, m_extra);
  auto limit =
      FixedHierarchyDriver::CheckedStepLimit(LevelCount(package), parameters);
  if (parameters.max_step)
    m_stop = *parameters.max_step;
  if (parameters.stop_time) {
    int lo = 0, hi = parameters.max_step.value_or(limit);
    if (hi * m_dt >= *parameters.stop_time) {
      while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (mid * m_dt < *parameters.stop_time)
          lo = mid + 1;
        else
          hi = mid;
      }
      m_stop = lo;
    }
  }
  m_request.groups = settings.groups;
  m_request.retain_points = false;
  m_request.configure = [this](auto const& groups) { Configure(groups); };
  m_request.ready = [this](auto const& groups) { Start(groups); };
  m_request.receive = [this](auto const& group, auto const& solver, auto data,
                             auto n) {
    m_series.at(group.name)->Receive(group, solver, data, n);
  };
  m_request.bind_checkpoint = [this](Checkpoint& checkpoint) {
    Bind(checkpoint);
  };
}
void Output::ValidateReferences() const {
  // Reject invalid acoustic references before creating an unreadable archive.
  auto const& velocity = m_options.velocity;
  double const speed = std::hypot(velocity[0], velocity[1], velocity[2]);
  double const sound = 1. / std::sqrt(3.);
  if (!(*m_options.density > 0 && std::isfinite(*m_options.density) &&
        speed < sound)) {
    std::ostringstream reason;
    reason << std::setprecision(17) << "invalid FW-H reference source="
           << (m_explicit                             ? "input"
               : m_options.restart_mode == "continue" ? "checkpoint"
                                                      : "boundary")
           << " reference_density=" << *m_options.density
           << " reference_velocity magnitude=" << speed
           << " requires positive finite density and speed < sound_speed="
           << sound;
    Require(false, reason.str());
  }
}
Output::~Output() = default;
void Output::Configure(std::vector<Group*> const& groups) {
  std::vector<BufferPlan> plans;
  for (auto* g : groups) {
    auto& ptr = m_series[g->name];
    ptr = std::make_unique<Series>();
    auto& s = *ptr;
    s.name = g->name;
    s.directory = (fs::path(m_options.directory) / s.name).string();
    s.level = g->level;
    s.clock = g->clock;
    s.dt = std::ldexp(m_dt, -s.level);
    Require(s.level >= 0 && s.level <= 30 &&
                s.clock.interval <= (Count(1) << 53),
            "unrepresentable archive clock " + s.name);
    Layout(s, *g);
    for (std::size_t j = 0; j < g->surfaces.size(); ++j) {
      auto const& face = g->surfaces[j];
      // Per panel: 109 bytes including the leading offset, plus one
      // terminal offset per surface and shared vertex/connectivity arrays.
      m_static = Sum(m_static, Sum(Product(face.global_count, 109), 8));
      m_static = Sum(m_static, Sum(Product(face.mesh.vertex_count, 32),
                                   Product(s.spans[j].links, 8)));
    }
    s.before_open = [this, name = s.name](Count frames) {
      if (!m_sealing)
        CheckStorage("volume/" + name, frames);
    };
    Require(s.rows > 0 && s.peak > 0, "empty FW-H group " + s.name);
    auto chunks = Ceil(s.rows, 32768);
    s.width = Ceil(s.rows, chunks);
    auto bytes = Product(Product(chunks, s.width), 32);
    Require(bytes <= INT64_MAX - 16, "frame size overflow");
    auto control =
        std::find_if(m_options.groups.begin(), m_options.groups.end(),
                     [&](auto const& item) { return item.name == s.name; });
    Require(control != m_options.groups.end(),
            "missing group controls for " + s.name);
    s.frame_bytes = bytes + 16;
    s.limit = control->frames_per_file;
    s.batch = control->batch_frames;
    s.auto_volume = !s.limit;
    if (s.auto_volume)
      s.limit =
          std::clamp<Count>(volume_bytes / s.frame_bytes, 1, max_volume_frames);
    Product(s.limit, s.frame_bytes);
  }
  Restore();
  for (auto* g : groups) {
    auto& s = *m_series.at(g->name);
    auto end = s.clock.end;
    if (m_stop >= 0)
      end = std::min(end, m_stop * (Count(1) << s.level));
    Count frames =
        end == INT64_MAX
            ? -1
            : (end < s.begin ? 0 : 1 + (end - s.begin) / s.clock.interval);
    s.planned = frames;
    Count cap = frames < 0 ? s.limit : std::min(s.limit, frames);
    // All groups seal at each checkpoint. Only the initial window can
    // include both zero and the first checkpoint.
    if (m_checkpoint) {
      auto period = m_checkpoint * (Count(1) << s.level);
      auto in_window = s.begin ? Ceil(period, s.clock.interval)
                               : 1 + period / s.clock.interval;
      cap = std::min(cap, in_window);
    }
    auto const max_transfer = INT_MAX / Count(sizeof(Macro)) / s.peak;
    cap = std::min(cap,
                   s.batch ? s.batch : std::min(max_transfer, max_auto_batch));
    Require((!frames || cap > 0) && cap <= max_transfer,
            "batch_frames exceeds transfer capacity for " + s.name +
                "; reduce batch_frames or redistribute rows");
    plans.push_back({s.local, cap, !s.batch});
  }
  auto const hard_limit = m_options.max_buffer_mib_per_rank;
  Count const budget =
      hard_limit ? *hard_limit * (Count(1) << 20) : default_buffer_bytes;
  auto const auto_batch = PlanBatches(plans, budget, hard_limit.has_value());
  m_files = 1; // Complete, published only after all series close
  Count reserved = 0, net = 0, estimated = 0;
  for (std::size_t i = 0; i < groups.size(); ++i) {
    auto& g = *groups[i];
    auto& s = *m_series.at(g.name);
    auto n = s.planned;
    auto const& plan = plans[i];
    s.resident = plan.automatic ? std::min(plan.cap, auto_batch) : plan.cap;
    if (plan.automatic)
      s.batch = s.resident;
    if (!n) {
      s.batch = 0;
      amrex::Print()
          << "FWH_WARNING group=" << s.name
          << " no new frames in this segment; inherited_frames=" << s.inherited
          << " next_step=" << s.begin << " base_level=" << s.level
          << " check start_l0_step, end_l0_step, interval and run stop\n";
    }
    s.capacity = Product(s.peak, s.resident);
    g.row_limit = s.peak;
    Count local = Product(s.local, s.resident);
    Require(local <= INT64_MAX / 32 - reserved, "combined batch overflow");
    reserved += local;
    auto bytes = Product(s.rows, 32);
    auto padded = s.frame_bytes;
    auto payload = Product(n < 0 ? 1000 : n, bytes);
    auto storage = Product(n < 0 ? 1000 : n, padded);
    Require(estimated <= INT64_MAX - storage, "combined group size overflow");
    estimated += storage;
    net = Sum(net, payload);
    if (m_check)
      amrex::AllPrint() << "FWH_LOCAL group=" << s.name
                        << " rank=" << mpi::MyProc() << " rows=" << s.local
                        << " buffer_bytes=" << local * sizeof(Macro) << "\n";
    auto period = m_checkpoint * (Count(1) << s.level);
    auto last = n > 0 ? s.begin + (n - 1) * s.clock.interval : -1;
    auto parts =
        n < 0 ? -1 : Parts(n, s.begin, period, s.clock.interval, s.limit);
    m_files = Sum(m_files, Sum(1, std::max<Count>(0, parts)));
    if (n < 0) {
      m_unknown = true;
      m_rate = Sum(m_rate, padded);
    } else
      m_planned = Sum(m_planned, storage);
    amrex::Print() << std::setprecision(17) << "FWH_GROUP name=" << s.name
                   << " level=" << s.level << " base_level=" << s.level
                   << " interval_steps=" << s.clock.interval << " dt=" << s.dt
                   << " interval=" << s.dt * s.clock.interval
                   << " nyquist=" << .5 / (s.dt * s.clock.interval)
                   << " first=" << (n ? s.begin : -1) << " last=" << last
                   << " frames=" << n << " rows=" << s.rows
                   << " peak_rows=" << s.peak << " peak_over_mean="
                   << double(s.peak) * mpi::NProcs() / s.rows
                   << " buffer_rows=" << s.capacity << " batch=" << s.batch
                   << " batch_source=" << (plan.automatic ? "auto" : "input")
                   << " resident_frames=" << s.resident
                   << " volume_source=" << (s.auto_volume ? "auto" : "input")
                   << " stored_frame_bytes=" << s.frame_bytes
                   << " rounds=" << g.rounds << " chunk_rows=" << s.width
                   << " frames_per_file=" << s.limit << " parts=" << parts
                   << " parts_without_checkpoint="
                   << (n < 0 ? -1 : Ceil(n, s.limit))
                   << " frame_bytes=" << bytes
                   << " chunk_padding=" << padded - 16 - bytes
                   << " estimated_bytes=" << storage
                   << " estimate_basis=" << (n < 0 ? "1000_frames" : "planned")
                   << "\n";
  }

  Count peak = 0;
  BL_MPI_REQUIRE(MPI_Allreduce(&reserved, &peak, 1, MPI_INT64_T, MPI_MAX,
                               mpi::Communicator()));
  amrex::Print() << "FWH_BUFFER max_bytes=" << peak * sizeof(Macro)

                 << " budget_bytes=" << budget
                 << " budget_mode=" << (hard_limit ? "limit" : "target")
                 << " above_target="
                 << (peak * sizeof(Macro) > static_cast<std::uint64_t>(budget))
                 << " payload_bytes=" << net << " estimated_bytes=" << estimated
                 << " estimate_basis="
                 << (m_stop < 0 ? "1000_frames_per_group" : "planned")
                 << " reference_source="
                 << (m_explicit                             ? "input"
                     : m_options.restart_mode == "continue" ? "checkpoint"
                                                            : "boundary")
                 << " reference_density=" << std::setprecision(17)
                 << *m_options.density
                 << " reference_velocity=" << m_options.velocity[0] << ","
                 << m_options.velocity[1] << "," << m_options.velocity[2]
                 << "\n";
  if (m_report && mpi::IOProcessor()) {
    bool const continuing = m_options.restart_mode == "continue";
    std::ostringstream summary;
    summary << std::setprecision(17) << "# FWH_EFFECTIVE mode="
            << (m_restart < 0 ? "initial" : m_options.restart_mode)
            << " restart_l0_step=" << m_restart
            << " output=" << std::quoted(m_options.directory)
            << " density=" << *m_options.density
            << " velocity=" << m_options.velocity[0] << ","
            << m_options.velocity[1] << "," << m_options.velocity[2]
            << " reference_source="
            << (m_explicit   ? "input"
                : continuing ? "checkpoint"
                             : "boundary")
            << " budget_bytes=" << budget
            << " budget_source=" << (hard_limit ? "input" : "default")
            << " budget_mode=" << (hard_limit ? "limit" : "target")
            << " peak_buffer_bytes=" << peak * sizeof(Macro);
    for (auto const& spec : m_options.groups) {
      auto const& series = *m_series.at(spec.name);
      auto requested = std::find_if(
          m_requested.begin(), m_requested.end(),
          [&](auto const& item) { return item.name == spec.name; });
      auto given = requested != m_requested.end();
      auto fallback = continuing ? "checkpoint" : "default";
      summary << "\n# FWH_EFFECTIVE_GROUP group=" << spec.name << " surfaces=";
      for (std::size_t i = 0; i < spec.surfaces.size(); ++i)
        summary << (i ? "," : "") << spec.surfaces[i];
      summary << " surfaces_source="
              << (given && !requested->surfaces.empty() ? "input" : fallback)
              << " base_level=" << series.level << " level_source=package"
              << " geometry_id=" << series.geometry
              << " layout_id=" << series.layout
              << " start_l0_step=" << spec.start_l0_step << " start_source="
              << (given && !requested->default_start &&
                          requested->start_l0_step >= 0
                      ? "input"
                      : fallback)
              << " end_l0_step="
              << (spec.end_l0_step ? std::to_string(*spec.end_l0_step)
                                   : "unbounded")
              << " end_source="
              << (given && requested->end_l0_step ? "input" : fallback)
              << " interval=" << spec.interval_steps << " interval_source="
              << (given && requested->interval_steps ? "input" : fallback)
              << " sample_dt=" << series.dt * series.clock.interval
              << " sequence_first_step=" << series.sequence
              << " next_step=" << series.begin
              << " planned_frames=" << series.planned
              << " inherited_frames=" << series.inherited
              << " batch_frames=" << series.batch
              << " batch_source=" << (spec.batch_frames ? "input" : "auto")
              << " resident_frames=" << series.resident
              << " frames_per_file=" << series.limit
              << " volume_source=" << (spec.frames_per_file ? "input" : "auto");
    }
    m_report(summary.str());
  }
  m_requested.clear();
}
// Only the I/O rank queries the shared filesystem. A hard-link publish
// changes the name, not the data allocation. Quotas and metadata remain
// estimates; reject only a definite payload deficit.
void Output::CheckStorage(std::string const& stage, Count step) {
  bool startup = stage == "startup";
  bool checkpoint = stage == "checkpoint";
  RootAction([&] {
    Count science = startup ? Sum(m_static, m_planned) : 0;
    Count files = startup ? m_files : 1;
    std::string names;
    for (auto const& [name, ptr] : m_series) {
      auto const& s = *ptr;
      if (!names.empty())
        names += ",";
      names += name;
      if (startup)
        continue;
      // Include unflushed groups and the time axes of all open volumes.
      Count pending = s.buffered;
      if (!checkpoint && stage == "volume/" + name) {
        pending = std::max(pending, step);
        // During a full batch total excludes the current sample; during
        // a tail flush it includes it. Derive the index from the clock.
        Count prior = (s.first - s.begin) / s.clock.interval;
        Count remaining =
            s.planned < 0 ? s.limit : std::min(s.limit, s.planned - prior);
        if (m_checkpoint) {
          Count period = m_checkpoint * (Count(1) << s.level);
          Count distance =
              s.first ? (period - s.first % period) % period : period;
          remaining = std::min(remaining, 1 + distance / s.clock.interval);
        }
        // With no known stop the next scheduled batch is the firm minimum.
        if (s.planned >= 0)
          pending = std::max(pending, remaining);
      }
      science = Sum(science, Sum(Product(pending, s.frame_bytes),
                                 Product(s.written, 16)));
    }
    Count snapshots = 0, odd = 0;
    if (!m_prefix.empty() && stage != "finish") {
      snapshots = 1;
      odd = checkpoint ? (step & 1) : 1;
      if (startup && m_stop >= 0) {
        Count start = std::max(0, m_restart);
        snapshots = odd = 0;
        if (m_checkpoint) {
          Count first = start / m_checkpoint, last = m_stop / m_checkpoint;
          snapshots = last - first;
          if (m_checkpoint % 2)
            odd = Ceil(last, 2) - Ceil(first, 2);
        }
        if (!m_checkpoint || m_stop % m_checkpoint || m_stop == start) {
          ++snapshots;
          odd += m_stop % 2;
        }
      }
    }
    Count archive = Sum(Product(snapshots, m_even), Product(odd, m_extra));
    struct Demand {
      Count bytes = 0, files = 0;
      bool samples = false;
      std::string paths;
    };
    std::map<dev_t, Demand> mounts;
    auto charge = [&](std::string const& target, Count bytes, Count objects,
                      bool samples) {
      auto path = fs::absolute(target).parent_path();
      struct stat info{};
      if (::stat(path.c_str(), &info) != 0)
        throw std::runtime_error("cannot inspect storage parent " +
                                 path.string());
      auto& d = mounts[info.st_dev];
      d.bytes = Sum(d.bytes, bytes);
      d.files = Sum(d.files, objects);
      d.samples |= samples;
      if (!d.paths.empty())
        d.paths += ",";
      d.paths += path.string();
    };
    charge(m_options.directory, science, files, true);
    if (snapshots)
      charge(m_prefix, archive, snapshots, false);
    for (auto const& [device, d] : mounts) {
      auto path = fs::absolute(d.samples ? m_options.directory : m_prefix)
                      .parent_path();
      std::error_code ec;
      auto space = fs::space(path, ec);
      bool known = !ec && space.available != std::uintmax_t(-1);
      bool low = known && space.available < std::uintmax_t(d.bytes);
      // Planning allowance per file, not an HDF5 upper bound.
      Count allowance = Product(d.files, 65536);
      bool tight = known && !low &&
                   space.available - d.bytes < std::uintmax_t(allowance);
      std::ostringstream message;
      message << "FWH_STORAGE stage=" << stage << " device=" << device
              << " paths=" << d.paths << " groups=" << names
              << " available_bytes="
              << (known ? std::to_string(space.available) : "unknown")
              << " required_bytes=" << d.bytes
              << " metadata_allowance=" << allowance << " checkpoint_count="
              << (d.samples && mounts.size() > 1 ? 0 : snapshots)
              << " checkpoint_bytes="
              << (d.samples && mounts.size() > 1 ? 0 : archive)
              << " quota=unknown status="
              << (low      ? "insufficient"
                  : !known ? "unknown"
                  : tight  ? "tight"
                           : "estimate");
      if (startup && d.samples) {
        message << " geometry_bytes=" << m_static
                << " planned_sample_bytes=" << m_planned;
        if (m_unknown) {
          message << " bytes_per_1000_group_frames=" << Product(m_rate, 1000);
          if (known)
            message << " additional_frames_per_group="
                    << (low ? 0 : (space.available - d.bytes) / m_rate);
        }
      }
      if (low)
        throw std::runtime_error(
            message.str() +
            " deficit_bytes=" + std::to_string(d.bytes - space.available) +
            "; free space, change output paths or shorten the window");
      if (startup || tight || !known)
        amrex::Print() << message.str() << "\n";
    }
  });
}
void Output::Start(std::vector<Group*> const& groups) {
  CheckStorage("startup");
  if (m_check)
    return;
  std::uint64_t nonce[2]{};
  RootAction([&]() {
    std::random_device entropy;
    for (auto& value : nonce)
      value = (std::uint64_t(entropy()) << 32) ^ entropy();
    if (!fs::create_directory(m_options.directory))
      throw std::runtime_error("existing " + m_options.directory);
    for (auto const& [name, s] : m_series)
      if (!fs::create_directory(s->directory))
        throw std::runtime_error("existing " + s->directory);
  });
  BL_MPI_REQUIRE(MPI_Bcast(nonce, 2, MPI_UINT64_T, mpi::IOProcessorNumber(),
                           mpi::Communicator()));
  m_run = "run-" + Hex(nonce[0]) + Hex(nonce[1]);
  for (auto* g : groups) {
    auto& s = *m_series.at(g->name);
    s.run = m_run;
    s.buffer.resize(Product(s.resident, s.local));
    s.Geometry(*g, m_options, m_dt);
    s.BindGeometry();
  }
}
void Output::Seal() {
  // Checkpoint and finish already budgeted all pending tails together.
  // Do not reserve another full volume when opening a short final batch.
  m_sealing = true;
  for (auto& [name, s] : m_series)
    s->Seal();
  m_sealing = false;
}
void Output::Finish(int coarse_step) {
  CheckStorage("finish");
  Seal();
  for (auto const& [name, s] : m_series)
    s->CheckPrefix(coarse_step);
  auto path = (fs::path(m_options.directory) / "Complete").string();
  RootAction([&]() {
    std::ostringstream out;
    out << "format = LBM3D_FWH_COMPLETE_V3\nrun_id = " << m_run
        << "\ngroup_names =";
    for (auto const& [name, s] : m_series)
      out << " " << name;
    out << "\nstop_coarse_step = " << coarse_step << "\n";
    for (auto const& [name, s] : m_series) {
      auto item = [&](auto key, auto value) {
        out << name << "." << key << " = " << value << "\n";
      };
      item("seal", fwh_integrity::Hex(s->seal));
      item("geometry_id", s->geometry);
      item("layout_id", s->layout);
      item("level", s->level);
      item("part_count", s->parts);
      item("frame_count", s->total);
      item("first_step", s->total ? s->begin : -1);
      item("last_step", s->last);
    }
    auto text = out.str();
    int fd =
        ::open((path + ".partial").c_str(), O_WRONLY | O_CREAT | O_EXCL, 0666);
    if (fd < 0)
      throw std::runtime_error("cannot create " + path + ".partial");
    auto written = ::write(fd, text.data(), text.size());
    if (::close(fd) != 0 || written != ssize_t(text.size()))
      throw std::runtime_error("cannot write " + path);
  });
  Publish(path);
}
} // namespace lbm3d::fwh
