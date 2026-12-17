// CPU-only manufactured V1 archive exercise. No solver or general XDMF writer.
#include <mpi.h>
#include <hdf5.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <fstream>
#include <ctime>
#include <string>
#include <vector>

namespace {
int rank_id, ranks;
hid_t transfer;
int cells = 24, active;
constexpr int batch = 2;
std::array<int, 5> offsets{0, 6, 12, 16, 24};
constexpr std::array<const char*, 4> names{"envelope", "wall", "front_blades",
                                           "rear_blades"};
using Sample = std::array<double, 5>;

void Require(bool ok, const std::string& what) {
  if (!ok) {
    std::fprintf(stderr, "rank %d: %s\n", rank_id, what.c_str());
    MPI_Abort(MPI_COMM_WORLD, 2);
    std::abort();
  }
}
template <class T> T Checked(T status, const char* call) {
  Require(status >= 0, call);
  return status;
}
#define H5_OK(call) Checked((call), #call)

// P2-F diagnostics: constant-size scratch, independent of the sample count.
// Capture entry times without adding synchronization to the measured batches.
constexpr int max_frames = 40;
struct Profile {
  bool enabled = false;
  int segments = 0;
  size_t batch_bytes = 0, work_bytes = 0, cache_bytes = 0;
  double exchange = 0, write = 0, fields = 0, clock = 0, commit = 0;
  std::array<double, max_frames / batch> ready{};
} profile;

double Monotonic() {
  timespec ts{};
  Require(clock_gettime(CLOCK_MONOTONIC, &ts) == 0, "monotonic clock");
  return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

long MemoryKiB(const std::string& key) {
  std::ifstream status("/proc/self/status");
  std::string word;
  while (status >> word) {
    if (word == key) {
      long value = 0;
      status >> value;
      return value;
    }
    std::getline(status, word);
  }
  return 0;
}

struct Range {
  int first, count;
};
int Active() { return active; }
Range Block(int total) {
  if (rank_id >= Active())
    return {0, 0};
  int first = total * rank_id / Active();
  return {first, total * (rank_id + 1) / Active() - first};
}
Range Intersect(int surface) {
  const auto block = Block(cells);
  const int lo = offsets[surface], hi = offsets[surface + 1];
  const int begin = std::max(lo, block.first);
  return {begin - lo,
          std::max(0, std::min(hi, block.first + block.count) - begin)};
}

// Each rank produces a scrambled subset. Exchange row IDs once and reuse
// that permutation for all subsequent field batches.
struct Plan {
  std::vector<int> send, recv, from, to, ids, target;
  MPI_Datatype sample;
  Plan() : send(ranks), recv(ranks), from(ranks), to(ranks) {
    MPI_Type_contiguous(5, MPI_DOUBLE, &sample);
    MPI_Type_commit(&sample);
    const int width = cells / Active();
    for (int dest = 0; dest < Active(); ++dest) {
      for (int id = (dest + 1) * width - 1; id >= dest * width; --id) {
        if ((id + 1) % Active() == rank_id) {
          ids.push_back(id);
          ++send[dest];
        }
      }
    }
    MPI_Alltoall(send.data(), 1, MPI_INT, recv.data(), 1, MPI_INT,
                 MPI_COMM_WORLD);
    std::partial_sum(send.begin(), send.end() - 1, from.begin() + 1);
    std::partial_sum(recv.begin(), recv.end() - 1, to.begin() + 1);
    target.resize(std::accumulate(recv.begin(), recv.end(), 0));
    MPI_Alltoallv(ids.data(), send.data(), from.data(), MPI_INT, target.data(),
                  recv.data(), to.data(), MPI_INT, MPI_COMM_WORLD);
    const auto block = Block(cells);
    Require(static_cast<int>(target.size()) == block.count,
            "missing or extra row");
    std::vector<int> seen(block.count);
    for (int& id : target) {
      id -= block.first;
      Require(id >= 0 && id < block.count && ++seen[id] == 1,
              "duplicate or misrouted row");
    }
  }
  std::vector<Sample> Route(int row, bool stale) const {
    std::vector<Sample> local(ids.size()), received(target.size()),
        ordered(target.size());
    for (size_t i = 0; i < ids.size(); ++i) {
      const int id = ids[i];
      const int surface = std::upper_bound(offsets.begin(), offsets.end(), id) -
                          offsets.begin() - 1;
      const int q =
          10000 * (surface + 1) + 200 * (row + 1) + id - offsets[surface];
      const double delta = q / 16777216.;
      local[i] = {1 + delta, delta + (stale && row >= 2 ? 1. : 0.), -delta / 2,
                  (q + 1) / 67108864., delta / 3};
    }

    const double start = MPI_Wtime();
    MPI_Alltoallv(local.data(), send.data(), from.data(), sample,
                  received.data(), recv.data(), to.data(), sample,
                  MPI_COMM_WORLD);

    profile.exchange += MPI_Wtime() - start;
    profile.work_bytes =
        std::max(profile.work_bytes,
                 (local.capacity() + received.capacity()) * sizeof(Sample));
    for (size_t i = 0; i < target.size(); ++i)
      ordered[target[i]] = received[i];
    return ordered;
  }
};

// All ranks execute each call, including those with no cells on this surface.
void Slice(hid_t dataset, hid_t type, Range range, int components, void* data,
           bool read) {
  auto space = H5_OK(H5Dget_space(dataset));
  const hsize_t start[] = {static_cast<hsize_t>(range.first), 0};
  const hsize_t count[] = {static_cast<hsize_t>(range.count),
                           static_cast<hsize_t>(components)};
  const hsize_t length = std::max(1, range.count * components);
  auto memory = H5_OK(H5Screate_simple(1, &length, nullptr));
  double dummy = 0;
  if (range.count) {
    H5_OK(H5Sselect_hyperslab(space, H5S_SELECT_SET, start, nullptr, count,
                              nullptr));
  } else {
    H5_OK(H5Sselect_none(space));
    H5_OK(H5Sselect_none(memory));
    data = &dummy;
  }
  if (read)
    H5_OK(H5Dread(dataset, type, memory, space, transfer, data));
  else
    H5_OK(H5Dwrite(dataset, type, memory, space, transfer, data));
  H5_OK(H5Sclose(memory));
  H5_OK(H5Sclose(space));
}

std::string Base(int s) { return std::string("/Surfaces/") + names[s] + "/"; }
long long CopyGeometry(hid_t src, hid_t dst) {
  long long bytes = 0;
  for (int s = 0; s < 4; ++s) {
    for (const auto key : {"coordinates", "connectivity", "surfel_id",
                           "centroid", "normal", "area"}) {
      auto path = Base(s) + "Geometry/" + key;
      auto input = H5_OK(H5Dopen2(src, path.c_str(), H5P_DEFAULT));
      auto type = H5_OK(H5Dget_type(input));
      auto space = H5_OK(H5Dget_space(input));
      auto dim = H5Sget_simple_extent_ndims(space);
      Require(dim >= 1 && dim <= 2 && H5Tget_size(type) == 8, path);
      hsize_t shape[2] = {0, 1};
      H5_OK(H5Sget_simple_extent_dims(space, shape, nullptr));
      Require(shape[0] <= 1000 && shape[1] <= 3, path);
      auto output = H5_OK(H5Dcreate2(dst, path.c_str(), type, space,
                                     H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT));
      auto range = Block(shape[0]);
      std::vector<std::uint64_t> raw(range.count * shape[1]);
      Slice(input, type, range, shape[1], raw.data(), true);
      Slice(output, type, range, shape[1], raw.data(), false);
      bytes += raw.size() * 8;
      H5_OK(H5Dclose(output));
      H5_OK(H5Sclose(space));
      H5_OK(H5Tclose(type));
      H5_OK(H5Dclose(input));
    }
  }
  return bytes;
}

void Clock(hid_t src, hid_t dst, int row, bool copy) {
  for (bool step : {true, false}) {
    const auto path = step ? "/Time/step" : "/Time/time";
    const auto type = step ? H5T_NATIVE_LLONG : H5T_NATIVE_DOUBLE;
    const Range range{row, rank_id == 0 ? 1 : 0};
    long long number = 2 * (row + 1);
    double time = number * 0.25;
    void* value =
        step ? static_cast<void*>(&number) : static_cast<void*>(&time);
    if (copy) {
      auto input = H5_OK(H5Dopen2(src, path, H5P_DEFAULT));
      Slice(input, type, range, 1, value, true);
      H5_OK(H5Dclose(input));
      Require(number == 2 * (row + 1) && time == (row + 1) * 0.5,
              "invalid source prefix clock");
    }
    auto output = H5_OK(H5Dopen2(dst, path, H5P_DEFAULT));
    hsize_t extent = row + 1;
    H5_OK(H5Dset_extent(output, &extent));
    Slice(output, type, range, 1, value, false);
    H5_OK(H5Dclose(output));
  }
}

void Fields(hid_t src, hid_t dst, int row, const std::vector<Sample>* values) {
  char index[16];
  std::snprintf(index, sizeof(index), "%08d", row);
  for (int s = 0; s < 4; ++s) {
    auto path = Base(s) + "Fields/" + index;
    auto group = H5_OK(
        H5Gcreate2(dst, path.c_str(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT));
    auto range = Intersect(s);
    for (const auto& field : std::array<std::string, 3>{
             "density", "velocity", "pressure_fluctuation"}) {
      const int width = field == "velocity" ? 3 : 1;
      const int first = field == "density" ? 0 : field == "velocity" ? 1 : 4;
      std::vector<double> data(range.count * width);
      if (values) {
        for (int i = 0; i < range.count; ++i) {
          const int local = offsets[s] + range.first + i - Block(cells).first;
          std::copy_n(values->at(local).data() + first, width,
                      data.data() + i * width);
        }
      } else {
        auto input =
            H5_OK(H5Dopen2(src, (path + "/" + field).c_str(), H5P_DEFAULT));
        Slice(input, H5T_NATIVE_DOUBLE, range, width, data.data(), true);
        H5_OK(H5Dclose(input));
      }
      hsize_t dims[] = {static_cast<hsize_t>(offsets[s + 1] - offsets[s]),
                        static_cast<hsize_t>(width)};
      auto space = H5_OK(H5Screate_simple(width == 1 ? 1 : 2, dims, nullptr));
      auto output =
          H5_OK(H5Dcreate2(group, field.c_str(), H5T_IEEE_F64LE, space,
                           H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT));
      if (range.count)
        ++profile.segments;
      profile.work_bytes =
          std::max(profile.work_bytes, data.capacity() * sizeof(double));
      const double start = MPI_Wtime();
      Slice(output, H5T_NATIVE_DOUBLE, range, width, data.data(), false);
      profile.write += MPI_Wtime() - start;
      H5_OK(H5Dclose(output));
      H5_OK(H5Sclose(space));
    }
    H5_OK(H5Gclose(group));
  }
}

// Extendible clock datasets are created collectively with early allocation.
// Late chunk allocation by the only nonempty clock writer can diverge across
// ranks.
void CreateClock(hid_t file) {
  const hsize_t initial = 0, maximum = H5S_UNLIMITED, chunk = batch;
  auto space = H5_OK(H5Screate_simple(1, &initial, &maximum));
  auto creation = H5_OK(H5Pcreate(H5P_DATASET_CREATE));
  H5_OK(H5Pset_chunk(creation, 1, &chunk));
  H5_OK(H5Pset_alloc_time(creation, H5D_ALLOC_TIME_EARLY));
  for (bool step : {true, false}) {
    auto ds = H5_OK(H5Dcreate2(file, step ? "/Time/step" : "/Time/time",
                               step ? H5T_STD_I64LE : H5T_IEEE_F64LE, space,
                               H5P_DEFAULT, creation, H5P_DEFAULT));
    H5_OK(H5Dclose(ds));
  }
  H5_OK(H5Pclose(creation));
  H5_OK(H5Sclose(space));
}

void Publish(hid_t file, const char* key, long long value) {
  H5_OK(H5Fflush(file, H5F_SCOPE_GLOBAL));
  auto group = H5_OK(H5Gopen2(file, "/Metadata", H5P_DEFAULT));
  auto attr = H5_OK(H5Aopen(group, key, H5P_DEFAULT));
  H5_OK(H5Awrite(attr, H5T_NATIVE_LLONG, &value));
  H5_OK(H5Aclose(attr));
  H5_OK(H5Gclose(group));
  H5_OK(H5Fflush(file, H5F_SCOPE_GLOBAL));
}

} // namespace
int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank_id);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  profile.enabled = argc == 9;
  Require((argc == 7 || profile.enabled) &&
              (ranks == 1 || ranks == 2 || ranks == 4),
          "expected src dst prefix total stale checkpoint on 1/2/4 ranks");
  int prefix = std::stoi(argv[3]), total = std::stoi(argv[4]);
  const int checkpoint = std::stoi(argv[6]);
  bool stale = std::stoi(argv[5]) != 0;
  const int scale = profile.enabled ? std::stoi(argv[7]) : 1;
  active = profile.enabled ? std::stoi(argv[8]) : (ranks == 4 ? 3 : ranks);
  Require((scale == 1 || scale == 4) &&
              (active == ranks || (ranks == 4 && active == 3)),
          "invalid scale or active count");
  Require(prefix >= 0 && prefix < total && total <= max_frames &&
              (profile.enabled ? (prefix == 0 && !stale && !checkpoint &&
                                  (total == 4 || total == 40))
                               : total <= 4),
          "invalid frame range");
  cells *= scale;
  for (auto& offset : offsets)
    offset *= scale;
  const auto rss = profile.enabled ? MemoryKiB("VmRSS:") : 0;
  const double open_start = MPI_Wtime();
  auto access = H5_OK(H5Pcreate(H5P_FILE_ACCESS));
  H5_OK(H5Pset_fapl_mpio(access, MPI_COMM_WORLD, MPI_INFO_NULL));
  transfer = H5_OK(H5Pcreate(H5P_DATASET_XFER));
  H5_OK(H5Pset_dxpl_mpio(transfer, H5FD_MPIO_COLLECTIVE));
  auto src = H5_OK(H5Fopen(argv[1], H5F_ACC_RDONLY, access));
  auto dst = H5_OK(H5Fopen(argv[2], H5F_ACC_RDWR, access));
  CreateClock(dst);
  Plan plan;
  double start = MPI_Wtime();
  auto geometry_bytes = CopyGeometry(src, dst);
  double copied = MPI_Wtime();
  for (int row = 0; row < prefix; ++row) {
    Fields(src, dst, row, nullptr);
    Clock(src, dst, row, true);
  }
  if (prefix)
    Publish(dst, "committed_count", prefix);
  double appended = MPI_Wtime();
  for (int begin = prefix; begin < total; begin += batch) {
    int end = std::min(begin + batch, total);
    std::vector<std::vector<Sample>> buffer;
    for (int row = begin; row < end; ++row)
      buffer.push_back(plan.Route(row, stale));
    size_t bytes = 0;
    for (const auto& samples : buffer)
      bytes += samples.capacity() * sizeof(Sample);
    profile.batch_bytes = std::max(profile.batch_bytes, bytes);
    if (profile.enabled)
      profile.ready[begin / batch] = Monotonic();
    for (int row = begin; row < end; ++row) {
      const double field_start = MPI_Wtime();
      Fields(src, dst, row, &buffer[row - begin]);
      const double clock_start = MPI_Wtime();
      profile.fields += clock_start - field_start;
      Clock(src, dst, row, false);
      profile.clock += MPI_Wtime() - clock_start;
    }
    const double commit_start = MPI_Wtime();
    Publish(dst, "committed_count", end);
    profile.commit += MPI_Wtime() - commit_start;
    if (profile.enabled) {
      size_t current = 0;
      H5_OK(H5Fget_mdc_size(dst, nullptr, nullptr, &current, nullptr));
      profile.cache_bytes = std::max(profile.cache_bytes, current);
    }
    if (checkpoint == 2 * end + 1) {
      auto group = H5_OK(H5Gopen2(dst, "/Metadata", H5P_DEFAULT));
      auto attr = H5_OK(H5Aopen(group, "committed_count", H5P_DEFAULT));
      long long count = 0;
      H5_OK(H5Aread(attr, H5T_NATIVE_LLONG, &count));
      H5_OK(H5Aclose(attr));
      H5_OK(H5Gclose(group));
      Require(count == end, "checkpoint count");
      if (!rank_id)
        std::printf("CHECKPOINT %d %lld\n", checkpoint, count);
    }
    if (!rank_id)
      std::printf("COMMIT %d\n", end);
  }
  double finished = MPI_Wtime();
  Publish(dst, "complete", 1);
  H5_OK(H5Fclose(dst));
  H5_OK(H5Fclose(src));
  H5_OK(H5Pclose(transfer));
  H5_OK(H5Pclose(access));
  const int owned = Block(cells).count;
  const double closed = MPI_Wtime();
  std::printf("RANK %d %zu %d %d %d %lld %d %d %.9g %.9g %.9g\n", rank_id,
              plan.ids.size(), Block(cells).first, owned,
              owned - plan.send[rank_id], geometry_bytes, owned * prefix * 40,
              owned * (total - prefix) * 40, copied - start, appended - copied,
              finished - appended);
  if (profile.enabled) {
    const long peak = MemoryKiB("VmHWM:");
    // Same host only. Arrival lag is not a measurement of pure idle time.
    std::array<double, max_frames / batch> last{};
    MPI_Allreduce(profile.ready.data(), last.data(), total / batch, MPI_DOUBLE,
                  MPI_MAX, MPI_COMM_WORLD);
    double lag = 0;
    for (int i = 0; i < total / batch; ++i)
      lag += last[i] - profile.ready[i];
    std::printf("PROFILE %d %ld %ld %zu %zu %zu %d %.12g %.12g %.12g %.12g "
                "%.12g %.12g %.12g %.12g %.12g\n",
                rank_id, rss, peak, profile.batch_bytes, profile.work_bytes,
                profile.cache_bytes, profile.segments, profile.exchange,
                profile.fields, profile.write, profile.clock, profile.commit,
                lag, finished - appended, closed - finished,
                closed - open_start);
  }
  MPI_Type_free(&plan.sample);
  MPI_Finalize();
}
