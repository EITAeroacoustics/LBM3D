// One private worker per acoustic integration window. The pipe carries native
// doubles in the same component order as the arrays in native.py.
#include <AMReX.H>
#include <AMReX_Arena.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <unistd.h>
#ifdef AMREX_USE_OMP
#include <omp.h>
#endif

namespace {
// Fixed-size window arrays must match the worker and job capacity checks.
using Buffer = amrex::Gpu::DeviceVector<double>;
using Size = std::int64_t;

void Check(bool ok) {
  if (!ok)
    throw std::runtime_error("invalid FW-H kernel request or interrupted pipe");
}

#ifdef AMREX_USE_GPU
std::size_t DeviceCapacity() {
  auto const* arena = amrex::The_Arena();
  return arena->isDevice() && !arena->isHostAccessible()
             ? amrex::Gpu::Device::totalGlobalMem()
             : 0;
}
#endif

struct WindowBuffer {
  Buffer& buffer;
  Size count;
};

// Opt in only for clients supplying the individual buffer sizes. Older
// clients omit the private device-info request or use "1".
std::string WindowRequest() {
  auto const* request = std::getenv("EXAFLOW_FWH_DEVICE_INFO");
  std::string const info = request ? request : "";
  return info.rfind("window=", 0) == 0 ? info : "";
}

// One worker owns exactly one window. Check and allocate from the same
// extents. The lengths are bounded by the launch checks in Prepare/Evaluate.
void AllocateWindow(std::initializer_list<WindowBuffer> arrays) {
  constexpr std::size_t limit = std::numeric_limits<std::ptrdiff_t>::max();
  std::size_t bytes = 0, aligned = 0;
  std::string layout = "window=";
  for (auto const& array : arrays) {
    auto const remaining = (limit - bytes) / sizeof(double);
    Check(array.count > 0);
    Check(static_cast<std::uint64_t>(array.count) <= remaining);
    auto const size = array.count * sizeof(double);
    if (bytes)
      layout += ',';
    layout += std::to_string(size);
    bytes += size;
    // Exact growth still rounds each device allocation individually.
    auto const capacity = amrex::Arena::align(size);
    Check(capacity <= limit - aligned);
    aligned += capacity;
  }
  auto const request = WindowRequest();
  if (!request.empty() && request != layout)
    throw std::runtime_error("native window requires " + layout + ", planned " +
                             request);
#ifdef AMREX_USE_GPU
  auto const capacity = DeviceCapacity();
  if (capacity && aligned > capacity)
    throw std::runtime_error(
        "native window requires " + std::to_string(aligned) +
        " aligned bytes, device capacity " + std::to_string(capacity));
#endif
  for (auto const& array : arrays)
    array.buffer.resize(array.count, amrex::GrowthStrategy::Exact);
}

template <typename T> T Read() {
  T v;
  Check(std::fread(&v, sizeof(T), 1, stdin) == 1);
  return v;
}

void Acknowledge(FILE* out, char const* message = "OK") {
  Check(std::fprintf(out, "%s\n", message) > 0 && std::fflush(out) == 0);
}

// No extra full-size host mirror. A synchronous copy completes before the
// next block reuses this bounded staging area.
struct Transfer {
#ifdef AMREX_USE_GPU
  amrex::Gpu::HostVector<double> staging;
  Transfer() {
    constexpr std::size_t bytes = 1 << 20;
    staging.resize(bytes / sizeof(double), amrex::GrowthStrategy::Exact);
  }
#endif
  void Receive(double* p, Size n) {
#ifdef AMREX_USE_GPU
    while (n > 0) {
      auto count = std::min<std::size_t>(n, staging.size());
      ReceiveHost(staging.data(), count);
      amrex::Gpu::copy(amrex::Gpu::hostToDevice, staging.begin(),
                       staging.begin() + count, p);
      p += count;
      n -= count;
    }
#else
    ReceiveHost(p, n);
#endif
  }
  void Send(FILE* out, Buffer const& buffer) {
#ifdef AMREX_USE_GPU
    for (std::size_t i = 0; i < buffer.size();) {
      auto count = std::min(buffer.size() - i, staging.size());
      auto start = buffer.begin() + i;
      amrex::Gpu::copy(amrex::Gpu::deviceToHost, start, start + count,
                       staging.begin());
      SendHost(out, staging.data(), count);
      i += count;
    }
#else
    SendHost(out, buffer.data(), buffer.size());
#endif
    Check(std::fflush(out) == 0);
  }
  static void ReceiveHost(double* p, std::size_t size) {
    Check(std::fread(p, sizeof(double), size, stdin) == size);
  }
  static void SendHost(FILE* out, double const* p, std::size_t size) {
    Check(std::fwrite(p, sizeof(double), size, out) == size);
  }
};

// Split CPU work explicitly: the 1-D ParallelFor alone is serial on CPU.
template <typename F> void Launch(Size count, F f) {
#ifdef AMREX_USE_OMP
#pragma omp parallel
  {
    Size threads = omp_get_num_threads();
    Size id = omp_get_thread_num();
    Size start = id * count / threads;
    Size stop = (id + 1) * count / threads;
    amrex::ParallelFor(stop - start, [=](Size k) noexcept { f(start + k); });
  }
#else
  amrex::ParallelFor(count, f);
#endif
}

struct Fixed {
  Size n = 0, observers = 0, end = 0;
  double c, mx, my, mz;
  Buffer rays, source, trace;
  void Prepare(Transfer& transfer) {
    Check(!n);
    n = Read<Size>();
    observers = Read<Size>();
    end = Read<Size>();
    auto limit = std::numeric_limits<int>::max();
    Check(n > 0 && end > 0 && observers > 0 && n <= limit / observers &&
          end <= limit / observers);
    c = Read<double>();
    mx = Read<double>();
    my = Read<double>();
    mz = Read<double>();
    double start = Read<double>(), dt = Read<double>();
    Check(c > 0 && dt > 0);
    AllocateWindow(
        {{rays, 9 * n * observers}, {trace, end * observers}, {source, 8 * n}});
    for (Size j = 0; j < observers; ++j)
      transfer.Receive(rays.data() + 9 * n * j, 6 * n);
    auto* data = rays.data();
    auto* output = trace.data();
    auto panels = n;
    Launch(trace.size(),
           [=] AMREX_GPU_DEVICE(Size k) noexcept { output[k] = 0.; });
    Launch(n * observers, [=] AMREX_GPU_DEVICE(Size k) noexcept {
      Size i = k % panels;
      auto* p = data + 9 * panels * (k / panels);
      double lag = (p[i] - start) / dt;
      double index = std::floor(lag);
      p[6 * panels + i] = index;
      p[7 * panels + i] = lag - index;
    });
  }
  void Add(Transfer& transfer) {
    Size row = Read<Size>();
    Check(n && row >= 0 && row < end);
    transfer.Receive(source.data(), source.size());
    auto* data = rays.data();
    auto const* dq = source.data();
    auto const* df = dq + n;
    auto const* qc = df + 3 * n;
    auto const* fc = qc + n;
    auto* output = trace.data();
    Size panels = n, length = end;
    double speed = c, x = mx, y = my, z = mz;
    Launch(n * observers, [=] AMREX_GPU_DEVICE(Size k) noexcept {
      Size i = k % panels;
      auto* p = data + 9 * panels * (k / panels);
      auto const* h = p + panels + 3 * i;
      double a = p[4 * panels + i], factor = p[5 * panels + i];
      auto const* slope = df + 3 * i;
      auto const* load = fc + 3 * i;
      double derivative = slope[0] * h[0] + slope[1] * h[1] + slope[2] * h[2];
      double radial = load[0] * h[0] + load[1] * h[1] + load[2] * h[2];
      double projected = load[0] * x + load[1] * y + load[2] * z;
      p[8 * panels + i] =
          a * (dq[i] + derivative / speed) +
          a / (p[i] * speed) *
              (speed * factor * qc[i] + (1 + factor) * radial - projected);
    });
    // One writer per observer. Preserve the two ordered np.add.at passes,
    // including the original panel order when destinations coincide.
    Launch(observers, [=] AMREX_GPU_DEVICE(Size j) noexcept {
      auto const* p = data + 9 * panels * j;
      auto* result = output + j * length;
      for (int offset = 0; offset < 2; ++offset) {
        for (Size i = 0; i < panels; ++i) {
          double index = p[6 * panels + i], frac = p[7 * panels + i];
          double value = p[8 * panels + i];
          if (!(index >= 0 && index < length && std::isfinite(value))) {
            result[0] = std::numeric_limits<double>::quiet_NaN();
            return;
          }
          Size slot = row + static_cast<Size>(index) + offset;
          if (slot < length)
            result[slot] += value * (offset ? frac : 1 - frac);
        }
      }
    });
    amrex::Gpu::streamSynchronize();
  }
};

struct Rotor {
  Size n = 0;
  Buffer inputs, outputs;
  void Evaluate(Transfer& transfer, FILE* out) {
    Size count = Read<Size>();
    Check(count > 0 && count <= std::numeric_limits<int>::max());
    if (!n) {
      n = count;
      AllocateWindow({{inputs, 10 * n}, {outputs, 4 * n}});
    }
    Check(n == count);
    double mx = Read<double>(), my = Read<double>(), mz = Read<double>(),
           speed = Read<double>();
    double beta = 1. - (mx * mx + my * my + mz * mz);
    Check(speed > 0 && beta > 0);
    transfer.Receive(inputs.data(), inputs.size());
    auto const* r = inputs.data();
    auto const* v = r + 3 * n;
    auto const* q = v + 3 * n;
    auto const* load = q + n;
    auto* length = outputs.data();
    auto* d = length + n;
    auto* a = d + n;
    auto* b = a + n;
    Launch(n, [=] AMREX_GPU_DEVICE(Size i) noexcept {
      Size j = 3 * i;
      double x = r[j], y = r[j + 1], z = r[j + 2];
      double r2 = x * x + y * y + z * z;
      double proj = x * mx + y * my + z * mz;
      double star = std::sqrt(proj * proj + beta * r2);
      // Avoid cancellation when the observer lies downstream.
      double l = proj > 0 ? r2 / (star + proj) : (star - proj) / beta;
      double hx = (x - l * mx) / star, hy = (y - l * my) / star,
             hz = (z - l * mz) / star;
      double gx = (beta * x + proj * mx) / star,
             gy = (beta * y + proj * my) / star,
             gz = (beta * z + proj * mz) / star;
      length[i] = l;
      d[i] = 1. - (v[j] * hx + v[j + 1] * hy + v[j + 2] * hz) / speed;
      a[i] = (q[i] +
              (load[j] * hx + load[j + 1] * hy + load[j + 2] * hz) / speed) /
             star;
      b[i] =
          (load[j] * gx + load[j + 1] * gy + load[j + 2] * gz) / (star * star);
    });
    amrex::Gpu::streamSynchronize();
    transfer.Send(out, outputs);
  }
};

void Run(FILE* out) {
  Check(amrex::ParallelDescriptor::NProcs() == 1);
#ifdef AMREX_USE_GPU
  // Older clients expect the exact two-word greeting. Only a dedicated
  // arena imposes a common physical limit on concurrent worker arrays.
  std::string hello = "FWH1 cuda";
  auto const capacity = DeviceCapacity();
  if (std::getenv("EXAFLOW_FWH_DEVICE_INFO") && capacity) {
    hello += " " + std::to_string(amrex::Gpu::Device::deviceId()) + " " +
             std::to_string(capacity);
    if (!WindowRequest().empty())
      hello += " " + std::to_string(amrex::Arena::align(1));
  }
  Acknowledge(out, hello.c_str());
#else
  Acknowledge(out, "FWH1 cpu");
#endif
  Transfer transfer;
  Fixed fixed;
  Rotor rotor;
  for (;;) {
    switch (Read<char>()) {
    case 'R':
      Check(!fixed.n);
      rotor.Evaluate(transfer, out);
      continue;
    case 'F':
      Check(!rotor.n);
      fixed.Prepare(transfer);
      break;
    case 'A':
      fixed.Add(transfer);
      break;
    case 'T':
      Check(fixed.n);
      transfer.Send(out, fixed.trace);
      continue;
    case 'Q':
      return;
    default:
      Check(false);
    }
    Acknowledge(out);
  }
}
} // namespace

int main(int argc, char** argv) {
  // Save a private copy of the pipe, then route AMReX/MPI diagnostics to
  // stderr.
  auto* out = fdopen(dup(STDOUT_FILENO), "wb");
  if (!out || dup2(STDERR_FILENO, STDOUT_FILENO) < 0)
    return 1;
  amrex::Initialize(argc, argv);
  int rc = 0;
  try {
    Run(out);
  } catch (std::exception const& e) {
    std::fprintf(stderr, "FW-H: %s\n", e.what());
    rc = 1;
  }
  amrex::Finalize();
  return std::fclose(out) == 0 ? rc : 1;
}
