// Validation fixture only: incompressible TGV, periodic 2pi cube, Re=1600.
// Independent of the LBM collision, grid hierarchy and output FFT.
#include <cuda_runtime.h>
#include <cufft.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace {
using Complex = cufftDoubleComplex;

void Check(int status) {
  if (status != 0)
    throw std::runtime_error("CUDA/cuFFT error " + std::to_string(status));
}

struct Vector3 {
  double x, y, z;
};
__device__ Vector3 Cross(Vector3 a, Vector3 b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
__device__ double Dot(Vector3 a, Vector3 b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
__device__ Vector3 Add(Vector3 a, Vector3 b, double factor = 1.) {
  return {a.x + factor * b.x, a.y + factor * b.y, a.z + factor * b.z};
}
__device__ int Wave(int i, int m, int parity) {
  return 2 * (i < m / 2 ? i : i - m) + parity;
}
__device__ Vector3 Mode(int i, int m) {
  int const parity = i / (m * m * m);
  return {double(Wave(i % m, m, parity)), double(Wave(i / m % m, m, parity)),
          double(Wave(i / m / m % m, m, parity))};
}
__device__ bool Active(Vector3 k, int m) {
  // Strict Cartesian cutoff prevents a quadratic alias reaching a kept mode.
  return Dot(k, k) > 0 && 3 * fabs(k.x) < 2 * m && 3 * fabs(k.y) < 2 * m &&
         3 * fabs(k.z) < 2 * m;
}
__global__ void Initialize(Vector3* u, int m, int size) {
  int const i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= size)
    return;
  auto k = Mode(i, m);
  // u=(sin x cos y cos z, -cos x sin y cos z, 0).
  u[i] = (fabs(k.x) == 1 && fabs(k.y) == 1 && fabs(k.z) == 1)
             ? Vector3{-k.x / 8, k.y / 8, 0}
             : Vector3{};
}

// k=2a+p with common parity p in x,y,z. Each sublattice uses a cube
// of side m=N/2. Velocity coefficients are purely imaginary by inversion
// symmetry. Pack velocity + i curl(velocity) in a single inverse FFT.
__global__ void Pack(Vector3 const* u, Complex* data, int m, int size) {
  int const i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= size)
    return;
  auto v = u[i];
  auto pair = Add(v, Cross(Mode(i, m), v), -1.);
  data[i] = {0, pair.x};
  data[i + size] = {0, pair.y};
  data[i + 2 * size] = {0, pair.z};
}

__global__ void Product(Complex* data, int m, int size, double* sums) {
  int const i = blockIdx.x * blockDim.x + threadIdx.x;
  int const stride = size / 2;
  if (i >= stride)
    return;
  double s, c;
  sincospi(double(i % m + i / m % m + i / m / m) / m, &s, &c);
  double even[3], odd[3], curl_even[3], curl_odd[3];
  for (int d = 0; d < 3; ++d) {
    auto a = data[i + d * size], b = data[i + d * size + stride];
    even[d] = a.x;
    curl_even[d] = a.y;
    odd[d] = c * b.x - s * b.y;
    curl_odd[d] = s * b.x + c * b.y;
  }
  Vector3 e{even[0], even[1], even[2]}, o{odd[0], odd[1], odd[2]};
  Vector3 we{curl_even[0], curl_even[1], curl_even[2]},
      wo{curl_odd[0], curl_odd[1], curl_odd[2]};
  if (sums) {
    atomicAdd(sums, 0.5 * (Dot(e, e) + Dot(o, o)) / stride);
    atomicAdd(sums + 1, 0.5 * (Dot(we, we) + Dot(wo, wo)) / stride);
    return;
  }
  // Products with equal parity are even. Remove the odd phase before FFT.
  auto a = Add(Cross(e, we), Cross(o, wo));
  auto b = Add(Cross(e, wo), Cross(o, we));
  double v[] = {a.x, a.y, a.z}, w[] = {b.x, b.y, b.z};
  for (int d = 0; d < 3; ++d) {
    data[i + d * size] = {v[d], 0.};
    data[i + d * size + stride] = {c * w[d], -s * w[d]};
  }
}

__global__ void Update(Vector3* u, Vector3* residual, Complex const* data,
                       int m, int size, double dt, int stage) {
  int const i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= size)
    return;
  auto k = Mode(i, m);
  if (!Active(k, m))
    return;
  double const k2 = Dot(k, k);
  Vector3 adv{data[i].y, data[i + size].y, data[i + 2 * size].y};
  auto projected = Add(adv, k, -Dot(adv, k) / k2);
  auto rhs = Add(Vector3{}, projected, 2. / size);
  rhs = Add(rhs, u[i], -k2 / 1600.);
  constexpr double a[] = {0., -5. / 9, -153. / 128},
                   b[] = {1. / 3, 15. / 16, 8. / 15};
  auto r = stage == 0 ? rhs : Add(rhs, residual[i], a[stage]);
  residual[i] = r;
  u[i] = Add(u[i], r, dt * b[stage]);
}

__global__ void Measure(Vector3 const* u, double* sums, int m, int size) {
  int const i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= size)
    return;
  auto const k = Mode(i, m);
  double const energy = 0.5 * Dot(u[i], u[i]);
  double const k2 = Dot(k, k), div = Dot(k, u[i]);
  atomicAdd(sums + 2, energy * k2);
  atomicAdd(sums + 3, div * div);
  atomicAdd(sums + 4 + int(sqrt(k2) + 0.5), energy);
}

int Run(int n, int frequency, int steps) {
  if (n < 16 || n > 512 || n % 4 || frequency < 1 || frequency > 1000 ||
      steps < 1 || steps > 10 * frequency)
    throw std::runtime_error("Expected N=16..512 divisible by four, steps per "
                             "unit and total steps through t=10");
  int const m = n / 2, size = 2 * m * m * m, blocks = (size + 255) / 256,
            physical_blocks = (size / 2 + 255) / 256;
  Complex* data = nullptr;
  Vector3 *u = nullptr, *residual = nullptr;
  double* sums = nullptr;
  std::vector<double> host(n + 5);
  Check(cudaMalloc(&u, sizeof(Vector3) * size));
  Check(cudaMalloc(&residual, sizeof(Vector3) * size));
  Check(cudaMalloc(&data, 3 * sizeof(Complex) * size));
  Check(cudaMalloc(&sums, host.size() * sizeof(double)));
  cufftHandle plan;
  int dims[] = {m, m, m};
  Check(cufftPlanMany(&plan, 3, dims, nullptr, 1, size / 2, nullptr, 1,
                      size / 2, CUFFT_Z2Z, 6));
  Initialize<<<blocks, 256>>>(u, m, size);
  Check(cudaDeviceSynchronize());
  size_t free_bytes, total_bytes;
  Check(cudaMemGetInfo(&free_bytes, &total_bytes));
  std::printf("TGV %d %d %d %zu\n", n, frequency, steps,
              total_bytes - free_bytes);
  auto start = std::chrono::steady_clock::now();
  for (int step = 0; step <= steps; ++step) {
    if (step % frequency == 0 || step == steps) {
      Check(cudaMemset(sums, 0, host.size() * sizeof(double)));
      Pack<<<blocks, 256>>>(u, data, m, size);
      Check(cufftExecZ2Z(plan, data, data, CUFFT_INVERSE));
      Product<<<physical_blocks, 256>>>(data, m, size, sums);
      Measure<<<blocks, 256>>>(u, sums, m, size);
      Check(cudaMemcpy(host.data(), sums, host.size() * sizeof(double),
                       cudaMemcpyDeviceToHost));
      double energy = 0.;
      for (int j = 4; j < int(host.size()); ++j)
        energy += host[j];
      if (!(energy > 0 && energy < 0.126 &&
            std::abs(energy - host[0]) < 1.e-9 &&
            std::abs(host[1] - host[2]) < 1.e-7 && host[3] < 1.e-18))
        throw std::runtime_error("Invalid energy, Parseval or divergence");
      double elapsed = std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - start)
                           .count();
      std::printf("S %d %.17g %.17g %.17g %.17g %.17g %.6f\n", step, energy,
                  host[0], host[1], host[2], host[3], elapsed);
      if (step == 0 || step == steps || step == 5 * frequency ||
          step == 9 * frequency) {
        std::printf("E %d", step);
        for (int j = 4; j < int(host.size()); ++j)
          std::printf(" %.17g", host[j]);
        std::printf("\n");
      }
      std::fflush(stdout);
    }
    if (step == steps)
      break;
    for (int stage = 0; stage < 3; ++stage) {
      Pack<<<blocks, 256>>>(u, data, m, size);
      Check(cufftExecZ2Z(plan, data, data, CUFFT_INVERSE));
      Product<<<physical_blocks, 256>>>(data, m, size, nullptr);
      Check(cufftExecZ2Z(plan, data, data, CUFFT_FORWARD));
      Update<<<blocks, 256>>>(u, residual, data, m, size, 1. / frequency,
                              stage);
      Check(cudaGetLastError());
    }
  }
  Check(cufftDestroy(plan));
  Check(cudaFree(data));
  Check(cudaFree(u));
  Check(cudaFree(residual));
  Check(cudaFree(sums));
  return 0;
}
} // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 4)
      throw std::runtime_error("usage: fourier N steps_per_unit steps");
    return Run(std::stoi(argv[1]), std::stoi(argv[2]), std::stoi(argv[3]));
  } catch (std::exception const& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
