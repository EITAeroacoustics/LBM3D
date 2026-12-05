#include "ReflectedMoments.H"

#include <AMReX_Gpu.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_Math.H>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#ifndef AMREX_USE_GPU
#include <omp.h>
#endif

namespace lbm3d::preprocess {
namespace {

// A clipped triangle has at most nine vertices. Its swept prism starts with
// at most 11 faces; six source and six target planes add at most one each.
// The reference geometry path handles numerical degeneracies beyond these
// limits.
constexpr int max_faces = 24;
constexpr int max_face_vertices = 48;
constexpr int max_cap_vertices = 64;
// Three scratch polyhedra per job keep this batch below about 200 MiB.
constexpr std::size_t batch_size = 2048;
constexpr double machine_epsilon = 2.2204460492503131e-16;

struct Vec3 {
  double x;
  double y;
  double z;
};

struct Face {
  int count = 0;
  Vec3 vertices[max_face_vertices]{};
};

struct Polyhedron {
  int count = 0;
  Face faces[max_faces]{};
};

struct Scratch {
  Polyhedron poly[3];
};

AMREX_GPU_DEVICE AMREX_FORCE_INLINE Vec3 Add(Vec3 a, Vec3 b) noexcept {
  return {a.x + b.x, a.y + b.y, a.z + b.z};
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE Vec3 Sub(Vec3 a, Vec3 b) noexcept {
  return {a.x - b.x, a.y - b.y, a.z - b.z};
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE Vec3 Scale(Vec3 a, double b) noexcept {
  return {a.x * b, a.y * b, a.z * b};
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE double Dot(Vec3 a, Vec3 b) noexcept {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE Vec3 Cross(Vec3 a, Vec3 b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE double Length(Vec3 a) noexcept {
  return sqrt(Dot(a, a));
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE double Component(Vec3 a, int d) noexcept {
  return d == 0 ? a.x : (d == 1 ? a.y : a.z);
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE Vec3 Axis(int d, double value) noexcept {
  return d == 0 ? Vec3{value, 0.0, 0.0}
                : (d == 1 ? Vec3{0.0, value, 0.0} : Vec3{0.0, 0.0, value});
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE Vec3 Load(double const* a) noexcept {
  return {a[0], a[1], a[2]};
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE bool Equal(Vec3 a, Vec3 b) noexcept {
  return a.x == b.x && a.y == b.y && a.z == b.z;
}

AMREX_GPU_DEVICE bool AppendDistinct(Face& face, Vec3 point) noexcept {
  if (face.count != 0 && Equal(face.vertices[face.count - 1], point)) {
    return true;
  }
  if (face.count == max_face_vertices) {
    return false;
  }
  face.vertices[face.count++] = point;
  return true;
}

AMREX_GPU_DEVICE bool AddUnique(Vec3* points, int& count, Vec3 candidate,
                                double tolerance_squared) noexcept {
  for (int i = 0; i < count; ++i) {
    Vec3 const delta = Sub(points[i], candidate);
    if (Dot(delta, delta) <= tolerance_squared) {
      return true;
    }
  }
  if (count == max_cap_vertices) {
    return false;
  }
  points[count++] = candidate;
  return true;
}

AMREX_GPU_DEVICE void Copy(Polyhedron const& source,
                           Polyhedron& destination) noexcept {
  destination.count = source.count;
  for (int f = 0; f < source.count; ++f) {
    destination.faces[f].count = source.faces[f].count;
    for (int v = 0; v < source.faces[f].count; ++v) {
      destination.faces[f].vertices[v] = source.faces[f].vertices[v];
    }
  }
}

AMREX_GPU_DEVICE bool Clip(Polyhedron const& source, Polyhedron& destination,
                           Vec3 normal, double offset,
                           double tolerance) noexcept {
  destination.count = 0;
  Vec3 cap[max_cap_vertices]{};
  int cap_count = 0;
  bool has_inside = false;
  bool has_outside = false;
  for (int f = 0; f < source.count; ++f) {
    Face const& face = source.faces[f];
    Face clipped;
    Vec3 previous = face.vertices[face.count - 1];
    double previous_distance = Dot(normal, previous) - offset;
    for (int v = 0; v < face.count; ++v) {
      Vec3 const current = face.vertices[v];
      double const distance = Dot(normal, current) - offset;
      has_inside = has_inside || distance > 0.0;
      has_outside = has_outside || distance < 0.0;
      if ((previous_distance < 0.0) != (distance < 0.0)) {
        double const fraction =
            previous_distance / (previous_distance - distance);
        Vec3 const intersection =
            Add(previous, Scale(Sub(current, previous), fraction));
        if (!AppendDistinct(clipped, intersection) ||
            !AddUnique(cap, cap_count, intersection, tolerance * tolerance)) {
          return false;
        }
      }
      if (distance >= 0.0) {
        if (!AppendDistinct(clipped, current)) {
          return false;
        }
        if (distance == 0.0 &&
            !AddUnique(cap, cap_count, current, tolerance * tolerance)) {
          return false;
        }
      }
      previous = current;
      previous_distance = distance;
    }
    if (clipped.count > 1 &&
        Equal(clipped.vertices[0], clipped.vertices[clipped.count - 1])) {
      --clipped.count;
    }
    if (clipped.count >= 3) {
      if (destination.count == max_faces) {
        return false;
      }
      destination.faces[destination.count++] = clipped;
    }
  }
  if (!has_inside) {
    destination.count = 0;
    return true;
  }
  if (has_outside && cap_count >= 3) {
    Vec3 center{};
    for (int p = 0; p < cap_count; ++p) {
      center = Add(center, cap[p]);
    }
    center = Scale(center, 1.0 / cap_count);
    Vec3 const outward = Scale(normal, -1.0);
    Vec3 basis_u =
        fabs(outward.x) < fabs(outward.y) ? Axis(0, 1.0) : Axis(1, 1.0);
    basis_u = Cross(outward, basis_u);
    Vec3 const basis_v = Cross(outward, basis_u);
    double angles[max_cap_vertices]{};
    for (int p = 0; p < cap_count; ++p) {
      Vec3 const relative = Sub(cap[p], center);
      angles[p] = atan2(Dot(relative, basis_v), Dot(relative, basis_u));
    }
    for (int p = 1; p < cap_count; ++p) {
      Vec3 const point = cap[p];
      double const angle = angles[p];
      int j = p;
      while (j > 0 && angle < angles[j - 1]) {
        cap[j] = cap[j - 1];
        angles[j] = angles[j - 1];
        --j;
      }
      cap[j] = point;
      angles[j] = angle;
    }
    if (destination.count == max_faces || cap_count > max_face_vertices) {
      return false;
    }
    Face& face = destination.faces[destination.count++];
    face.count = cap_count;
    for (int p = 0; p < cap_count; ++p) {
      face.vertices[p] = cap[p];
    }
  }
  return true;
}

AMREX_GPU_DEVICE bool ClipClassified(Polyhedron const& source,
                                     Polyhedron& destination, Vec3 normal,
                                     double offset, double tolerance,
                                     bool& clipped) noexcept {
  double minimum = 1.0e300;
  double maximum = -1.0e300;
  for (int f = 0; f < source.count; ++f) {
    Face const& face = source.faces[f];
    for (int v = 0; v < face.count; ++v) {
      double const distance = Dot(normal, face.vertices[v]) - offset;
      minimum = fmin(minimum, distance);
      maximum = fmax(maximum, distance);
    }
  }
  double const plane_tolerance = tolerance * Length(normal);
  if (maximum <= plane_tolerance) {
    destination.count = 0;
    clipped = true;
    return true;
  }
  if (minimum >= -plane_tolerance) {
    clipped = false;
    return true;
  }
  clipped = true;
  return Clip(source, destination, normal, offset, tolerance);
}

AMREX_GPU_DEVICE Vec3 InteriorOrigin(Polyhedron const& poly) noexcept {
  Vec3 const anchor = poly.faces[0].vertices[0];
  Vec3 mean{};
  int count = 0;
  for (int f = 0; f < poly.count; ++f) {
    Face const& face = poly.faces[f];
    for (int v = 0; v < face.count; ++v) {
      mean = Add(mean, Sub(face.vertices[v], anchor));
      ++count;
    }
  }
  return Add(anchor, Scale(mean, 1.0 / count));
}

AMREX_GPU_DEVICE void Measure(Polyhedron const& poly, double& volume,
                              Vec3& centroid) noexcept {
  volume = 0.0;
  centroid = {};
  if (poly.count == 0) {
    return;
  }
  Vec3 const origin = InteriorOrigin(poly);
  Vec3 first{};
  for (int f = 0; f < poly.count; ++f) {
    Face const& face = poly.faces[f];
    for (int p = 1; p + 1 < face.count; ++p) {
      Vec3 const a = Sub(face.vertices[0], origin);
      Vec3 const b = Sub(face.vertices[p], origin);
      Vec3 const c = Sub(face.vertices[p + 1], origin);
      double const tetra = Dot(a, Cross(b, c)) / 6.0;
      volume += tetra;
      first = Add(first, Scale(Add(Add(a, b), c), tetra / 4.0));
    }
  }
  if (volume != 0.0) {
    centroid = Add(origin, Scale(first, 1.0 / volume));
    volume = fabs(volume);
  }
}

AMREX_GPU_DEVICE void SweptMoments(Polyhedron const& poly, Vec3 reference,
                                   ReflectedMomentResult& result) noexcept {
  if (poly.count == 0) {
    return;
  }
  Vec3 const origin = InteriorOrigin(poly);
  Vec3 const shift = Sub(origin, reference);
  double signed_volume = 0.0;
  double first[3]{};
  double second[6]{};
  for (int f = 0; f < poly.count; ++f) {
    Face const& face = poly.faces[f];
    for (int p = 1; p + 1 < face.count; ++p) {
      Vec3 const va = Sub(face.vertices[0], origin);
      Vec3 const vb = Sub(face.vertices[p], origin);
      Vec3 const vc = Sub(face.vertices[p + 1], origin);
      double const a[3]{va.x, va.y, va.z};
      double const b[3]{vb.x, vb.y, vb.z};
      double const c[3]{vc.x, vc.y, vc.z};
      double const tetra = Dot(va, Cross(vb, vc)) / 6.0;
      signed_volume += tetra;
      double const sum[3]{a[0] + b[0] + c[0], a[1] + b[1] + c[1],
                          a[2] + b[2] + c[2]};
      for (int d = 0; d < 3; ++d) {
        first[d] += tetra * sum[d] / 4.0;
      }
      int entry = 0;
      for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
          second[entry++] +=
              tetra *
              (sum[i] * sum[j] + a[i] * a[j] + b[i] * b[j] + c[i] * c[j]) /
              20.0;
        }
      }
    }
  }
  if (signed_volume == 0.0) {
    return;
  }
  double const orientation = signed_volume > 0.0 ? 1.0 : -1.0;
  double const shift_values[3]{shift.x, shift.y, shift.z};
  result.swept_volume = orientation * signed_volume;
  for (int d = 0; d < 3; ++d) {
    result.swept_first[d] =
        orientation * (first[d] + signed_volume * shift_values[d]);
  }
  int entry = 0;
  for (int i = 0; i < 3; ++i) {
    for (int j = i; j < 3; ++j) {
      result.swept_second[entry] =
          orientation * (second[entry] - first[i] * first[j] / signed_volume);
      ++entry;
    }
  }
}

AMREX_GPU_DEVICE bool MakeSweptPolyhedron(ReflectedMomentJob const& job,
                                          Scratch& scratch, Vec3 sweep,
                                          Vec3 source_lower) noexcept {
  Polyhedron& initial = scratch.poly[0];
  initial.count = 0;
  Face& near_face = initial.faces[initial.count++];
  near_face.count = job.vertex_count;
  Face& far_face = initial.faces[initial.count++];
  far_face.count = job.vertex_count;
  for (int p = 0; p < job.vertex_count; ++p) {
    near_face.vertices[p] = Load(job.vertices[p]);
    far_face.vertices[p] = Add(near_face.vertices[p], sweep);
  }
  for (int p = 0; p < job.vertex_count; ++p) {
    int const next = (p + 1) % job.vertex_count;
    Face side;
    side.count = 4;
    side.vertices[0] = near_face.vertices[p];
    side.vertices[1] = near_face.vertices[next];
    side.vertices[2] = far_face.vertices[next];
    side.vertices[3] = far_face.vertices[p];
    if (Length(Cross(Sub(side.vertices[1], side.vertices[0]),
                     Sub(side.vertices[2], side.vertices[0]))) != 0.0) {
      initial.faces[initial.count++] = side;
    }
  }
  Vec3 const prism_center = Add(Load(job.centroid), Scale(sweep, 0.5));
  for (int f = 0; f < initial.count; ++f) {
    Face& face = initial.faces[f];
    Vec3 const normal = Cross(Sub(face.vertices[1], face.vertices[0]),
                              Sub(face.vertices[2], face.vertices[0]));
    Vec3 center{};
    for (int v = 0; v < face.count; ++v) {
      center = Add(center, face.vertices[v]);
    }
    center = Scale(center, 1.0 / face.count);
    if (Dot(normal, Sub(center, prism_center)) < 0.0) {
      for (int left = 0, right = face.count - 1; left < right;
           ++left, --right) {
        Vec3 const point = face.vertices[left];
        face.vertices[left] = face.vertices[right];
        face.vertices[right] = point;
      }
    }
  }
  double max_width =
      fmax(job.cell_size[0], fmax(job.cell_size[1], job.cell_size[2]));
  double const tolerance = max_width * 1.0e-12;
  Polyhedron* current = &scratch.poly[0];
  Polyhedron* next = &scratch.poly[1];
  for (int d = 0; d < 3; ++d) {
    for (int side = 0; side < 2; ++side) {
      Vec3 const normal = Axis(d, side == 0 ? 1.0 : -1.0);
      double const offset =
          side == 0 ? Component(source_lower, d)
                    : -Component(source_lower, d) - job.cell_size[d];
      if (!Clip(*current, *next, normal, offset, tolerance)) {
        return false;
      }
      Polyhedron* const swap = current;
      current = next;
      next = swap;
      if (current->count == 0) {
        scratch.poly[0].count = 0;
        return true;
      }
    }
  }
  if (current != &scratch.poly[0]) {
    Copy(*current, scratch.poly[0]);
  }
  return true;
}

AMREX_GPU_DEVICE void EvaluateOne(ReflectedMomentJob const& job,
                                  ReflectedMomentResult& result,
                                  Scratch& scratch) noexcept {
  result = {};
  if (job.vertex_count < 3 || job.vertex_count > 9) {
    result.needs_reference = 1;
    return;
  }
  Vec3 const source_lower = Load(job.source_lower);
  Vec3 const normal = Load(job.normal);
  Vec3 const sweep{-job.direction[0] * job.cell_size[0],
                   -job.direction[1] * job.cell_size[1],
                   -job.direction[2] * job.cell_size[2]};
  if (!MakeSweptPolyhedron(job, scratch, sweep, source_lower)) {
    result.needs_reference = 1;
    return;
  }
  Polyhedron& source = scratch.poly[0];
  if (source.count == 0) {
    return;
  }
  SweptMoments(source, source_lower, result);
  for (int f = 0; f < source.count; ++f) {
    Face& face = source.faces[f];
    for (int v = 0; v < face.count; ++v) {
      face.vertices[v] = Sub(face.vertices[v], source_lower);
    }
  }
  double const projected_sweep = Dot(normal, sweep);
  if (!(projected_sweep > 0.0)) {
    result.needs_reference = 1;
    return;
  }
  Vec3 const wall_local = Sub(Load(job.vertices[0]), source_lower);
  double const wall_projection = Dot(normal, wall_local);
  double const max_width =
      fmax(job.cell_size[0], fmax(job.cell_size[1], job.cell_size[2]));
  double const tolerance = 64.0 * machine_epsilon * max_width;
  int target_index = 0;
  for (int dz = job.direction[2] == 0 ? 0 : -1;
       dz <= (job.direction[2] == 0 ? 0 : 1); ++dz) {
    for (int dy = job.direction[1] == 0 ? 0 : -1;
         dy <= (job.direction[1] == 0 ? 0 : 1); ++dy) {
      for (int dx = job.direction[0] == 0 ? 0 : -1;
           dx <= (job.direction[0] == 0 ? 0 : 1); ++dx) {
        int const shift[3]{dx, dy, dz};
        Copy(source, scratch.poly[1]);
        Polyhedron* current = &scratch.poly[1];
        Polyhedron* next = &scratch.poly[2];
        for (int d = 0; d < 3 && current->count != 0; ++d) {
          Vec3 const row =
              Sub(Axis(d, 1.0),
                  Scale(normal, 2.0 * Component(sweep, d) / projected_sweep));
          double const reflected_offset =
              Component(sweep, d) +
              2.0 * Component(sweep, d) * wall_projection / projected_sweep;
          double const target_lower = shift[d] * job.cell_size[d];
          bool changed = false;
          if (!ClipClassified(*current, *next, row,
                              target_lower - reflected_offset, tolerance,
                              changed)) {
            result.needs_reference = 1;
            return;
          }
          if (changed) {
            Polyhedron* const swap = current;
            current = next;
            next = swap;
          }
          if (current->count == 0) {
            break;
          }
          Vec3 const opposite = Scale(row, -1.0);
          if (!ClipClassified(*current, *next, opposite,
                              -(shift[d] + 1) * job.cell_size[d] +
                                  reflected_offset,
                              tolerance, changed)) {
            result.needs_reference = 1;
            return;
          }
          if (changed) {
            Polyhedron* const swap = current;
            current = next;
            next = swap;
          }
        }
        double volume = 0.0;
        Vec3 centroid{};
        Measure(*current, volume, centroid);
        result.target_volume[target_index] = volume;
        if (volume != 0.0) {
          Vec3 const physical = Add(centroid, source_lower);
          result.target_centroid[target_index][0] = physical.x;
          result.target_centroid[target_index][1] = physical.y;
          result.target_centroid[target_index][2] = physical.z;
          if (!amrex::Math::isfinite(physical.x) ||
              !amrex::Math::isfinite(physical.y) ||
              !amrex::Math::isfinite(physical.z)) {
            result.needs_reference = 1;
            return;
          }
        }
        if (!amrex::Math::isfinite(volume)) {
          result.needs_reference = 1;
          return;
        }
        ++target_index;
      }
    }
  }
  if (!amrex::Math::isfinite(result.swept_volume)) {
    result.needs_reference = 1;
  }
  for (double const value : result.swept_first) {
    if (!amrex::Math::isfinite(value)) {
      result.needs_reference = 1;
    }
  }
  for (double const value : result.swept_second) {
    if (!amrex::Math::isfinite(value)) {
      result.needs_reference = 1;
    }
  }
}

} // namespace

std::vector<ReflectedMomentResult>
EvaluateReflectedMoments(std::vector<ReflectedMomentJob> const& jobs) {
  static_assert(std::is_trivially_copyable_v<ReflectedMomentJob>);
  static_assert(std::is_trivially_copyable_v<ReflectedMomentResult>);
  std::vector<ReflectedMomentResult> results(jobs.size());
  if (jobs.empty()) {
    return results;
  }
#ifdef AMREX_USE_GPU
  std::size_t const capacity = std::min(batch_size, jobs.size());
  amrex::Gpu::DeviceVector<ReflectedMomentJob> device_jobs(capacity);
  amrex::Gpu::DeviceVector<ReflectedMomentResult> device_results(capacity);
  amrex::Gpu::DeviceVector<Scratch> device_scratch(capacity);
  auto* const job_data = device_jobs.dataPtr();
  auto* const result_data = device_results.dataPtr();
  auto* const scratch_data = device_scratch.dataPtr();
  for (std::size_t first = 0; first < jobs.size(); first += capacity) {
    std::size_t const count = std::min(capacity, jobs.size() - first);
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, jobs.begin() + first,
                     jobs.begin() + first + count, device_jobs.begin());
    amrex::ParallelFor(
        static_cast<int>(count), [=] AMREX_GPU_DEVICE(int index) noexcept {
          EvaluateOne(job_data[index], result_data[index], scratch_data[index]);
        });
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, device_results.begin(),
                     device_results.begin() + count, results.begin() + first);
  }
#else
  std::vector<Scratch> thread_scratch(omp_get_max_threads());
#pragma omp parallel for schedule(static)
  for (std::int64_t index = 0; index < static_cast<std::int64_t>(jobs.size());
       ++index) {
    EvaluateOne(jobs[index], results[index],
                thread_scratch[omp_get_thread_num()]);
  }
#endif
  return results;
}

} // namespace lbm3d::preprocess
