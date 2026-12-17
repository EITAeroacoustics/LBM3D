// Static permeable 3D surface. Adapted from EITFWH 93e6c21,
// Farrasat1A::{CalTimeDelayAtStep,CalSourceTerms,InterpTimeDerivative,CalTimeSignal}.
// The coordinate system is the inertial frame of the LBM3D V1 sampler.
#include "Farassat.H"
#include <array>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <cstddef>
#include <vector>

namespace {
using Vector = std::array<double, 3>;
double Dot(Vector const& a, Vector const& b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
Vector Read(double const* values) { return {values[0], values[1], values[2]}; }
Vector Add(Vector a, double factor, Vector const& b) {
  for (int i = 0; i < 3; ++i)
    a[i] += factor * b[i];
  return a;
}
struct Source {
  double mass{};
  Vector force{};
};
Source Terms(double const* sample, Vector const& normal, Vector const& stream,
             double density) {
  auto velocity = Read(sample + 1);
  double flux = sample[0] * Dot(velocity, normal);
  double pressure = (sample[0] - density) / 3.;
  return {flux - density * Dot(stream, normal),
          Add(Add({}, pressure, normal), flux, Add(velocity, -1., stream))};
}
Source ReadSource(double const* row) { return {row[0], Read(row + 1)}; }
struct Ray {
  Vector normal, direction;
  double far, near, convection, delay;
};
Ray Propagate(double const* face, Vector observer, Vector mach, double squared,
              double beta, double sound) {
  auto normal = Read(face + 3);
  auto displacement = Add(observer, -1., Read(face));
  double projection = Dot(mach, displacement);
  double distance =
      (projection + std::sqrt(projection * projection +
                              beta * Dot(displacement, displacement))) /
      beta;
  if (!(distance > 0.) || !std::isfinite(distance))
    throw std::runtime_error("invalid receiver distance");
  double delay = distance / sound;
  auto direction = Add(mach, 1. / distance, displacement);
  double radial = Dot(mach, direction);
  double factor = 1. / (1. - radial);
  double far = face[6] / (4. * std::acos(-1.)) * factor * factor / distance;
  double near = far / distance;
  double convection = (radial - squared) * factor;

  return {normal, direction, far, near, convection, delay};
}
} // namespace

void eit::PrepareSources(std::size_t panels, std::size_t frames, double density,
                         double const* stream_data, double const* geometry,
                         double* values) {
  auto stream = Read(stream_data);
  for (std::size_t t = 0; t < frames; ++t)
    for (std::size_t i = 0; i < panels; ++i) {
      auto row = values + 4 * (t * panels + i);
      auto source = Terms(row, Read(geometry + 7 * i + 3), stream, density);
      row[0] = source.mass;
      for (int d = 0; d < 3; ++d)
        row[1 + d] = source.force[d];
    }
}

namespace eit {
// One observer and one contiguous time block. Geometry columns are
// centroid[3], unit normal[3], EB2 area. Include the stencil overlap.
// Return the extrema separately so preflight uses the same propagation law.
template <bool prepared>
static int ComputeBlock(std::size_t panels, std::size_t frames,
                        std::size_t offset, std::size_t total, double dt,
                        double sound, double density, double const* stream_data,
                        double const* observer_data, double const* geometry,
                        double const* samples, double* bounds, double* result,
                        Scheme scheme) try {
  auto stream = Read(stream_data);
  auto observer = Read(observer_data);
  auto mach = Add({}, -1. / sound, stream);
  double squared = Dot(mach, mach);
  double beta = 1. - squared;
  if (!(beta > 0.) || frames > total || offset > total - frames)
    return 1;
  auto stencil = Difference(scheme);
  int width = stencil.before + stencil.after;
  struct Radiation {
    Vector normal, direction;
    double far, near, convection;
    std::size_t lag;
    double fraction;
  };
  std::vector<Radiation> rays;
  if (frames)
    rays.reserve(panels);
  for (std::size_t panel = 0; panel < panels; ++panel) {
    auto face = geometry + 7 * panel;
    auto ray = Propagate(face, observer, mach, squared, beta, sound);
    double delay = ray.delay;
    if (!frames) {
      if (panel == 0 || delay < bounds[0])
        bounds[0] = delay;
      if (panel == 0 || delay > bounds[1])
        bounds[1] = delay;
      continue;
    }
    double shift = (delay - bounds[0]) / dt;
    if (!(shift >= 0. && shift < double(total)))
      return 3;
    auto lag = static_cast<std::size_t>(shift);
    double fraction = shift - lag;
    rays.push_back({ray.normal, ray.direction, ray.far, ray.near,
                    ray.convection, lag, fraction});
  }
  if (!frames)
    return 0;
  // Accumulate in emission-time then panel order regardless of HDF5 batch
  // length. One receiver is processed at a time.
  // Read the overlap directly instead of building a five-frame ring
  // for every observer. Preserve emission order and newest-first summation.
  for (std::size_t t = width; t < frames; ++t) {
    for (std::size_t panel = 0; panel < panels; ++panel) {
      auto const& [normal, direction, far, near, convection, lag, fraction] =
          rays[panel];
      auto prior_at = [&](std::size_t j) {
        auto row = samples + 4 * ((t - j) * panels + panel);
        if constexpr (prepared)
          return ReadSource(row);
        else
          return Terms(row, normal, stream, density);
      };
      Source derivative{};
      for (int j = 0; j <= width; ++j) {
        auto prior = prior_at(j);
        derivative.mass += stencil.weights[j] * prior.mass;
        derivative.force =
            Add(derivative.force, stencil.weights[j], prior.force);
      }
      // S1 + S2 and S3 + S4 + S5. Project before summing across the surface.
      auto center = prior_at(stencil.after);
      double thickness =
          far * derivative.mass / dt + near * sound * convection * center.mass;
      double load = Dot(center.force, direction);
      double loading =
          far * Dot(derivative.force, direction) / (sound * dt) +
          near * ((1. + convection) * load - Dot(center.force, mach));
      auto left = offset + t - stencil.after + lag;
      for (std::size_t side = 0; side < 2 && left + side < total; ++side) {
        double weight = side ? fraction : 1. - fraction;
        result[2 * (left + side)] += weight * thickness;
        result[2 * (left + side) + 1] += weight * loading;
      }
    }
  }
  return 0;
} catch (std::exception const&) {
  return 4;
}

int Block(std::size_t panels, std::size_t frames, std::size_t offset,
          std::size_t total, double dt, double sound, double const* stream,
          double const* observer, double const* geometry, double const* sources,
          double* bounds, double* result, Scheme scheme) {
  return ComputeBlock<true>(panels, frames, offset, total, dt, sound, 0.,
                            stream, observer, geometry, sources, bounds, result,
                            scheme);
}
} // namespace eit

// Central4 Python comparison driver.
extern "C" int Integrate(std::size_t panels, std::size_t frames,
                         std::size_t offset, std::size_t total, double dt,
                         double sound, double density,
                         double const* stream_data, double const* observer_data,
                         double const* geometry, double const* samples,
                         double* bounds, double* result) {
  return eit::ComputeBlock<false>(
      panels, frames, offset, total, dt, sound, density, stream_data,
      observer_data, geometry, samples, bounds, result, eit::Scheme::Central4);
}

// EITFWH CalFreqSpectra, evaluated at requested DFT bins. Transform the
// nonlinear surface sources, not the sampled density and velocity separately.
// Linearity in the sources permits summing partial spectra across H5 volumes.
void eit::Spectrum(std::size_t panels, std::size_t frames, std::size_t offset,
                   std::size_t total, double dt, double sound,
                   double const* stream_data, double const* observer_data,
                   double const* geometry, double const* samples,
                   std::vector<std::int64_t> const& bins, double* result,
                   std::complex<double>* phases, bool initialize) {
  using Complex = std::complex<double>;
  auto stream = Read(stream_data), observer = Read(observer_data);
  auto mach = Add({}, -1. / sound, stream);
  double squared = Dot(mach, mach);
  std::vector<Ray> rays;
  rays.reserve(panels);
  for (std::size_t i = 0; i < panels; ++i)
    rays.push_back(Propagate(geometry + 7 * i, observer, mach, squared,
                             1. - squared, sound));
  std::vector<Complex> weights(frames);
  for (std::size_t k = 0; k < bins.size(); ++k) {
    auto bin = std::size_t(bins[k]);
    double angle = 2. * std::acos(-1.) * bin / total;
    double omega = angle / dt;
    Complex derivative(0., omega);
    double scale = (bin == 0 || 2 * bin == total ? 1. : 2.) / total;
    // Phase origin is the first authorized sample, including for a restart.
    for (std::size_t t = 0; t < frames; ++t)
      weights[t] = std::polar(scale, -angle * (offset + t));
    Complex thickness{}, loading{};
    for (std::size_t i = 0; i < panels; ++i) {
      auto const& ray = rays[i];
      Complex mass{}, radial{}, along_mach{};
      for (std::size_t t = 0; t < frames; ++t) {
        auto value = ReadSource(samples + 4 * (t * panels + i));
        mass += weights[t] * value.mass;
        radial += weights[t] * Dot(value.force, ray.direction);
        along_mach += weights[t] * Dot(value.force, mach);
      }
      auto index = k * panels + i;
      auto delay = phases && !initialize ? phases[index]
                                         : std::polar(1., -omega * ray.delay);
      if (phases && initialize)
        phases[index] = delay;
      thickness += delay *
                   (ray.far * derivative + ray.near * sound * ray.convection) *
                   mass;
      loading +=
          delay * (ray.far * derivative * radial / sound +
                   ray.near * ((1. + ray.convection) * radial - along_mach));
    }
    result[4 * k] += thickness.real();
    result[4 * k + 1] += thickness.imag();
    result[4 * k + 2] += loading.real();
    result[4 * k + 3] += loading.imag();
  }
}
