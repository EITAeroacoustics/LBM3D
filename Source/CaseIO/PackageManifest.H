#ifndef LBM3D_PACKAGE_MANIFEST_H_
#define LBM3D_PACKAGE_MANIFEST_H_

#include "BlockArchive.H"
#include "CasePackagePrivate.H"
#include <NumericalModel.H>
#include <array>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <utility>

namespace lbm3d::case_io::detail {

// Only the I/O rank visits these small metadata files. The archive readers
// still verify the distributed indexes and each owned block on actual read.
struct Manifest {
  std::string contents;
  Driver driver;
};
inline Manifest PackageManifest(std::string const& directory, int levels,
                                bool eb, bool sponge, bool reading,
                                std::uint64_t* facets = nullptr,
                                std::uint64_t* support = nullptr,
                                std::uint64_t* native = nullptr) {
  std::ostringstream out;
  out << case_version_v24 << " levels=" << levels << " eb2=" << eb
      << " sponge=" << sponge;
  if (levels > 1)
    out << " " << NumericalModel::refinement;
  out << '\n';
  auto bind = [&](std::string const& name) {
    auto const path = directory + "/" + name;
    std::ifstream file(path, std::ios::binary);
    std::array<char, 65536> bytes;
    auto hash = Digest(name.data(), name.size());
    while (file) {
      file.read(bytes.data(), bytes.size());
      hash = Digest(bytes.data(), file.gcount(), hash);
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(file.eof() && !file.bad(),
                                     "Cannot read package metadata " + path +
                                         ". Regenerate the case package.");
    if (facets || support) {
      auto base = "Level" + std::to_string(levels - 1) + "/";
      if (facets && name == base + "SurfelFacets/Identity")
        *facets = hash;
      if (support && name == base + "Surfels/Identity")
        *support = hash;
    }
    out << name << " " << hash << '\n';
  };
  bind("Header");
  std::optional<Driver> storage;
  auto archive = [&](std::string const& name) {
    bind(name + "/Identity");
    auto const path = directory + "/" + name + "/Blocks.h5";
    std::error_code error;
    bool const readable = std::filesystem::is_regular_file(path, error) &&
                          std::filesystem::file_size(path, error) > 0 && !error;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        readable, "Missing HDF5 case archive or empty file: " + path);
    auto const driver = BlockArchiveDriver(path, reading);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!storage || *storage == driver,
                                     "Mixed HDF5 storage in case Manifest: " +
                                         path);
    storage = driver;
  };
  for (int level = 0; level < levels; ++level) {
    archive(level ? "InitialMacros_" + std::to_string(level) : "InitialMacros");
    if (eb) {
      auto const base = "Level" + std::to_string(level) + "/";
      archive(base + "Surfels");
      if (std::filesystem::exists(directory + "/" + base + "SurfelFacets"))
        archive(base + "SurfelFacets");
    }
  }
  if (eb) {
    archive("EB2");
    bind("EbWork");
    bind("EbRoutes");
    bind("EbSamples");
    // Geometry without a usable native stencil remains valid for flow only.
    bool const prepared =
        std::filesystem::exists(directory + "/SurfaceSupportV2");
    if (native)
      *native = prepared;
    if (prepared)
      archive("SurfaceSupportV2");
  }
  if (sponge)
    archive("SpongeStrength");
  // Preserve original V24 Subfiling seals and all per-archive identities.
  auto manifest = out.str();
  if (storage == Driver::Mpio)
    manifest.insert(manifest.find('\n'), " storage=mpio");
  return {std::move(manifest), storage.value()};
}
} // namespace lbm3d::case_io::detail
#endif
