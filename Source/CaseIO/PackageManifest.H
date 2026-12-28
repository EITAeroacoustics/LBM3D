#ifndef LBM3D_PACKAGE_MANIFEST_H_
#define LBM3D_PACKAGE_MANIFEST_H_

#include "ArchiveSync.H"
#include "CasePackage.H"
#include "FieldArchive.H"
#include "CasePackagePrivate.H"
#include <NumericalModel.H>
#include <array>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>

namespace lbm3d::case_io::detail {

// Reader-only bindings. Borrow the input buffer only during manifest
// validation.
struct ManifestRead {
  LoadedCasePackage const& package;
  std::string_view header;
  std::uint64_t facets = 0, support = 0, static_identity = 0;
  bool prepared = false;
};

// Only the I/O rank visits these small metadata files. The archive readers
// still verify the distributed indexes and each owned block on actual read.
inline std::string PackageManifest(std::string const& directory, int levels,
                                   bool eb, bool sponge,
                                   std::string const& version,
                                   ManifestRead* reading) {
  std::ostringstream out;
  bool const vismf = version == case_version_vismf;
  out << version << " levels=" << levels << " eb2=" << eb
      << " sponge=" << sponge;
  if (levels > 1)
    out << " " << NumericalModel::refinement;
  out << (vismf ? " storage=vismf records=mpio\n" : " storage=mpio\n");
  auto bind = [&](std::string const& name, bool synced = false) {
    auto const path = directory + "/" + name;
    if (vismf && !reading && !synced)
      Sync(path);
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
    out << name << " " << hash << '\n';
    return hash;
  };
  if (reading) {
    // Verify exactly the parsed bytes, without AMReX's trailing NUL.
    auto const header = reading->header;
    out << "Header "
        << Digest(header.data(), header.size(), Digest("Header", 6)) << '\n';
  } else {
    bind("Header");
  }
  // The AA identity XORs exactly the path-prefixed hashes of EB2, each
  // fluid-volume archive and the sponge. It excludes initial fields and facets.
  std::uint64_t static_identity = 0;
  auto archive = [&](std::string const& name, int components = 0,
                     amrex::BoxArray const* expected = nullptr) {
    auto const hash = bind(name + "/Identity", vismf && components);
    auto const folder = directory + "/" + name;
    if (vismf && components) {
      if (reading)
        CheckNativeField(folder, components, *expected);
      return hash;
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !std::filesystem::exists(folder + "/Data_H"),
        "Mixed case archive: " + folder);
    auto const path = folder + "/Blocks.h5";
    std::error_code error;
    bool const readable = std::filesystem::is_regular_file(path, error) &&
                          std::filesystem::file_size(path, error) > 0 && !error;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        readable, "Missing HDF5 case archive or empty file: " + path);
    CheckBlockArchive(path, reading != nullptr);
    if (vismf && !reading) {
      Sync(path);
      Sync(folder, true);
    }
    return hash;
  };
  for (int level = 0; level < levels; ++level) {
    archive(InitialMacrosName(level), 4,
            reading ? &LevelBoxes(reading->package, level) : nullptr);
    if (eb) {
      auto const base = "Level" + std::to_string(level) + "/";
      auto const support = archive(base + "Surfels");
      auto const facets =
          std::filesystem::exists(directory + "/" + base + "SurfelFacets")
              ? archive(base + "SurfelFacets")
              : 0;
      static_identity ^= support;
      if (reading && level == levels - 1) {
        reading->facets = facets;
        reading->support = support;
      }
      if (vismf && !reading)
        Sync(directory + "/" + base, true);
    }
  }
  if (eb) {
    static_identity ^= archive("EB2");
    bind("EbWork");
    bind("EbRoutes");
    bind("EbSamples");
    // Geometry without a usable native stencil remains valid for flow only.
    bool const prepared =
        std::filesystem::exists(directory + "/SurfaceSupportV2");
    if (reading)
      reading->prepared = prepared;
    if (prepared)
      archive("SurfaceSupportV2");
  }
  if (sponge)
    static_identity ^=
        archive("SpongeStrength", 1,
                reading ? &reading->package.sponge_layout.boxes : nullptr);
  if (reading)
    reading->static_identity = static_identity;
  return out.str();
}
} // namespace lbm3d::case_io::detail
#endif
