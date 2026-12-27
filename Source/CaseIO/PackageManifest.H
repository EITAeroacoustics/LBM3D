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

namespace lbm3d::case_io::detail {

// Only the I/O rank visits these small metadata files. The archive readers
// still verify the distributed indexes and each owned block on actual read.
inline std::string
PackageManifest(std::string const& directory, int levels, bool eb, bool sponge,
                std::string const& version, LoadedCasePackage const* reading,
                std::array<std::uint64_t, 3>* wall = nullptr) {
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
  bind("Header");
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
            reading ? &LevelBoxes(*reading, level) : nullptr);
    if (eb) {
      auto const base = "Level" + std::to_string(level) + "/";
      auto const support = archive(base + "Surfels");
      auto const facets =
          std::filesystem::exists(directory + "/" + base + "SurfelFacets")
              ? archive(base + "SurfelFacets")
              : 0;
      if (wall && level == levels - 1)
        *wall = {facets, support, 0};
      if (vismf && !reading)
        Sync(directory + "/" + base, true);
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
    if (wall)
      (*wall)[2] = prepared;
    if (prepared)
      archive("SurfaceSupportV2");
  }
  if (sponge)
    archive("SpongeStrength", 1,
            reading ? &reading->sponge_layout.boxes : nullptr);
  return out.str();
}
} // namespace lbm3d::case_io::detail
#endif
