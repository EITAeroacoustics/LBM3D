#ifndef LBM3D_PACKAGE_MANIFEST_H_
#define LBM3D_PACKAGE_MANIFEST_H_

#include "BlockArchive.H"
#include <NumericalModel.H>
#include <array>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

namespace lbm3d::case_io::detail {

// Only the I/O rank visits these small metadata files. The archive readers
// still verify the distributed indexes and each owned block on actual read.
inline std::string PackageManifest(std::string const& directory,
                                   std::string const& layout, int levels,
                                   bool eb, bool sponge) {
  std::ostringstream out;
  // Only EB2 packages have the extra immutable work table. Keep other
  // manifests byte-compatible with V21.
  out << (eb ? "LBM3D_CASE_V22" : "LBM3D_CASE_V21") << " layout=" << layout
      << " levels=" << levels << " eb2=" << eb << " sponge=" << sponge;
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
    out << name << " " << hash << '\n';
  };
  bind("Header");
  auto archive = [&](std::string const& name) {
    bind(name + "/Identity");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::filesystem::is_regular_file(directory + "/" + name + "/Blocks.h5"),
        "Missing HDF5 case archive " + name);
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
  }
  if (sponge)
    archive("SpongeStrength");
  return out.str();
}
} // namespace lbm3d::case_io::detail
#endif
