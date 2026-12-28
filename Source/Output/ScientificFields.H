#ifndef LBM3D_SCIENTIFIC_FIELDS_H_
#define LBM3D_SCIENTIFIC_FIELDS_H_

#include <SeriesScalar.H>
#include <array>
#include <cstddef>

namespace lbm3d {
enum class FieldLifetime { Static, PerFrame };
enum class FieldAssociation { Cell, Node };
struct FieldDescriptor {
  char const* name;
  series::Scalar type;
  int components;
  FieldLifetime lifetime;
  FieldAssociation association = FieldAssociation::Cell;
};

// Plane and volume sample the same AMReX cell fields. Keep the schema
// independent of storage order and the output format.
struct GridFields {
  FieldDescriptor density{"rho", series::Scalar::Float64, 1,
                          FieldLifetime::PerFrame};
  FieldDescriptor velocity{"velocity", series::Scalar::Float64, 3,
                           FieldLifetime::PerFrame};
  FieldDescriptor fraction{"fluid_fraction", series::Scalar::Float64, 1,
                           FieldLifetime::Static};
  FieldDescriptor kind{"cell_kind", series::Scalar::UInt8, 1,
                       FieldLifetime::Static};
  FieldDescriptor valid{"fluid_valid", series::Scalar::UInt8, 1,
                        FieldLifetime::Static};
  FieldDescriptor level{"refinement_level", series::Scalar::Int32, 1,
                        FieldLifetime::Static};
  FieldDescriptor width{"cell_width", series::Scalar::Float64, 1,
                        FieldLifetime::Static};

  // VTK's AMReX reader interprets each "_x" suffix as an entire vector.
  // Use unambiguous scalar names for the three Cartesian components.
  constexpr std::array<char const*, 9> ComponentNames() const {
    return {density.name, "ux",       "uy",       "uz",      fraction.name,
            kind.name,    valid.name, level.name, width.name};
  }

  // Select one column at a time from a cell. Each layout controls traversal,
  // masking and file order, but neither reinterprets the physical moments.
  static constexpr auto Density = [](auto const& m, auto emit) { emit(m.rho); };
  static constexpr auto Velocity = [](auto const& m, auto emit) {
    emit(m.ux, m.uy, m.uz);
  };
  static constexpr auto Fraction = [](auto const& mask, auto emit) {
    emit(mask.fraction);
  };
  static constexpr auto Kind = [](auto const& mask, auto emit) {
    emit(mask.kind);
  };
  static constexpr auto Valid = [](auto const& mask, auto emit) {
    emit(mask.kind >= 2);
  };
  static constexpr auto Level = [](int lev, auto const&, auto emit) {
    emit(lev);
  };
  static constexpr auto Width = [](int, auto const& geometry, auto emit) {
    emit(geometry.CellSize(0));
  };

  // The caller supplies already masked moments at the requested time layer.
  template <class Moments, class Mask, class Geometry>
  static constexpr std::array<double, 9> Components(Moments const& moments,
                                                    Mask const& mask, int lev,
                                                    Geometry const& geometry) {
    std::array<double, 9> values{};
    std::size_t next = 0;
    auto emit = [&](auto... x) { ((values[next++] = double(x)), ...); };
    Density(moments, emit);
    Velocity(moments, emit);
    Fraction(mask, emit);
    Kind(mask, emit);
    Valid(mask, emit);
    Level(lev, geometry, emit);
    Width(lev, geometry, emit);
    return values;
  }
};
} // namespace lbm3d
#endif
