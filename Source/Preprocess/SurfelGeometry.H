#ifndef LBM3D_PREPROCESS_SURFEL_GEOMETRY_H_
#define LBM3D_PREPROCESS_SURFEL_GEOMETRY_H_

#include "SurfelTypes.H"

#include <vector>

namespace lbm3d::preprocess {

struct VoxelBox {
  Point3 lower;
  Point3 upper;
};

struct ClippedSurfel {
  std::vector<Point3> vertices;
  Point3 centroid{};
  Point3 normal{};
  double area = 0.0;
};

struct VolumeMoment {
  double volume = 0.0;
  Point3 centroid{};
};

// Preserve the input triangle's orientation. Grid-face facets belong to the
// voxel on the face's upper side. A zero-area intersection has an empty
// vertex list; callers check the original surface's validity separately.
ClippedSurfel ClipTriangleToVoxel(Triangle const& triangle,
                                  VoxelBox const& voxel);

// Volume shared by a fluid-side swept Surfel prism and a target voxel. The
// sweep is -c_q*dt for particles approaching the surface along c_q.
double SweptSurfelVoxelOverlap(ClippedSurfel const& surfel, Point3 const& sweep,
                               VoxelBox const& voxel);
VolumeMoment SweptSurfelVoxelMoment(ClippedSurfel const& surfel,
                                    Point3 const& sweep, VoxelBox const& voxel);

// Source-space volume and centroid of the swept overlap whose reflected
// endpoints lie in target_voxel. The sweep is -c_q*dt; target cells partition
// SweptSurfelVoxelMoment for a planar facet.
VolumeMoment ReflectedSurfelVoxelMoment(ClippedSurfel const& surfel,
                                        Point3 const& sweep,
                                        VoxelBox const& source_voxel,
                                        VoxelBox const& target_voxel);

// Intersection volume for a closed, consistently outward-oriented convex
// triangle mesh. General nonconvex solids require a separate method.
double ConvexSolidVoxelVolume(std::vector<Triangle> const& surface,
                              VoxelBox const& voxel);
VolumeMoment ConvexSolidVoxelMoment(std::vector<Triangle> const& surface,
                                    VoxelBox const& voxel);
// Integrate the fluid complement directly. Subtracting a nearly full solid
// moment from the voxel moment loses the centroid of a thin fluid cut cell.
VolumeMoment ConvexFluidVoxelMoment(std::vector<Triangle> const& surface,
                                    VoxelBox const& voxel);

// A closed, consistently outward-oriented mesh may be nonconvex. Its
// intersection moment is the signed sum of tetrahedra from origin to each
// triangle. Choose origin near the object to limit cancellation.
VolumeMoment ClosedSolidVoxelMoment(std::vector<Triangle> const& surface,
                                    VoxelBox const& voxel,
                                    Point3 const& origin);

} // namespace lbm3d::preprocess

#endif
