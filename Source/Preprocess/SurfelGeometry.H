#ifndef LBM3D_PREPROCESS_SURFEL_GEOMETRY_H_
#define LBM3D_PREPROCESS_SURFEL_GEOMETRY_H_

#include "SurfelTypes.H"
#include "SurfelTolerances.H"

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

struct SymmetricSecondMoment {
  double xx = 0.0;
  double xy = 0.0;
  double xz = 0.0;
  double yy = 0.0;
  double yz = 0.0;
  double zz = 0.0;
};

struct SweptVolumeMoments {
  double volume = 0.0;
  Point3 first_moment{};
  SymmetricSecondMoment central_second_moment{};
};

// Preserve the input triangle's orientation. Grid-face facets belong to the
// voxel on the face's upper side. A zero-area intersection has an empty
// vertex list; callers check the original surface's validity separately.
ClippedSurfel ClipTriangleToVoxel(Triangle const& triangle,
                                  VoxelBox const& voxel,
                                  SurfelTolerances const& tolerances = {});

// Volume shared by a fluid-side swept Surfel prism and a target voxel. The
// sweep is -c_q*dt for particles approaching the surface along c_q.
double SweptSurfelVoxelOverlap(ClippedSurfel const& surfel, Point3 const& sweep,
                               VoxelBox const& voxel,
                               SurfelTolerances const& tolerances = {});
VolumeMoment SweptSurfelVoxelMoment(ClippedSurfel const& surfel,
                                    Point3 const& sweep, VoxelBox const& voxel,
                                    SurfelTolerances const& tolerances = {});
// Volume and first moment over the source support, where
// r = position - source_voxel.lower. Its centroid is source_voxel.lower plus
// first_moment / volume. The six second-moment entries integrate
// (position - support_centroid)(position - support_centroid)^T. This centered
// form retains accuracy for very thin supports.
SweptVolumeMoments
SweptSurfelVoxelMoments(ClippedSurfel const& surfel, Point3 const& sweep,
                        VoxelBox const& source_voxel,
                        SurfelTolerances const& tolerances = {});

// Source-space volume and centroid of the swept overlap whose reflected
// endpoints lie in target_voxel. The sweep is -c_q*dt; target cells partition
// SweptSurfelVoxelMoment for a planar facet.
VolumeMoment
ReflectedSurfelVoxelMoment(ClippedSurfel const& surfel, Point3 const& sweep,
                           VoxelBox const& source_voxel,
                           VoxelBox const& target_voxel,
                           SurfelTolerances const& tolerances = {});

// Intersection volume for a closed, consistently outward-oriented convex
// triangle mesh. General nonconvex solids require a separate method.
double ConvexSolidVoxelVolume(std::vector<Triangle> const& surface,
                              VoxelBox const& voxel,
                              SurfelTolerances const& tolerances = {});
VolumeMoment ConvexSolidVoxelMoment(std::vector<Triangle> const& surface,
                                    VoxelBox const& voxel,
                                    SurfelTolerances const& tolerances = {});
// Integrate the fluid complement directly. Subtracting a nearly full solid
// moment from the voxel moment loses the centroid of a thin fluid cut cell.
VolumeMoment ConvexFluidVoxelMoment(std::vector<Triangle> const& surface,
                                    VoxelBox const& voxel);
VolumeMoment ConvexFluidVoxelMoment(std::vector<SurfaceTriangle> const& surface,
                                    VoxelBox const& voxel);

// A closed, consistently outward-oriented mesh may be nonconvex. Its
// intersection moment is the signed sum of tetrahedra from origin to each
// triangle. Choose origin near the object to limit cancellation.
VolumeMoment ClosedSolidVoxelMoment(std::vector<Triangle> const& surface,
                                    VoxelBox const& voxel, Point3 const& origin,
                                    SurfelTolerances const& tolerances = {});

} // namespace lbm3d::preprocess

#endif
