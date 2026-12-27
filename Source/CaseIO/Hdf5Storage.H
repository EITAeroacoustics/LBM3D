#ifndef LBM3D_HDF5_STORAGE_H_
#define LBM3D_HDF5_STORAGE_H_

#include "Mpio.H"
#include <limits>
#include <span>

namespace lbm3d::archive_io {

// Shared mechanics only. Callers own the transfer schedule, the agreement
// boundaries, and the decision to authorize a completed file.
enum class Layout { Complete, Partial, Axis };
enum class Extent { Exact, Minimum };

inline hid_t CreateDataset(hid_t group, char const* name, hid_t type,
                           std::span<hsize_t const> dims, Layout layout) {
  bool const axis = layout == Layout::Axis;
  if (dims.empty() || dims.size() > 4 || (axis && dims.size() != 1))
    return -1;
  hsize_t unlimited = H5S_UNLIMITED, chunk = 256;
  Space space(H5Screate_simple(int(dims.size()), dims.data(),
                               axis ? &unlimited : nullptr));
  Properties props(H5Pcreate(H5P_DATASET_CREATE));
  if (space < 0 || props < 0)
    return -1;
  if (axis && (H5Pset_chunk(props, 1, &chunk) < 0 ||
               H5Pset_alloc_time(props, H5D_ALLOC_TIME_EARLY) < 0))
    return -1;
  // Only an exhaustive write may suppress the normal fill policy.
  if (layout == Layout::Complete &&
      H5Pset_fill_time(props, H5D_FILL_TIME_NEVER) < 0)
    return -1;
  hid_t dataset =
      H5Dcreate2(group, name, type, space, H5P_DEFAULT, props, H5P_DEFAULT);
  bool ok = props.Close();
  ok &= space.Close();
  // A local error after a collective create is fatal to the callers. Do
  // not close a dataset here while peers may still be opening it.
  return ok ? dataset : -1;
}

// Fixed records must match exactly. A checkpoint preflight and a committed
// time-axis prefix can both be shorter than the stored first dimension.
inline bool Matches(hid_t dataset, hid_t space, hid_t type, hsize_t rows,
                    hsize_t columns, Extent extent) {
  int const rank = columns == 1 ? 1 : 2;
  hsize_t actual[2] = {0, 1};
  DataType stored(H5Dget_type(dataset));
  bool ok = stored >= 0 && H5Tequal(type, stored) > 0 && space >= 0 &&
            H5Sget_simple_extent_ndims(space) == rank &&
            H5Sget_simple_extent_dims(space, actual, nullptr) == rank &&
            (extent == Extent::Exact ? actual[0] == rows : actual[0] >= rows) &&
            actual[1] == columns;
  return stored.Close() && ok;
}

inline hid_t MemorySpace(hsize_t count) {
  hsize_t const length = std::max<hsize_t>(1, count);
  auto space = H5Screate_simple(1, &length, nullptr);
  if (!count && space >= 0 && H5Sselect_none(space) < 0) {
    H5Sclose(space);
    return -1;
  }
  return space;
}

// Empty participating ranks select neither file nor memory elements.
inline bool SelectRows(hid_t space, hsize_t first, hsize_t count,
                       hsize_t columns) {
  if (!count)
    return H5Sselect_none(space) >= 0;
  hsize_t const start[] = {first, 0}, size[] = {count, columns};
  return H5Sselect_hyperslab(space, H5S_SELECT_SET, start, nullptr, size,
                             nullptr) >= 0;
}

inline bool Selected(hid_t space, hsize_t count) {
  return count <= hsize_t(std::numeric_limits<hssize_t>::max()) &&
         H5Sget_select_npoints(space) == static_cast<hssize_t>(count);
}

// A view of a single synchronous transfer. The caller owns every handle
// and the storage, including the dummy buffer for an empty selection.
struct Selection {
  hid_t dataset, type, memory, space, transfer;
  bool Write(void const* data) const {
    return H5Dwrite(dataset, type, memory, space, transfer, data) >= 0;
  }
  bool Read(void* data) const {
    return H5Dread(dataset, type, memory, space, transfer, data) >= 0;
  }
};
} // namespace lbm3d::archive_io
#endif
