#ifndef LBM3D_REFLECTED_TRANSPORT_BOX_WRITER_H_
#define LBM3D_REFLECTED_TRANSPORT_BOX_WRITER_H_

#include <ReflectedTransportData.H>

#include <string>

namespace lbm3d::case_io {

// Write one file per valid BoxArray box, including empty boxes. The package
// writes Complete only after all files exist. The producer must classify
// thin-cell fluid consistently for swept supports and fluid volumes.
void WriteReflectedTransportBox(std::string const& directory,
                                ReflectedTransportBoxData box);

} // namespace lbm3d::case_io

#endif
