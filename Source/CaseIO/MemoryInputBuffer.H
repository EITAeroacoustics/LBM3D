#ifndef LBM3D_CASE_IO_MEMORY_INPUT_BUFFER_H_
#define LBM3D_CASE_IO_MEMORY_INPUT_BUFFER_H_

#include <cstddef>
#include <ios>
#include <streambuf>
#include <string_view>

namespace lbm3d::case_io {

// Borrow an AMReX broadcast or archive record for the lifetime of the stream.
class MemoryInputBuffer : public std::streambuf {
public:
  MemoryInputBuffer(char* data, std::size_t size) {
    setg(data, data, data + size);
  }
  // setg requires char*, but only a get area is installed. Neither input
  // nor seeking writes through the pointer.
  explicit MemoryInputBuffer(std::string_view record)
      : MemoryInputBuffer(const_cast<char*>(record.data()), record.size()) {}

protected:
  pos_type seekoff(off_type offset, std::ios_base::seekdir direction,
                   std::ios_base::openmode mode) override {
    if (!(mode & std::ios_base::in)) {
      return pos_type(off_type(-1));
    }
    off_type base = 0;
    if (direction == std::ios_base::cur) {
      base = gptr() - eback();
    } else if (direction == std::ios_base::end) {
      base = egptr() - eback();
    } else if (direction != std::ios_base::beg) {
      return pos_type(off_type(-1));
    }
    if (offset < -base || offset > egptr() - eback() - base) {
      return pos_type(off_type(-1));
    }
    off_type const position = base + offset;
    setg(eback(), eback() + position, egptr());
    return pos_type(position);
  }

  pos_type seekpos(pos_type position, std::ios_base::openmode mode) override {
    return seekoff(static_cast<off_type>(position), std::ios_base::beg, mode);
  }
};

} // namespace lbm3d::case_io

#endif
