#ifndef LBM3D_CASE_IO_BUFFERED_TEXT_OUTPUT_H_
#define LBM3D_CASE_IO_BUFFERED_TEXT_OUTPUT_H_

#include <charconv>
#include <cstddef>
#include <fstream>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace lbm3d::case_io {

class BufferedTextOutput {
public:
  explicit BufferedTextOutput(std::string const& path)
      : m_output(path), m_path(path) {
    m_buffer.reserve(buffer_bytes);
  }

  bool Good() const { return m_output.good(); }

  void Close() {
    Flush();
    m_output.close();
  }

  BufferedTextOutput& operator<<(char character) {
    m_buffer.push_back(character);
    FlushIfFull();
    return *this;
  }

  BufferedTextOutput& operator<<(char const* text) {
    m_buffer.append(text);
    FlushIfFull();
    return *this;
  }

  template <typename Integer,
            std::enable_if_t<std::is_integral_v<Integer>, int> = 0>
  BufferedTextOutput& operator<<(Integer value) {
    char digits[32];
    auto const result = std::to_chars(digits, digits + sizeof(digits), value);
    m_buffer.append(digits, result.ptr);
    FlushIfFull();
    return *this;
  }

  BufferedTextOutput& operator<<(double value) {
    char digits[128];
    auto const result = std::to_chars(digits, digits + sizeof(digits), value,
                                      std::chars_format::general, 17);
    m_buffer.append(digits, result.ptr);
    FlushIfFull();
    return *this;
  }

private:
  static constexpr std::size_t buffer_bytes = 64 * 1024;

  void FlushIfFull() {
    if (m_buffer.size() >= buffer_bytes) {
      Flush();
    }
  }

  void Flush() {
    if (m_buffer.empty()) {
      return;
    }
    m_output.write(m_buffer.data(), m_buffer.size());
    if (!m_output.good()) {
      throw std::runtime_error("Could not write case package file: " + m_path);
    }
    m_buffer.clear();
  }

  std::ofstream m_output;
  std::string m_buffer;
  std::string m_path;
};

} // namespace lbm3d::case_io

#endif
