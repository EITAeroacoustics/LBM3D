#pragma once
#include <cstdint>
#include <cstring>
#include <string>

// Wire contract shared by the writer and the standalone MPI reader.
// Each row is keyed by its immutable file coordinates before XOR reduction.
// This detects accidental damage, not intentional replacement of an archive.
namespace fwh_integrity {
using Word = std::uint64_t;
inline Word Mix(Word value) {
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31);
}
inline Word Bits(double value) {
  Word bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}
inline Word Row(Word frame, Word row, double rho, double ux, double uy,
                double uz) {
  auto value = Mix(Mix(frame) + row);
  for (auto component : {rho, ux, uy, uz})
    value = Mix(value ^ Bits(component));
  return value;
}
inline Word Axis(Word frame, Word step, double time) {
  return Mix(Mix(Mix(frame) ^ step) ^ Bits(time));
}
inline std::string Hex(Word value) {
  std::string result(16, '0');
  for (int i = 15; i >= 0; --i, value >>= 4)
    result[i] = "0123456789abcdef"[value & 15];
  return result;
}
// Ordered prefix anchored by the immutable geometry file. The first word
// covers both axes. Remaining words follow surface_names in file order.
inline Word Extend(Word prefix, Word volume, Word frames,
                   std::string const& words) {
  auto state = Mix(Mix(prefix ^ volume) ^ frames);
  for (unsigned char byte : words)
    state = (state ^ byte) * 1099511628211ULL;
  return state;
}
} // namespace fwh_integrity
