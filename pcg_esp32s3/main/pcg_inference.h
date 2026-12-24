#pragma once
#include <cstddef>
#include <cstdint>

namespace pcg {
constexpr size_t kFeatures = 297;
constexpr size_t kOutputs = 130;
constexpr size_t kArena = 96 * 1024;
const char *init();
bool run(const int8_t *x, int8_t *y, int64_t *us);
size_t used();
uint32_t model_crc();
}
