#pragma once
#include <stdint.h>
#include "pcg_inference.h"

namespace chain {
constexpr int N=4000, H=128, F=2*H, K=H+1, Frames=(N+H-1)/H+1;
struct Result {
    float samples[N];
    int8_t features[Frames][pcg::kFeatures];
    int8_t predictions[Frames][pcg::kOutputs];
    uint32_t frame_us[Frames], invoke_us[Frames], finished_us[Frames];
    int processed, produced, count;
    int64_t first_output, final_output;
};
extern Result output;
void prepare();
enum class Method : unsigned { Butter, Cheby1, Ellip, Wiener, AI, Replay };
void reset(Method method);
// May cross an arbitrary number of packet boundaries. Only finish() pads a hop.
bool push(const int16_t *input, int n, int64_t origin);
bool finish(int64_t origin);
}
