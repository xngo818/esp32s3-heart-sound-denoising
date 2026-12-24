#pragma once
// One task at a time. Input is the entire two-second denoised waveform.
namespace probe {
double score(const float *samples);
bool alert(double value);
}
