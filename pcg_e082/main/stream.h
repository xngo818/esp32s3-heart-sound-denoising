#pragma once
#include <stddef.h>
#include "dsp.h"
namespace chain {
using Printer = void (*)(const char*);
struct Check {
    bool ok;
    uint32_t input_crc,output_crc,max_frame_us;
    int outside;
    int64_t tail_us;
};
size_t stream(unsigned clip, unsigned mode, unsigned phase, Printer line, Method method=Method::AI,Check *check=nullptr,bool classify=false);
void upload(Printer line);
size_t batch(Printer line);
size_t benchmark(unsigned state,unsigned clip,bool quick,Printer line);
void dump(bool verbose, Printer line);
}
