#pragma once
#include <stddef.h>
#include "dsp.h"
namespace chain {
using Printer = void (*)(const char*);
size_t stream(unsigned clip, unsigned mode, unsigned phase, Printer line, Method method=Method::AI);
void dump(bool verbose, Printer line);
}
