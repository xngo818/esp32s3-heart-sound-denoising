// E03/E04 classifier-independent mask network. DSP features are supplied separately.
#include "pcg_inference.h"
#include <cmath>
#include <cstring>
#include "esp_timer.h"
#include "esp_rom_crc.h"
#include "esp_heap_caps.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"
#include "mask_int8.h"

namespace pcg {
namespace {
tflite::MicroInterpreter *engine=nullptr;
TfLiteTensor *input=nullptr;
TfLiteTensor *output=nullptr;
bool compatible(const TfLiteTensor *tensor, size_t n, float scale, int zero) {
    return tensor && tensor->type==kTfLiteInt8 && tensor->bytes==n &&
           tensor->dims->size==2 && tensor->dims->data[0]==1 &&
           tensor->dims->data[1]==static_cast<int>(n) &&
           std::fabs(tensor->params.scale-scale)<1e-8f && tensor->params.zero_point==zero;
}
}
static_assert(kPcgMaskLen==61232, "D05 model size mismatch");
uint32_t model_crc() { return esp_rom_crc32_le(0,kPcgMask,kPcgMaskLen); }

const char *init() {
    if (engine) return nullptr;
    const tflite::Model* model=tflite::GetModel(kPcgMask);
    if (model->version()!=TFLITE_SCHEMA_VERSION) return "schema";
    static tflite::MicroMutableOpResolver<2> resolver;
    if (resolver.AddFullyConnected()!=kTfLiteOk || resolver.AddLogistic()!=kTfLiteOk)
        return "operators";
    // Allocate once. Keep allocation in the internal heap to measure it directly.
    auto *arena=static_cast<uint8_t*>(heap_caps_aligned_alloc(16,kArena,MALLOC_CAP_INTERNAL|MALLOC_CAP_8BIT));
    if (!arena) return "arena_alloc";
    static tflite::MicroInterpreter instance(model,resolver,arena,kArena);
    if (instance.AllocateTensors()!=kTfLiteOk) return "tensor_alloc";
    if (instance.inputs_size()!=1 || instance.outputs_size()!=1) return "tensor_count";
    input=instance.input(0);
    output=instance.output(0);
    if (!compatible(input,kFeatures,0.0069776540622115135f,15) ||
        !compatible(output,kOutputs,1.f/256.f,-128)) return "tensor_contract";
    engine=&instance;
    return nullptr;
}

size_t used() { return engine ? engine->arena_used_bytes() : 0; }

bool run(const int8_t *x, int8_t *y, int64_t *us) {
    if (!engine || !x || !y || !us) return false;
    std::memcpy(input->data.int8,x,kFeatures);
    const int64_t start=esp_timer_get_time();
    const auto status=engine->Invoke();
    *us=esp_timer_get_time()-start;
    if (status!=kTfLiteOk) return false;
    std::memcpy(y,output->data.int8,kOutputs);
    return true;
}
}
