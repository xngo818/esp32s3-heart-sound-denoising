#include "replay.h"
#include "clip.h"
#include <inttypes.h>
#include <stdio.h>
#include "esp_err.h"
#include "esp_rom_crc.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"

enum {
    SAMPLE_COUNT = sizeof(clip_samples) / sizeof(clip_samples[0]),
    PERIOD_US = 1000000 / CLIP_RATE_HZ
};
_Static_assert(1000000 % CLIP_RATE_HZ == 0, "Replay needs an integer microsecond period");

// E02 only. Capture the actual sample and callback offset without serial I/O.
static int16_t played[SAMPLE_COUNT];
static uint32_t offsets[SAMPLE_COUNT];
static int complete;

typedef struct {
    esp_timer_handle_t timer;
    SemaphoreHandle_t done;
    size_t count;
    uint32_t crc;
    int64_t first_us, last_us, min_gap_us, max_gap_us;
    unsigned outside_band;
} replay_state_t;

static void release_sample(void *context)
{
    replay_state_t *state = context;
    int64_t now = esp_timer_get_time();
    if (state->count == 0) {
        state->first_us = now;
    } else {
        int64_t gap = now - state->last_us;
        if (gap < state->min_gap_us) state->min_gap_us = gap;
        if (gap > state->max_gap_us) state->max_gap_us = gap;
        if (gap < PERIOD_US / 2 || gap > PERIOD_US * 3 / 2) state->outside_band++;
    }
    state->last_us = now;

    // This is the digitally replayed sample. The S3 stores int16_t little-endian.
    int16_t sample = clip_samples[state->count];
    played[state->count] = sample;
    offsets[state->count] = (uint32_t)(now - state->first_us);
    state->crc = esp_rom_crc32_le(state->crc, (const uint8_t *)&sample, sizeof(sample));
    state->count++;
    if (state->count == SAMPLE_COUNT) {
        ESP_ERROR_CHECK(esp_timer_stop(state->timer));
        xSemaphoreGive(state->done);
    }
}

void replay_once(void (*print_line)(const char *))
{
    complete = 0;
    replay_state_t state = { .min_gap_us = INT64_MAX };
    state.done = xSemaphoreCreateBinary();
    ESP_ERROR_CHECK(state.done ? ESP_OK : ESP_ERR_NO_MEM);
    const esp_timer_create_args_t args = {
        .callback = release_sample, .arg = &state,
        .dispatch_method = ESP_TIMER_TASK, .name = "pcg_replay",
    };
    ESP_ERROR_CHECK(esp_timer_create(&args, &state.timer));
    print_line("REPLAY a0007 target_hz=2000 period_us=500");
    ESP_ERROR_CHECK(esp_timer_start_periodic(state.timer, PERIOD_US));
    xSemaphoreTake(state.done, portMAX_DELAY);
    ESP_ERROR_CHECK(esp_timer_delete(state.timer));
    vSemaphoreDelete(state.done);
    complete = 1;

    const int64_t elapsed = state.last_us - state.first_us;
    char line[192];
    snprintf(line, sizeof(line), "DATA samples=%u crc32=%08" PRIx32 " data_ok=%s",
             (unsigned)state.count, state.crc, state.crc == CLIP_CRC32 ? "yes" : "no");
    print_line(line);
    snprintf(line, sizeof(line), "TIMING elapsed_us=%" PRId64 " rate_hz=%.2f"
             " min_gap_us=%" PRId64 " max_gap_us=%" PRId64 " gaps_outside_250_750_us=%u",
             elapsed, (double)(state.count - 1) * 1e6 / elapsed,
             state.min_gap_us, state.max_gap_us, state.outside_band);
    print_line(line);
}

void replay_dump(void (*print_line)(const char *))
{
    if (!complete) return;
    print_line("TRACE index,offset_us,pcm16");
    char row[48];
    for (unsigned i = 0; i < SAMPLE_COUNT; ++i) {
        snprintf(row, sizeof(row), "%u,%" PRIu32 ",%d", i, offsets[i], (int)played[i]);
        print_line(row);
    }
    print_line("END_TRACE");
}
