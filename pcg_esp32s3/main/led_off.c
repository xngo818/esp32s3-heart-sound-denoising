// This board's original single NeoPixel was on GPIO48. Write 24 zero bits.
#include "driver/rmt_tx.h"
#include "driver/rmt_encoder.h"
#include "esp_rom_sys.h"

void pcg_rgb_off(void) {
    rmt_channel_handle_t ch = NULL;
    rmt_encoder_handle_t encoder = NULL;
    const rmt_tx_channel_config_t channel = {
        .gpio_num = GPIO_NUM_48, .clk_src = RMT_CLK_SRC_DEFAULT,
        .resolution_hz = 10000000, .mem_block_symbols = 48, .trans_queue_depth = 1,
    };
    const rmt_copy_encoder_config_t copy = {};
    const rmt_transmit_config_t once = {.loop_count=0};
    rmt_symbol_word_t bits[24];
    for (int i=0; i<24; ++i) {
        bits[i] = (rmt_symbol_word_t){.duration0=4,.level0=1,.duration1=8,.level1=0};
    }
    ESP_ERROR_CHECK(rmt_new_tx_channel(&channel, &ch));
    ESP_ERROR_CHECK(rmt_new_copy_encoder(&copy, &encoder));
    ESP_ERROR_CHECK(rmt_enable(ch));
    ESP_ERROR_CHECK(rmt_transmit(ch, encoder, bits, sizeof bits, &once));
    ESP_ERROR_CHECK(rmt_tx_wait_all_done(ch, 100));
    esp_rom_delay_us(350);
    ESP_ERROR_CHECK(rmt_disable(ch));
    ESP_ERROR_CHECK(rmt_del_encoder(encoder));
    ESP_ERROR_CHECK(rmt_del_channel(ch));
}
