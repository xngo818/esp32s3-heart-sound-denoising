// E05 digital audio stream. Preserve r/d, o and E03/E04 serial self-tests.
#include "stream.h"
#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include "driver/usb_serial_jtag.h"
#include "esp_heap_caps.h"
#include "esp_rom_crc.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "golden.h"
#include "pcg_inference.h"
#include "replay.h"
extern "C" void pcg_rgb_off(void);

namespace {
constexpr uint32_t caps = MALLOC_CAP_8BIT | MALLOC_CAP_INTERNAL;
static_assert(sizeof(kInput)==pcg::kFeatures && sizeof(kExpected)==pcg::kOutputs);
size_t free_before, free_after, peak_observed, local_min, invoked;
const char *failure;

void line(const char *s) {
    usb_serial_jtag_write_bytes(s, std::strlen(s), pdMS_TO_TICKS(1500));
    usb_serial_jtag_write_bytes("\n",1,pdMS_TO_TICKS(1500));
}
void sample_heap() {
    multi_heap_info_t info{};
    heap_caps_get_info(&info,caps);
    peak_observed=std::max(peak_observed,info.total_allocated_bytes);
}
void report() {
    sample_heap();
    char msg[384];
    std::snprintf(msg,sizeof(msg),
        "PCG_E03 status=%s rgb_pin=48 model_crc=%08" PRIx32
        " operators=FULLY_CONNECTED,LOGISTIC input=297 output=130 arena=%zu used=%zu",
        failure ? failure : "OK",pcg::model_crc(),pcg::kArena,pcg::used());
    line(msg);
    std::snprintf(msg,sizeof(msg),
        "RAM total=%zu before=%zu after=%zu free=%zu min_boot=%zu min_local=%zu"
        " alloc_peak_seen=%zu largest=%zu stack_left=%u invokes=%zu",
        heap_caps_get_total_size(caps),free_before,free_after,heap_caps_get_free_size(caps),
        heap_caps_get_minimum_free_size(caps),local_min,peak_observed,
        heap_caps_get_largest_free_block(caps),static_cast<unsigned>(uxTaskGetStackHighWaterMark(nullptr)),invoked);
    line(msg);
}
bool read_vector(int8_t *data) {
    size_t received=0;
    while (received<pcg::kFeatures) {
        int n=usb_serial_jtag_read_bytes(data+received,pcg::kFeatures-received,pdMS_TO_TICKS(1000));
        if (n<=0) return false;
        received+=n;
    }
    return true;
}
void test(bool golden) {
    if (failure) { report(); return; }
    int8_t x[pcg::kFeatures], y[pcg::kOutputs];
    if (golden) std::memcpy(x,kInput,sizeof x);
    else if (!read_vector(x)) { line("ERROR short_input"); return; }
    sample_heap();
    int64_t us=0;
    if (!pcg::run(x,y,&us)) { line("ERROR Invoke"); return; }
    ++invoked;
    sample_heap();
    int max_diff=0, changes=0;
    char hex[2*pcg::kOutputs+1];
    const char digits[]="0123456789abcdef";
    for (size_t i=0;i<sizeof y;++i) {
        uint8_t val=static_cast<uint8_t>(y[i]);
        hex[2*i]=digits[val>>4]; hex[2*i+1]=digits[val&15];
        if (golden) {
            int d=std::abs(int(y[i])-int(kExpected[i]));
            max_diff=std::max(max_diff,d); changes+=(d!=0);
        }
    }
    hex[sizeof hex-1]='\0';
    char msg[460];
    std::snprintf(msg,sizeof(msg),
        "OUT type=%c input_crc=%08" PRIx32 " invoke_us=%" PRId64 " different=%d max_abs=%d hex=%s",
        golden?'g':'v',esp_rom_crc32_le(0,reinterpret_cast<const uint8_t*>(x),sizeof x),us,
        golden ? changes : -1, golden ? max_diff : -1, hex);
    line(msg);
}
}

extern "C" void app_main(void) {
    pcg_rgb_off();
    usb_serial_jtag_driver_config_t cfg{};
    cfg.rx_buffer_size=1024; cfg.tx_buffer_size=4096;
    if (!usb_serial_jtag_is_driver_installed()) ESP_ERROR_CHECK(usb_serial_jtag_driver_install(&cfg));
    vTaskDelay(pdMS_TO_TICKS(100));
    sample_heap();
    free_before=heap_caps_get_free_size(caps);
    ESP_ERROR_CHECK(heap_caps_monitor_local_minimum_free_size_start());
    failure=pcg::model_crc()==0x75df124eU ? pcg::init() : "model_crc";
    free_after=heap_caps_get_free_size(caps);
    sample_heap();
    if (!failure) test(true);
    local_min=heap_caps_get_minimum_free_size(caps);
    ESP_ERROR_CHECK(heap_caps_monitor_local_minimum_free_size_stop());
    report();
    for (;;) {
        uint8_t ch=0;
        if (usb_serial_jtag_read_bytes(&ch,1,pdMS_TO_TICKS(1000)) != 1) continue;
        switch (ch) {
            case 'M': line("E08.2 u=PCM16+CRC32 a=batch mIBP=score I=0:raw,1:hum,2:mixed,3:uploaded B=0:stream,1:250ms,2:800ms P=0:0,1:400ms,2:2000ms"); break;
            case 'u': chain::upload(line); break;
            case 'a':
                if (failure) report();
                else invoked+=chain::batch(line);
                break;
            case 'm': {
                uint8_t cmd[3];
                size_t n=0;
                while(n<3) {
                    const int got=usb_serial_jtag_read_bytes(cmd+n,3-n,pdMS_TO_TICKS(800));
                    if(got<=0) break;
                    n+=got;
                }
                if(n!=3 || failure) line("ERROR missing_or_unavailable");
                else invoked+=chain::stream(cmd[0]-'0',cmd[1]-'0',cmd[2]-'0',line,chain::Method::AI,nullptr,true);
                break;
            }
            case 'P':
                line("E07.1 pMC=120s qMC=short M=0:idle,1:replay,2:butter,3:cheby1,4:ellip,5:wiener,6:int8 C=0:raw,1:hum,2:mixed !=stop");
                break;
            case 'p':
            case 'q': {
                uint8_t a,b;
                if (usb_serial_jtag_read_bytes(&a,1,pdMS_TO_TICKS(800))!=1 ||
                    usb_serial_jtag_read_bytes(&b,1,pdMS_TO_TICKS(800))!=1 ||
                    a<'0' || a>'6' || b<'0' || b>'2' || failure) {
                    line("ERROR bad_mode_clip_or_model");
                } else invoked+=chain::benchmark(a-'0',b-'0',ch=='q',line);
                break;
            }
            case '?':
                line("E06.1 fMIBP M=0:butter,1:cheby1,2:ellip,3:wiener zIBP=AI I=0:raw,1:hum,2:mixed B=0:stream,1:250ms,2:800ms P=0:0,1:400ms,2:2000ms");
                break;
            case 'i': report(); break;
            case 'x': chain::dump(true,line); break;
            case 'y': chain::dump(false,line); break;
            case 'f':
            case 'z': {
                uint8_t cmd[4]={'4',0,0,0}; size_t n=(ch=='z');
                while (n<4) {
                    int got=usb_serial_jtag_read_bytes(cmd+n,4-n,pdMS_TO_TICKS(800));
                    if (got<=0) break;
                    n+=got;
                }
                if (n!=4 || (ch=='z' && failure) || (ch=='f' && (cmd[0]<'0' || cmd[0]>'3')))
                    line("ERROR missing_or_unavailable");
                else invoked+=chain::stream(cmd[1]-'0',cmd[2]-'0',cmd[3]-'0',line,
                                            static_cast<chain::Method>(cmd[0]-'0'));
                break;
            }
            case 'g': test(true); break;
            case 'v': test(false); break;
            case 'o': pcg_rgb_off(); line("RGB pin=48 requested=0,0,0"); break;
            case 'r': replay_once(line); break;
            case 'd': replay_dump(line); break;
            default: break;
        }
    }
}
