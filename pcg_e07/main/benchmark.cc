// E07.1: board time owns the window. No output or waveform transfer within it.
#include "stream.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "driver/usb_serial_jtag.h"
#include <algorithm>
#include <cinttypes>
#include <cstdio>

namespace chain {
namespace {
constexpr int Slots=58;
constexpr int64_t offset(int i) { return int64_t(i)*120000000/Slots; }
static_assert(CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ==240 && configTICK_RATE_HZ==1000);
void silent(const char*) {}
void wait_until(int64_t target) {
    while (true) {
        int64_t remaining=target-esp_timer_get_time();
        if (remaining<=0) return;
        vTaskDelay(static_cast<TickType_t>((remaining+999)/1000));
    }
}
bool cancelled() {
    uint8_t b;
    while (usb_serial_jtag_read_bytes(&b,1,0)==1) if (b=='!') return true;
    return false;
}
}
size_t benchmark(unsigned state,unsigned clip,bool quick,Printer line) {
    if (state>6 || clip>2) {line("ERROR arguments");return 0;}
    const Method m=state<2 ? Method::Replay : static_cast<Method>(state-2);
    const int slots=quick ? 2 : Slots;
    char msg[512];
    size_t total=0;
    auto run=[&](Check &r) {
        if (!state) return true;
        total+=stream(clip,0,0,silent,m,&r);
        return r.ok && r.max_frame_us<64000 && r.tail_us>0 && r.tail_us<64000;
    };
    Check base{};
    const auto warm=esp_timer_get_time();
    if (!run(base)) {line("ERROR warmup");return total;}
    wait_until(warm+offset(1));
    if (cancelled()) {line("ERROR cancelled");return total;}
    const size_t before=total;
    const int64_t target=esp_timer_get_time()+1000000;
    std::snprintf(msg,sizeof msg,
        "ARM state=%u clip=%u slots=%d window_us=%" PRId64 " target_us=%" PRId64
        " lead_ms=1000 cpu_mhz=240 warmup=1",state,clip,slots,offset(slots),target);
    line(msg);
    wait_until(target);
    const int64_t start=esp_timer_get_time();
    int done=0,jitter=0;
    int64_t late=0,tail=0;
    uint32_t frame=0;
    const char* status="ok";
    for (int i=0;i<slots;++i) {
        const int64_t deadline=start+offset(i+1);
        late=std::max(late,esp_timer_get_time()-(start+offset(i)));
        if (cancelled()) {status="cancel";break;}
        Check r{};
        if (!run(r)) {status="stream";break;}
        if (r.input_crc!=base.input_crc || r.output_crc!=base.output_crc) {status="crc";break;}
        jitter+=r.outside;
        tail=std::max(tail,r.tail_us);
        frame=std::max(frame,r.max_frame_us);
        if (esp_timer_get_time()>=deadline) {status="overrun";break;}
        wait_until(deadline);
        ++done;
    }
    const int64_t elapsed=esp_timer_get_time()-start;
    if (done==slots && (elapsed-offset(slots)>2500 || late>2500 || start-target>2500)) status="timing";
    std::snprintf(msg,sizeof msg,
        "END status=%s state=%u clip=%u start_us=%" PRId64 " elapsed_us=%" PRId64
        " slots=%d cycles=%d samples=%d invokes=%zu input_crc=%08" PRIx32 " pcm_crc=%08" PRIx32
        " max_late_us=%" PRId64 " max_frame_us=%" PRIu32 " max_tail_us=%" PRId64
        " gap_outliers=%d stack_left=%u",
        status,state,clip,start,elapsed,done,state?done:0,state?done*N:0,total-before,
        base.input_crc,base.output_crc,late,frame,tail,jitter,
        static_cast<unsigned>(uxTaskGetStackHighWaterMark(nullptr)));
    line(msg);
    return total;
}
}
