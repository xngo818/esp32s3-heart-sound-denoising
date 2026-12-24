#include "stream.h"
#include "probe.h"
#include <cmath>
#include "dsp.h"
#include "clip.h"
#include "noisy.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "driver/usb_serial_jtag.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "esp_rom_crc.h"
#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstring>

namespace chain {
namespace {
static_assert(sizeof(clip_samples)==2*N && sizeof(hum_samples)==2*N && sizeof(mixed_samples)==2*N);
static_assert(sizeof(float)==4 && CLIP_RATE_HZ==2000);
constexpr uint32_t caps=MALLOC_CAP_INTERNAL|MALLOC_CAP_8BIT;
struct Packet { int end; int64_t released; };
struct Source {
    const int16_t *clip;
    int16_t input[N];
    QueueHandle_t queue;
    esp_timer_handle_t timer;
    int ticks,block,offset,until,releases,overflow,min_gap,max_gap,outside;
    int64_t start,last;
};
Source src;
bool valid=false;
int16_t uploaded[N];
bool loaded=false;
uint32_t crc(const void *p,size_t bytes) {
    return esp_rom_crc32_le(0,static_cast<const uint8_t*>(p),bytes);
}
// Timer-task producer: expose only a completed prefix, never future PCM.
// Tick 0 is the first input. Tick 4000 is the 2 s release boundary.
// For a partial final packet wait up to the next scheduled boundary.
void tick(void *) {
    const int64_t now=esp_timer_get_time();
    const int t=src.ticks++;
    if (!t) src.start=now;
    else if (t<N) {
        const int gap=static_cast<int>(now-src.last);
        src.min_gap=std::min(src.min_gap,gap); src.max_gap=std::max(src.max_gap,gap);
        src.outside+=(gap<250 || gap>750);
    }
    if (t<N) {src.input[t]=src.clip[t]; src.last=now;}
    if (!t) return;
    const bool final=(t==src.until);
    const bool boundary=(src.block ? ((t+src.offset)%src.block==0) : (t%H==0));
    if (boundary || final) {
        if (final) ESP_ERROR_CHECK(esp_timer_stop(src.timer));
        Packet p{std::min(t,N),now};
        ++src.releases;
        if (xQueueSend(src.queue,&p,0)!=pdTRUE) ++src.overflow;
    }
}
bool send_bytes(const void *buf,size_t n) {
    auto p=static_cast<const uint8_t*>(buf);
    while (n) {
        int sent=usb_serial_jtag_write_bytes(p,std::min(n,size_t(512)),pdMS_TO_TICKS(2000));
        if (sent<=0) return false;
        p+=sent; n-=sent;
    }
    return true;
}
}
void upload(Printer line) {
    valid=loaded=false;
    line("READY bytes=8004");
    auto receive=[](void *dst,size_t n) {
        auto p=static_cast<uint8_t*>(dst);
        while(n) {
            int got=usb_serial_jtag_read_bytes(p,std::min(n,size_t(512)),pdMS_TO_TICKS(2000));
            if(got<=0) return false;
            p+=got; n-=got;
        }
        return true;
    };
    uint32_t expected=0;
    if(!receive(uploaded,sizeof uploaded) || !receive(&expected,sizeof expected) ||
       crc(uploaded,sizeof uploaded)!=expected) {line("ERROR upload"); return;}
    loaded=true;
    line("LOADED");
}

// Fast functional comparison only. This path has no 2 kHz clock.
size_t batch(Printer line) {
    valid=false;
    if(!loaded) {line("ERROR no_upload"); return 0;}
    prepare(); reset(Method::AI);
    const auto start=esp_timer_get_time();
    if(!push(uploaded,N,start) || !finish(start) || output.produced!=N) {
        line("ERROR batch"); return output.count;
    }
    const auto t=esp_timer_get_time();
    const double score=probe::score(output.samples);
    const int hit=probe::alert(score);
    const auto end=esp_timer_get_time();
    valid=std::isfinite(score);
    if(!valid) {line("ERROR score"); return output.count;}
    char msg[240];
    std::snprintf(msg,sizeof msg,"BATCH input_crc=%08" PRIx32 " pcm_crc=%08" PRIx32
        " samples=%d frames=%d score=%.10f alert=%d classifier_us=%" PRId64,
        crc(uploaded,sizeof uploaded),crc(output.samples,sizeof output.samples),
        output.produced,output.count,score,hit,end-t);
    line(msg);
    return output.count;
}

size_t stream(unsigned clip,unsigned mode,unsigned phase,Printer line,Method method,Check *check,bool classify) {
    valid=false;
    if (check) *check={};
    if (clip>3 || (clip==3 && (!classify || !loaded)) || mode>=3 || phase>=3 || (mode==0 && phase!=0)) {
        line("ERROR stream_arguments"); return 0;
    }
    static bool ready=false;
    if (!ready) {prepare();ready=true;}
    reset(method);
    const bool ai=method==Method::AI;
    const int expected=(ai || method==Method::Wiener) ? Frames : Frames-1;
    std::memset(&src,0,sizeof src);
    const int16_t* sources[]={clip_samples,hum_samples,mixed_samples,uploaded};
    const int offsets[]={0,800,4000};
    const int blocks[]={0,500,1600};
    src.clip=sources[clip]; src.offset=offsets[phase]; src.block=blocks[mode];
    src.until=src.block ? ((N+src.offset+src.block-1)/src.block*src.block-src.offset) : N;
    src.min_gap=INT32_MAX;
    src.queue=xQueueCreate(36,sizeof(Packet));
    if (!src.queue) {line("ERROR queue"); return 0;}
    esp_timer_create_args_t args{};
    args.callback=tick;
    args.dispatch_method=ESP_TIMER_TASK;
    args.name="pcg_capture";
    ESP_ERROR_CHECK(esp_timer_create(&args,&src.timer));
    // No allocation, logging or serial transfer in the audio processing loop.
    const auto free_start=check ? 0 : heap_caps_get_free_size(caps);
    int consumed=0, packets=0;
    bool good=true;
    int64_t last_release=0;
    ESP_ERROR_CHECK(esp_timer_start_periodic(src.timer,500));
    while (consumed<N) {
        Packet packet{};
        if (xQueueReceive(src.queue,&packet,pdMS_TO_TICKS(3000))!=pdTRUE) {good=false;break;}
        if (packet.end<=consumed || packet.end>N) {good=false;break;}
        ++packets;
        if (!push(src.input+consumed,packet.end-consumed,src.start)) {good=false;break;}
        consumed=packet.end;
        last_release=packet.released;
    }
    if (good) good=finish(src.start);
    const int64_t finish_us=output.final_output;
    double probability=0;
    int hit=0;
    int64_t score_start=0,score_end=0;
    if(classify && good && output.produced==N) {
        score_start=esp_timer_get_time();
        probability=probe::score(output.samples);
        hit=probe::alert(probability);
        score_end=esp_timer_get_time();
        good=std::isfinite(probability);
    }
    if (esp_timer_is_active(src.timer)) esp_timer_stop(src.timer);
    ESP_ERROR_CHECK(esp_timer_delete(src.timer));
    multi_heap_info_t heap{};
    if (!check) heap_caps_get_info(&heap,caps);
    const auto total=check ? 0 : heap_caps_get_total_size(caps);
    vQueueDelete(src.queue);
    valid=good && !src.overflow && packets==src.releases && consumed==N &&
        output.count==expected && output.produced==N && src.ticks==src.until+1 &&
        std::memcmp(src.input,src.clip,sizeof src.input)==0;
    if (!valid) {line("ERROR stream_incomplete");return ai ? output.count : 0;}
    uint32_t runtime=0,max_frame=0;
    for (auto us:output.frame_us) { runtime+=us; max_frame=std::max(max_frame,us); }
    if (check) {
        *check={true,crc(src.input,sizeof src.input),crc(output.samples,sizeof output.samples),
                max_frame,src.outside,finish_us-last_release};
        for (int j=0;j<31;++j)
            if (output.finished_us[j]>=uint32_t((j+2)*64000)) check->ok=false;
        return ai ? output.count : 0;
    }
    char msg[640];
    std::snprintf(msg,sizeof msg,
        "STREAM clip=%u block=%d offset=%d input=%d samples=%d frames=%d packets=%d"
        " dropped=%d overflow=%d input_crc=%08" PRIx32 " pcm_crc=%08" PRIx32
        " features_crc=%08" PRIx32 " predictions_crc=%08" PRIx32 " method=%u",
        clip,src.block,src.offset/2,consumed,output.produced,output.count,packets,
        N-consumed,src.overflow,crc(src.input,sizeof src.input),crc(output.samples,sizeof output.samples),
        crc(output.features,sizeof output.features),crc(output.predictions,sizeof output.predictions),
        static_cast<unsigned>(method));
    line(msg);
    std::snprintf(msg,sizeof msg,
        "TIME input_us=%" PRId64 " release_us=%" PRId64 " first_us=%" PRId64
        " last_us=%" PRId64 " tail_us=%" PRId64 " frame_sum_us=%" PRIu32 " frame_max_us=%" PRIu32
        " min_gap=%d max_gap=%d outside=%d heap_total=%zu heap_start=%zu heap_free=%zu heap_min=%zu"
        " allocated=%zu stack_left=%u",
        src.last-src.start,last_release-src.start,output.first_output-src.start,finish_us-src.start,
        finish_us-last_release,runtime,max_frame,src.min_gap,src.max_gap,src.outside,
        total,free_start,heap.total_free_bytes,heap.minimum_free_bytes,heap.total_allocated_bytes,
        static_cast<unsigned>(uxTaskGetStackHighWaterMark(nullptr)));
    line(msg);
    if(classify) {
        std::snprintf(msg,sizeof msg,"SCORE score=%.10f alert=%d classifier_us=%" PRId64
            " decision_us=%" PRId64,probability,hit,score_end-score_start,score_end-src.start);
        line(msg);
    }
    return ai ? output.count : 0;
}

void dump(bool verbose,Printer line) {
    if (!valid) {line("ERROR no_output");return;}
    // Fixed-size little-endian records, sent only on request after the timer stops.
    line(verbose?"TRACE5":"PCM5");
    if (!send_bytes(output.samples,sizeof output.samples)) return;
    if (verbose) {
        if (!send_bytes(output.features,sizeof output.features) ||
            !send_bytes(output.predictions,sizeof output.predictions) ||
            !send_bytes(output.frame_us,sizeof output.frame_us) ||
            !send_bytes(output.invoke_us,sizeof output.invoke_us) ||
            !send_bytes(output.finished_us,sizeof output.finished_us)) return;
    }
    line("END5");
}
}
