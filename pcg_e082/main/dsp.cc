// Two-second single-channel analysis. This file has no access to the input clip.
// State is carried across push() calls and reset just once for each trial.
#include "dsp.h"
#include "sos.h"
#include "esp_timer.h"
#include <algorithm>
#include <cmath>
#include <cstring>
namespace chain {
Result output;
namespace {
constexpr double pi=3.14159265358979323846;
struct Complex { double re,im; };
struct Sum { double re,im,power; };
struct State {
    int n;
    double pending[H], previous[H], tail[H], ema[K];
    int8_t history[8][16];
    Sum prefix[40], total;
};
State s;
Complex roots[H], line[40], z[F];
double win[F], power[K], current[H];
Method method;
constexpr int maxSections=sizeof(butter)/sizeof(Section);
static_assert(sizeof(cheby1)<=sizeof(butter) && sizeof(ellip)<=sizeof(butter));
double delay[maxSections][2], history[K][16];

// SciPy sosfilt: transposed direct form II, zero initial state per clip.
// Keep double precision for the narrow transitions and long cascade.
template<size_t L> void iir(const Section (&sos)[L],int n) {
    for (int i=0;i<n;++i) {
        double x=s.pending[i];
        for (size_t k=0;k<L;++k) {
            const auto &b=sos[k];
            const double y=b.b0*x+delay[k][0];
            delay[k][0]=b.b1*x-b.a1*y+delay[k][1];
            delay[k][1]=b.b2*x-b.a2*y;
            x=y;
        }
        output.samples[output.produced++]=static_cast<float>(x);
    }
    output.processed+=n;
}

// Same causal 16-frame noise estimator as pcg_d02/evaluate.py.
void wiener(int id) {
    for (int b=0;b<K;++b) {
        const double p=z[b].re*z[b].re+z[b].im*z[b].im;
        auto &h=history[b];
        if (id==0) {
            std::fill(h,h+16,p);
            s.ema[b]=p;
        } else {
            h[id%16]=p;
            s.ema[b]=.55*p+.45*s.ema[b];
        }
        double sorted[16];
        std::copy(h,h+16,sorted);
        std::nth_element(sorted,sorted+3,sorted+16);
        const double noise=sorted[3]/0.2231435513142097; // -ln(0.8)
        const double gain=std::clamp(1.-noise/(s.ema[b]+1.e-16),.04,1.);
        z[b].re*=gain; z[b].im*=gain;
        if (b>0 && b<H) z[F-b]={z[b].re,-z[b].im};
    }
}

void fft(bool inverse) {
    for (int i=1,j=0; i<F; ++i) {
        int bit=F/2;
        while (j & bit) {j^=bit; bit>>=1;}
        j^=bit;
        if (i<j) std::swap(z[i],z[j]);
    }
    for (int step=2;step<=F;step*=2) {
        const int half=step/2;
        for (int base=0;base<F;base+=step) {
            for (int j=0;j<half;++j) {
                const auto w=roots[j*(F/step)];
                const double wi=inverse?-w.im:w.im;
                const int i=base+j;
                const auto a=z[i], b=z[i+half];
                double re=b.re*w.re-b.im*wi, im=b.im*w.re+b.re*wi;
                z[i]={a.re+re,a.im+im};
                z[i+half]={a.re-re,a.im-im};
            }
        }
    }
    if (inverse) for (auto &b:z) b.re/=F; // Only real time samples are used.
}

// Use only preceding whole 50 Hz cycles. For this fixed 2 s experiment the
// part of the running sum that must be removed is always in the first cycle.
void reject_line(int n) {
    const int pos=output.processed;
    int len=pos-pos%40;
    double re=0, im=0;
    if (len) {
        auto pre=s.prefix[pos%40];
        re=(s.total.re-pre.re)/len;
        im=(s.total.im-pre.im)/len;
        const double p=(s.total.power-pre.power)/len;
        const double coherence=2*(re*re+im*im)/std::max(p,1.e-18);
        double gain=2*std::clamp((coherence-.055)/.1,0.,1.);
        re*=gain; im*=gain;
    }
    for (int i=0;i<n;++i) {
        const auto w=line[(pos+i)%40];
        const double x=s.pending[i];
        current[i]=x-(re*w.re-im*w.im);
        s.total.re+=x*w.re; s.total.im-=x*w.im;
        s.total.power+=x*x;
        if (pos+i+1<40) s.prefix[pos+i+1]=s.total;
    }
    std::fill(current+n,current+H,0.);
    output.processed+=n;
}

int8_t encode(double v,double scale) {
    const float f=static_cast<float>(std::clamp(std::log10(v/scale+1.e-6)/3.,-1.,1.));
    int q=static_cast<int>(std::nearbyintf(f/0.0069776540622115135f))+15;
    return static_cast<int8_t>(std::clamp(q,-128,127));
}

void make_features(int id) {
    auto *x=output.features[id];
    double scale=0;
    for (int b=0;b<K;b++) {
        power[b]=z[b].re*z[b].re+z[b].im*z[b].im;
        s.ema[b]=id==0 ? power[b] : .1*power[b]+.9*s.ema[b];
        scale+=s.ema[b];
    }
    scale=std::max(scale/K,1.e-12);
    for (int b=0;b<K;b++) *x++=encode(power[b],scale);
    for (int b=0;b<32;b++) *x++=encode(s.ema[b],scale);
    for (int g=0;g<8;g++) {
        double sum=0;
        for (int j=0;j<12;j++) sum+=s.ema[32+12*g+j];
        *x++=encode(sum/12,scale);
    }
    int8_t recent[16];
    for (int g=0;g<16;g++) {
        double sum=0;
        for (int j=0;j<4;j++) sum+=power[4*g+j];
        recent[g]=encode(sum/4,scale);
    }
    if (!id) for (auto &v:s.history) std::memcpy(v,recent,16);
    std::memcpy(x,s.history,sizeof s.history);
    std::memmove(s.history,s.history+1,7*16);
    std::memcpy(s.history[7],recent,16);
}

bool spectral(int n,int id) {
    if (method==Method::AI) reject_line(n);
    else {
        std::copy(s.pending,s.pending+n,current);
        std::fill(current+n,current+H,0.);
        output.processed+=n;
    }
    for (int i=0;i<H;i++) {
        z[i]={s.previous[i]*win[i],0};
        z[i+H]={current[i]*win[i+H],0};
        s.previous[i]=current[i];
    }
    fft(false);
    if (method==Method::Wiener) wiener(id);
    else {
        make_features(id);
        auto *pred=output.predictions[id];
        int64_t us=0;
        if (!pcg::run(output.features[id],pred,&us)) return false;
        output.invoke_us[id]=static_cast<uint32_t>(us);
        for (int b=0;b<K;b++) {
            double gain=(int(pred[b])+128)/256.;
            z[b].re*=gain; z[b].im*=gain;
            if (b>0 && b<H) z[F-b]={z[b].re,-z[b].im};
        }
    }
    fft(true);
    for (int i=0;i<H;i++) {
        if (id && output.produced<N)
            output.samples[output.produced++]=static_cast<float>(s.tail[i]+z[i].re*win[i]);
        s.tail[i]=z[i+H].re*win[i+H];
    }
    return true;
}
bool frame(int n,int64_t origin) {
    const int id=output.count;
    if (id>=Frames) return false;
    const int64_t t=esp_timer_get_time();
    switch (method) {
        case Method::Replay:
            for (int i=0;i<n;++i)
                output.samples[output.produced++]=static_cast<float>(s.pending[i]);
            output.processed+=n;
            break;
        case Method::Butter: iir(butter,n); break;
        case Method::Cheby1: iir(cheby1,n); break;
        case Method::Ellip: iir(ellip,n); break;
        default: if (!spectral(n,id)) return false;
    }
    int64_t end=esp_timer_get_time();
    if (output.produced && !output.first_output) output.first_output=end;
    if (output.produced==N) output.final_output=end;
    output.finished_us[id]=static_cast<uint32_t>(end-origin);
    output.frame_us[id]=static_cast<uint32_t>(end-t);
    output.count++;
    return true;
}
}
void prepare() {
    for (int k=0;k<F;k++) win[k]=std::sin(pi*k/F);
    for (int k=0;k<H;k++) roots[k]={std::cos(2*pi*k/F),-std::sin(2*pi*k/F)};
    for (int k=0;k<40;k++) line[k]={std::cos(2*pi*k/40),std::sin(2*pi*k/40)};
}
void reset(Method m) {
    method=m;
    std::memset(delay,0,sizeof delay);
    std::memset(&s,0,sizeof s);
    std::memset(&output,0,sizeof output);
}
bool push(const int16_t *input,int n,int64_t origin) {
    if (n<0 || n+s.n+output.processed>N) return false;
    for (int i=0;i<n;i++) {
        s.pending[s.n++]=input[i]/32768.;
        if (s.n==H) {
            if (!frame(H,origin)) return false;
            s.n=0;
        }
    }
    return true;
}
bool finish(int64_t origin) {
    if (s.n+output.processed!=N || output.count>=Frames) return false;
    if (s.n && !frame(s.n,origin)) return false;
    s.n=0;
    if (method!=Method::AI && method!=Method::Wiener)
        return output.count==Frames-1 && output.produced==N;
    return frame(0,origin) && output.count==Frames && output.produced==N;
}
}
