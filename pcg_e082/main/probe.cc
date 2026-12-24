#include "probe.h"
#include "frozen.h"
#include <algorithm>
#include <cmath>

namespace probe {
namespace {
constexpr int L=128, stride=32, rows=(4000-L)/stride+1;
static_assert(rows==122);
struct Complex { float r,i; };
struct Workspace {
    Complex z[L];
    float bands[8][rows],low[rows],rel[rows];
};
Workspace w;

void spectrum(const float* x) {
    auto &z=w.z;
    for(int i=0,j=0;i<L;++i) {
        z[j]={x[i]*frozen::win[i],0};
        int bit=L/2;
        while(bit && (j&bit)) { j^=bit; bit>>=1; }
        j|=bit;
    }
    for(int step=2;step<=L;step*=2) {
        for(int base=0;base<L;base+=step) {
            for(int k=0;k<step/2;++k) {
                const int i=base+k,j=i+step/2,h=k*(L/step);
                const float re=frozen::wr[h]*z[j].r-frozen::wi[h]*z[j].i;
                const float im=frozen::wr[h]*z[j].i+frozen::wi[h]*z[j].r;
                z[j]={z[i].r-re,z[i].i-im};
                z[i].r+=re; z[i].i+=im;
            }
        }
    }
}
// NumPy linear quantile of a sorted length-122 array at decile d.
double quantile(const float *a,int d) {
    const int u=(rows-1)*d, j=u/10;
    return ((10-u%10)*double(a[j])+(u%10)*double(a[j+1]))/10;
}
}

double score(const float* x) {
    for(int t=0;t<rows;++t) {
        spectrum(x+t*stride);
        float low=0;
        for(int b=0;b<8;++b) {
            float p=0;
            for(int i=frozen::edge[b];i<frozen::edge[b+1];++i) {
                const auto a=w.z[i];
                p+=a.r*a.r+a.i*a.i;
            }
            w.bands[b][t]=std::log10(p+1e-12f);
            if(b<2) low+=p;
        }
        w.low[t]=std::log10(low+1e-12f);
    }
    double feature[40];
    for(int b=0;b<8;++b) {
        auto *a=w.bands[b];
        double variation=0;
        for(int t=0;t<rows;++t) {
            w.rel[t]=a[t]-w.low[t];
            if(t) variation+=std::abs(a[t]-a[t-1]);
        }
        std::sort(a,a+rows);
        std::sort(w.rel,w.rel+rows);
        const double median=quantile(a,5), hi=quantile(a,9);
        feature[b]=median;
        feature[b+8]=hi-quantile(a,1);
        feature[b+16]=hi-median;
        feature[b+24]=quantile(w.rel,5);
        feature[b+32]=variation/(rows-1);
    }
    std::sort(w.low,w.low+rows);
    const double floor=quantile(w.low,5);
    double logit=frozen::beta[40];
    for(int j=0;j<40;++j) {
        const double xj=feature[j]-(j<8 ? floor : 0.);
        logit+=(xj-frozen::mu[j])/frozen::sd[j]*frozen::beta[j];
    }
    return 1./(1.+std::exp(-logit));
}
bool alert(double value) { return value>=frozen::threshold; }
}
