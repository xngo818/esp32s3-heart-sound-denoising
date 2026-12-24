"""Host-only replay of section V, plus section III historical controls."""
from engine import *
from collections import deque
import math

OFFSETS=(0,800,4000)
BLOCKS=(500,1600)
def release(s,B):
    return (((s+N+B-1)//B)*B-s)/2

def packets(x,s,b):
    # Clip both partial packets. No pre- or post-period audio reaches inference.
    at=0
    while at<len(x):
        end=min(len(x),at+b-(at+s)%b)
        yield x[at:end]
        at=end

def streaming(pieces,net,alpha):
    H=128
    osc=np.exp(2j*np.pi*(np.arange(N)%40)/40)
    buf=np.empty(0)
    prev=tail=np.zeros(H)
    ema=None
    history=deque(maxlen=8)
    pos=0
    # Fixed-size 2 s experiment. Running sums, not a future-looking DFT.
    phasor=0j
    energy=0.
    # For a 2 s clip the prefix to subtract is always within the first cycle.
    qs,ps=[0j],[0.]
    output=[]
    def frame(current):
        nonlocal prev,tail,ema
        z=np.fft.rfft(np.r_[prev,current]*pcg.old.WIN)
        p=abs(z)**2
        ema=.1*p+.9*(p if ema is None else ema)
        scale=max(ema.mean(),1e-12)
        def norm(a):
            return np.clip(np.log10(a/scale+1e-6)/3,-1,1)
        short=norm(p[:64].reshape(16,4).mean(1))
        if not history:
            history.extend([short]*8)
        state=np.r_[ema[:32],ema[32:128].reshape(8,12).mean(1)]
        f=np.concatenate([norm(p),norm(state),*history]).astype('float32')
        history.append(short)
        m=net(f[None])[:,:129]
        y=np.fft.irfft(masked(z[None],m,alpha)[0],n=256)*pcg.old.WIN
        if output or pos>H:
            output.append(tail+y[:H])
        prev=current
        tail=y[H:]
    def consume(chunk):
        nonlocal pos,energy,phasor
        length=pos//40*40
        coef=0j
        if length:
            a=(phasor-qs[pos%40])/length
            power=(energy-ps[pos%40])/length
            coef=2*a*np.clip((2*abs(a)**2/max(power,1e-18)-.055)/.1,0,1)
        phase=osc[pos:pos+len(chunk)]
        clean=chunk-(coef*phase).real
        for v,w in zip(chunk*phase.conj(),chunk*chunk):
            phasor+=v
            energy+=w
            if len(qs)<40:
                qs.append(phasor)
                ps.append(energy)
        pos+=len(chunk)
        frame(np.pad(clean,(0,H-len(chunk))))
    for piece in pieces:
        buf=np.r_[buf,piece]
        while len(buf)>=H:
            consume(buf[:H])
            buf=buf[H:]
    if len(buf):
        consume(buf)
    assert pos==N
    frame(np.zeros(H))
    return np.concatenate(output)[:N]

def clips():
    data=ROOT.parent/'public_data'
    with (ROOT/'cw1_manifest.csv').open() as f:
        for r in csv.DictReader(f):
            name=r['record']
            contents=(data/f"training-{r['source']}__{name}.wav").read_bytes()
            assert sha(contents)==r['original_file_sha256']
            pcm=audio(contents,2000)[:24000]
            assert sha(pcm)==r['six_second_pcm_sha256']
            yield name,np.frombuffer(pcm,dtype='<i2').astype(float)/32768

def main():
    a=json.loads((OUT/'choice.json').read_text())['alpha']
    net=quant()
    probe=get_probe()
    delays=[]
    for s in OFFSETS:
        short,long=[release(s,b) for b in BLOCKS]
        delays.append(dict(offset_ms=s//2,release_250_ms=short,release_800_ms=long,
                release_saving_ms=long-short,tail_budget_250_ms=2500-short,tail_budget_800_ms=2500-long))
    save('release.csv',delays)
    counts=Counter(np.sign(release(s,1600)-release(s,500)) for s in range(8000))
    assert [counts[i] for i in (1,-1,0)]==[6500,1000,500]
    stages={k:[sos] for k,sos in IIR.items()}
    stages['springer']=[signal.butter(2,f,btype=t,output='sos',fs=SR) for f,t in [(400,'low'),(25,'high')]]
    details,control=[],[]
    for name,raw in clips():
        x=raw[:N]
        continuous=streaming([x],net,a)
        reference=render(decompose(x,net),a)
        refscore=score(continuous,probe)
        np.testing.assert_allclose(continuous,reference,atol=1e-10,rtol=0)
        e=signal.sosfilt(IIR['ellip'],x)
        for s in OFFSETS:
            for b in BLOCKS:
                pieces=list(packets(x,s,b))
                state=np.zeros((5,2))
                ell=[]
                for part in pieces:
                    y,state=signal.sosfilt(IIR['ellip'],part,zi=state)
                    ell.append(y)
                out=streaming(pieces,net,a)
                err=max(abs(out-continuous))
                eerr=max(abs(np.concatenate(ell)-e))
                assert len(out)==N and eerr==err==0 and score(out,probe)==refscore
                details.append(dict(record=name,offset_ms=s/2,block_ms=b/2,samples=len(out),
                    packets=len(pieces),elliptic_max=eerr,int8_max=err,score_delta=score(out,probe)-refscore,
                    vector_max=max(abs(continuous-reference))))
        zone=slice(4000,8000)
        ref=raw-raw[zone].mean()
        for freq in (0,10,50):
            x=ref.copy()
            if freq:
                tone=np.sin(2*np.pi*freq*(np.arange(len(x))/SR))
                x+=tone*(pcg.old.rms(ref[zone])/pcg.old.rms(tone[zone]))
            methods={}
            for method,chain in stages.items():
                y=x
                for sos in chain:
                    y=signal.sosfiltfilt(sos,y,padtype='odd',padlen=SR)
                methods[method]=y
            methods['d05_int8']=render(decompose(x,net),a,len(x))
            for m,y in methods.items():
                error,gain=measures(y[zone],ref[zone])
                control.append(dict(record=name,method=m,hz=freq,error_pct=error,recovery=gain))
    save('block_equality.csv',details)
    save('cw1_pairs.csv',control)
    summary=[]
    for m in methods:
        r=[v for v in control if v['method']==m]
        ten,fifty=[[v['recovery'] for v in r if v['hz']==f] for f in (10,50)]
        summary.append(dict(method=m,median10=np.median(ten),median50=np.median(fifty),
           improved50=sum(x>0 for x in fifty),no_tone_change=np.median([v['error_pct'] for v in r if not v['hz']])))
    assert len(details)==360 and summary[2]['improved50']==34
    save('cw1_check.csv',summary)
    print('PASS',len(details),'block pairs',max(r['vector_max'] for r in details))

if __name__=='__main__':
    main()
