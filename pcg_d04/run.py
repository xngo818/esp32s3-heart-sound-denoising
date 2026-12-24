"""Paired denoising with frozen D02 inference, including weak-signal interventions."""
from common import *
import json
from evaluate import Lite,wiener

def injection(s,active,name):
    rng=np.random.default_rng(pcg.key_seed('d04/'+name))
    u=signal.sosfiltfilt(SOS[100],rng.standard_normal(len(s)))
    bounds=np.flatnonzero(np.diff(np.r_[False,active,False].astype(int))).reshape(-1,2)
    window=np.zeros(len(s))
    for a,b in bounds:
        window[a:b]=signal.windows.tukey(b-a,.5)
    u*=window
    u*=.1*pcg.old.rms(s)/pcg.old.rms(u[active])
    assert abs(20*np.log10(pcg.old.rms(u[active])/pcg.old.rms(s))+20)<1e-9
    return u


def run(shard,total):
    inv=inventory('validation')
    if shard==0:
        write('validation_inventory.csv',list(inv.values()))
    chosen={}
    for r in sorted(inv.values(),key=lambda r:(int(r['visit']),r['record'])):
        if r['group']=='absent' and r['eligible'] and r['complete'] and r['site']=='MV':
            chosen.setdefault(r['subject'],r['record'])
    pilot_path=HERE.parent/'pcg_pilot/results/mask_int8.tflite'
    d02_path=pcg.OUT/'mask_int8.tflite'
    assert sha(pilot_path.read_bytes())=='3ad11f297c4a016a2268498c92a13af52b5061a610def618e57358947701a233'
    assert sha(d02_path.read_bytes())=='15669c63c14c03050a334f9541b097e75cced381570f72201f6e280cbd86b197'
    info=json.loads((DEST/'probe.json').read_text())
    assert sha((DEST/'probe.npz').read_bytes())==info['sha256']
    with np.load(DEST/'probe.npz') as a:
        mu,std,beta=a['mu'],a['std'],a['beta']
    pilot,model=Lite(pilot_path),Lite(d02_path)

    def process(x):
        z=pcg.old.stft(x)
        q=pcg.old.stft(pcg.reject_line(x))
        return {'raw':x,'wiener':pcg.old.synth(wiener(z),len(x)),
                'pilot':pcg.old.synth(z*pilot(pcg.old.features(z)),len(x)),
                'd02':pcg.old.synth(q*model(pcg.features(q))[:,:pcg.K],len(x))}

    cases,paired=[],[]
    for idx,(src,s,ann) in enumerate(pcg.data('validation')):
        name=src['record']
        r=inv[name]
        if idx%total!=shard or not r['score']:
            continue
        state=phases(ann,len(s))
        active=state==2
        assert np.any(active)
        ref={lo:signal.sosfiltfilt(sos,s)[active] for lo,sos in SOS.items()}
        extra=name in chosen.values()
        if extra:
            u=injection(s,active,name)
        for noise in NOISES:
            x=pcg.mix(s,'eval/validation/'+name,noise,0)
            waves=process(x)
            if extra:
                inserted=process(x+u)
            if name=='33151_MV' and noise in ('hum','pink','none'):
                np.savez(DEST/(noise+'_example.npz'),ref=s,state=state,**waves)
            for method,y in waves.items():
                feats=(acoustic(y,state)-mu)/std
                score=expit((feats*beta[:-1]).sum()+beta[-1])
                out=dict(**r,noise=noise,method=method,score_pos=score,
                         n_systole=int(active.sum()),whole_error=100*pcg.old.rms(s-y)/pcg.old.rms(s))
                for lo,sos in SOS.items():
                    value=signal.sosfiltfilt(sos,y)[active]
                    metrics=fidelity(ref[lo],value)
                    out.update({k+str(lo):m for k,m in zip(('projection','cosine','error'),metrics)})
                cases.append(out)
                if extra:
                    delta=inserted[method]-y
                    projection,cosine,error=fidelity(u[active],delta[active])
                    paired.append(dict(subject=r['subject'],visit=r['visit'],site='MV',record=name,
                        noise=noise,method=method,projection=projection,cosine=cosine,error=error))
        if idx//total%30==0:
            print(shard,idx,len(cases),flush=True)
    write(f'real_{shard}.csv',cases)
    write(f'added_{shard}.csv',paired)
    print('done',shard,len(cases),len(paired),flush=True)

if __name__=='__main__':
    run(int(sys.argv[1]),4)
