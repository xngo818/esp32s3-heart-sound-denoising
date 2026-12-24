"""Materialise training features only for development data."""
from pcg import *
from collections import Counter
import json

CACHE.mkdir(exist_ok=True)
plan = []
for split, total, copies in [('train',775189,2),('validation',177173,1)]:
    dest = np.lib.format.open_memmap(CACHE/(split+'.npy'),mode='w+',dtype='float32',
                                     shape=(copies*total,DIM+2*(K+1)))
    offset = 0
    for j,(r,s,ann) in enumerate(data(split)):
        name = r['record']
        clean = old.stft(s)
        y,w = labels(ann,len(s),len(clean))
        rng = np.random.default_rng(key_seed(split+'/'+name))
        for copy,kind in enumerate(rng.choice(MODES, size=copies, replace=False)):
            snr = float(rng.uniform(-6,8)) if kind!='none' else 0.
            key = f'fit/{split}/{name}/{copy}'
            x = mix(s,key,kind,snr)
            z = old.stft(reject_line(x))
            p = np.abs(z)**2
            target = np.clip((clean*z.conj()).real/(p+1e-14),0,1)
            # Keep strong frames important, yet give quiet spectral bins weight.
            weights = (p/(p.mean()+1e-12))**.85
            weights /= max(weights.mean(),1e-9)
            dest[offset:offset+len(z)] = np.c_[features(z),target,y,weights,w]
            plan.append(dict(split=split,record=name,subject=r['subject'],copy=copy,
                             noise=kind,snr=snr,first=offset,frames=len(z),event_frames=int(w.sum())))
            offset += len(z)
        if j%300==0:
            print(split,j,offset,flush=True)
    assert offset==len(dest)
    dest.flush()
    assert np.isfinite(dest).all()
    print(split,offset,'labeled frames',dest[:,-1].sum(),flush=True)
    del dest
save_csv('fit_manifest.csv',plan)
print(Counter(r['noise'] for r in plan))
(CACHE/'ready').write_text(sha((OUT/'fit_manifest.csv').read_bytes()))
