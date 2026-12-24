"""CirCor v1 development pipeline. No test access. Features use current/past frames only."""
import csv
import hashlib
import sys
import zipfile
from pathlib import Path
import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT.parent/'pcg_data'), str(ROOT.parent/'pcg_pilot')]
from development import recordings, LOCK_DIGEST
from freeze import PREFIX, RAW, sha
import signals as old

OUT = ROOT/'results'
OUT.mkdir(exist_ok=True)
CACHE = ROOT/'cache'
SR, N, H, K = old.SR, old.N, old.H, old.K
DELAY = 2
DIM = 129+40+8*16
SEED = 31402
MODES = ('white','pink','bursts','hum','none','mixed')


def save_csv(name, rows):
    with (OUT/name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def data(split):
    with zipfile.ZipFile(RAW/'circor.zip') as z:
        for row, pcm in recordings(split):
            tsv = z.read(PREFIX+'training_data/'+row['record']+'.tsv')
            assert sha(tsv) == row['tsv_sha256']
            ann = np.empty((0, 3))
            if row['event_qc']=='ok':
                ann = np.array([[float(v) for v in s.split()] for s in tsv.decode().splitlines() if s.strip()])
            yield row, pcm.astype(np.float64), ann


def events(ann, n):
    # Only score contiguous annotated runs. Drop 80 ms at either boundary so
    # incomplete events and uncertain labels are not counted as spurious beats.
    runs, centers = [], []
    for a,b,c in ann:
        if c == 0:
            continue
        a,b = round(a*SR), round(b*SR)
        if not runs or a > runs[-1][1]+2:
            runs.append([a,b])
        else:
            runs[-1][1] = max(runs[-1][1],b)
        if c in (1,3):
            centers.append((a+b)//2)
    valid = np.zeros(n, dtype=bool)
    for a,b in runs:
        if min(b,n)-a > 320:
            valid[a+160:min(b,n)-160] = True
    refs = np.asarray(centers, dtype=int)
    return refs[valid[refs]], valid


def key_seed(key):
    return int.from_bytes(hashlib.sha256(f'{SEED}/{key}'.encode()).digest()[:8], 'little')


def mix(s, key, noise, snr):
    if noise in ('white','pink','bursts','hum','none'):
        return old.mix(s, 'd02/'+key, noise, snr)
    if noise == 'mixed':
        # Independent line and broadband components with equal nominal energy.
        t = old.mix(s,'d02/'+key,'hum',0) + old.mix(s,'d02/'+key,'pink',0) - 2*s
    elif noise == 'brown':
        rng = np.random.default_rng(key_seed(key+'/brown'))
        t = signal.lfilter([1.], [1.,-np.exp(-2*np.pi*12/SR)],rng.normal(size=len(s)))
    else:
        raise ValueError(noise)
    t -= t.mean()
    return s + t*old.rms(s)*10**(-snr/20)/old.rms(t)


def reject_line(x):
    """Causal quadrature estimate updated per 128-sample block.

    Prior full blocks only. Use an integer number of 40-sample periods, at
    most 4 s. Gate by coherent energy, keep the first block unmodified.
    """
    n = len(x)
    osc = np.exp(2j*np.pi*(np.arange(n)%40)/40)
    end = np.arange(0,n,H)
    length = np.minimum(end//40*40,8000)
    start = end-length
    q = np.cumsum(x*osc.conj())
    p = np.cumsum(x*x)
    def window(c):
        return (c[end[1:]-1]-np.where(start[1:]>0,c[start[1:]-1],0))/length[1:]
    a = window(q)
    strength = 2*np.abs(a)**2 / np.maximum(window(p),1e-18)
    gate = np.clip((strength-.055)/.10,0,1)
    coef = np.r_[0j, 2*a*gate]
    return x-(np.repeat(coef,H)[:n]*osc).real


def features(z):
    power = abs(z)**2
    ema = signal.lfilter([.1],[1.,-.9],power,axis=0,zi=.9*power[:1])[0]
    scale = np.maximum(ema.mean(axis=1,keepdims=True),1e-12)
    def logp(a):
        return np.clip(np.log10(a/scale+1e-6)/3,-1,1)
    state = np.c_[ema[:,:32],ema[:,32:128].reshape(-1,8,12).mean(axis=2)]
    # Short, coarse history gives the event head temporal context without
    # requiring an RNN. Each past vector retains its own causal scale.
    bands = logp(power[:,:64].reshape(-1,16,4).mean(axis=2))
    history = np.lib.stride_tricks.sliding_window_view(
        np.pad(bands,((8,0),(0,0)),mode='edge'),8,axis=0)[:-1]
    return np.c_[logp(power),logp(state),history.transpose(0,2,1).reshape(len(z),-1)].astype('float32')


def labels(ann,n,frames):
    refs,valid = events(ann,n)
    times = (np.arange(frames)-DELAY)*H
    weight = ((times>=0)&(times<n)&valid[times.clip(0,n-1)]).astype(float)
    target = np.zeros(frames)
    if len(refs):
        i = np.searchsorted(refs,times)
        dist = np.minimum(abs(times-refs[(i-1).clip(0)]),abs(times-refs[i.clip(max=len(refs)-1)]))
        target = np.exp(-.5*(dist/(.035*SR))**2)
    return target,weight
