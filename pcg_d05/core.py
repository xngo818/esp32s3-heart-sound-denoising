"""Frozen two-second audio interface. Only the scorer sees visit labels."""
import csv, json, sys, zipfile
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
from scipy import signal
from scipy.special import expit
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT.parent/'pcg_d02'))
import pcg
from freeze import LOCK,RAW,PREFIX,SUMS,audio,to_2k,sha
from development import LOCK_DIGEST
SR=2000
N=4000
SITES=('AV','MV','PV','TV')
CONDITIONS=('none','tone10','hum','white','pink','bursts','mixed')
GRID=(0.,.05,.10,.15,.20,.25,.30,.40)
IIR={k:signal.iirdesign([25,400],[15,500],1,40,ftype=k,fs=SR,output='sos')
     for k in ('butter','cheby1','ellip')}
FREQ=np.fft.rfftfreq(256,1/SR)
GUARD=np.interp(FREQ,[0,75,100,400,450,1000],[0,0,1,1,0,0])
def save(file,rows):
    with (OUT/file).open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
def read(file):
    with (OUT/file).open() as f:
        return list(csv.DictReader(f))
def cohort(split):
    assert split in ('train','validation','test')
    if split=='test':
        check_lock()
    f=split+'.csv'
    assert sha((LOCK/'SHA256SUMS').read_bytes())==LOCK_DIGEST
    assert sha((LOCK/f).read_bytes())==dict((p,h) for h,p in
            (s.split() for s in (LOCK/'SHA256SUMS').read_text().splitlines()))[f]
    with (LOCK/f).open() as fp:
        rows=list(csv.DictReader(fp))
    sums=(RAW/'SHA256SUMS.txt').read_bytes()
    assert sha(sums)==SUMS
    hashes={k:v for v,k in (s.split() for s in sums.decode().splitlines())}
    meta={}
    sites=defaultdict(set)
    with zipfile.ZipFile(RAW/'circor.zip') as z:
        for r in rows:
            v=r['visit']
            sites[v].add(r['site'])
            if v not in meta:
                p='training_data/'+v+'.txt'
                text=z.read(PREFIX+p)
                assert sha(text)==hashes[p]
                meta[v]=dict(s[1:].split(': ',1) for s in text.decode().splitlines() if s.startswith('#'))
    # Pick the first take by filename, without ranking audio or reading loudness.
    seen=set()
    for r in sorted(rows,key=lambda r:r['record']):
        v=r['visit']
        d=meta[v]
        assert d['Murmur']==r['visit_murmur']
        full=set(SITES)<=sites[v]
        group='other'
        if full and d['Murmur']=='Absent':
            group='absent'
        if full and d['Murmur']=='Present' and d['Systolic murmur grading']=='I/VI':
            group='weak'
        key=v,r['site']
        r['use']=int(group!='other' and r['site'] in SITES and key not in seen)
        seen.add(key)
        r['group']=group
        r['grade']=d['Systolic murmur grading']
    return rows

def source(rows,full=False):
    with zipfile.ZipFile(RAW/'circor.zip') as z:
        for r in rows:
            blob=z.read(PREFIX+'training_data/'+r['record']+'.wav')
            assert sha(blob)==r['wav_sha256']
            pcm=audio(blob,4000)
            assert len(pcm)>=16000
            y=to_2k(pcm if full else pcm[:16000])
            if full:
                assert sha(y)==r['pcm2k_sha256']
            x=np.frombuffer(y,dtype='<i2').astype(float)/32768
            assert full or len(x)==N
            yield r,x

def acoustic(x):
    """Waveform-only features. No site, segmentation, patient ID or diagnostic label."""
    frames=np.lib.stride_tricks.sliding_window_view(x,128)[::32]
    f=np.fft.rfftfreq(128,1/SR)
    edges=[25,65,100,150,220,300,400,520,800]
    p=abs(np.fft.rfft(frames*np.hanning(128),axis=1))**2
    b=np.stack([p[:,(f>=l)&(f<h)].sum(1) for l,h in zip(edges,edges[1:])],axis=1)
    log=np.log10(b+1e-12)
    low=np.log10(b[:,:2].sum(1)+1e-12)
    lo,med,hi=np.percentile(log,[10,50,90],axis=0)
    rel=log-low[:,None]
    return np.r_[med-np.median(low),hi-lo,hi-med,np.median(rel,axis=0),
                 np.mean(abs(np.diff(log,axis=0)),axis=0)]

def score(x,params):
    return float(expit(np.sum((acoustic(x)-params['mu'])/params['sd']*params['beta'][:-1])+params['beta'][-1]))
def get_probe():
    with np.load(OUT/'probe.npz') as a:
        return {k:a[k] for k in a.files}
def mix(x,name,noise,split):
    if noise=='tone10':
        t=np.sin(2*np.pi*10*np.arange(len(x))/SR)
        return x+t*pcg.old.rms(x)/pcg.old.rms(t)
    return pcg.mix(x,'D05/'+split+'/'+name,noise,0)
def masked(z,m,a):
    return z*(m+a*GUARD[None,:]*(1-m))
def decompose(x,model):
    z=pcg.old.stft(pcg.reject_line(x))
    return z,model(pcg.features(z))[:,:129]
def render(q,a,n=N):
    return pcg.old.synth(masked(*q,a),n)

def check_lock():
    lock=json.loads((OUT/'freeze.json').read_text())
    assert lock['split']==LOCK_DIGEST
    for f,h in lock['files'].items():
        assert sha((ROOT/f).read_bytes())==h,f
    return lock
