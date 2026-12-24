"""Public-PCG pilot. Everything after noise synthesis sees only the noisy samples."""
from pathlib import Path
import csv,hashlib,zlib
import numpy as np
from scipy import signal
from scipy.io import wavfile
from labels import root,source
OUT=root/'results'
OUT.mkdir(exist_ok=True)
SR,N,H,SEED=2000,256,128,314
K=N//2+1
WIN=np.sqrt(signal.windows.hann(N,sym=False))
LEVELS=(-5,0,5)
NOISES=('white','pink','bursts')
SPLIT={'b':'train','c':'train','e':'train','f':'train','d':'val','a':'test'}
def dump(name,rows):
 with (OUT/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def inventory():
 rows=[]
 for p in sorted(source.glob('training-?__*.wav')):
  rec=p.stem.split('__')[-1]; group=rec[0]
  meta=source/f'annotations__updated__training-{group}__REFERENCE_withSQI.csv'
  with meta.open() as f:lab={r[0]:r[1:] for r in csv.reader(f) if r}
  y,q=lab.get(rec,('',''))
  sr,x=wavfile.read(p);assert sr==SR and x.ndim==1 and x.dtype==np.int16
  split=SPLIT[group] if q=='1' else 'excluded'
  rows.append(dict(record=rec,source=group,split=split,label=y,sqi=q,seconds=len(x)/sr,
   sha256=hashlib.sha256(p.read_bytes()).hexdigest(),filename=p.name))
 assert len(set(r['sha256'] for r in rows))==len(rows)
 assert len(set(r['record'] for r in rows))==len(rows)
 return rows
def records(split):
 for r in inventory():
  if r['split']==split:
   x=wavfile.read(source/r['filename'])[1].astype(np.float64)/32768
   yield r['record'],x
def rms(x):return np.sqrt(np.mean(x*x))
def mix(x,key,noise,snr):
 rng=np.random.default_rng(zlib.crc32(f'{SEED}/{key}/{noise}'.encode()))
 n=len(x);z=rng.standard_normal(n)
 if noise=='pink':
  f=np.fft.rfftfreq(n,1/SR)
  z=np.fft.irfft(np.fft.rfft(z)/np.sqrt(np.maximum(f,10)),n)
 elif noise=='bursts':
  z=signal.sosfilt(signal.butter(3,[45,430],fs=SR,btype='bandpass',output='sos'),z)
  idx=np.arange(0,n+500,500)
  z*=.03+np.interp(np.arange(n),idx,rng.uniform(size=len(idx))**4)
 elif noise=='hum':
  z=np.sin(2*np.pi*50*np.arange(n)/SR+rng.uniform(0,2*np.pi))
 elif noise=='none':return x.copy()
 else:assert noise=='white'
 z-=z.mean()
 return x+z*(rms(x)*10**(-snr/20)/rms(z))
def stft(x):
 # Pad just one hop before and 1-2 hops after a recording; never across records.
 y=np.pad(x,(H,H+(-len(x))%H))
 return np.fft.rfft(np.lib.stride_tricks.sliding_window_view(y,N)[::H]*WIN,axis=-1)
def synth(z,n):
 blocks=np.fft.irfft(z,n=N,axis=-1)*WIN
 return (blocks[:-1,H:]+blocks[1:,:H]).reshape(-1)[:n]
def features(z):
 # Per-bin causal exponential power estimate; no global signal level required.
 p=np.abs(z)**2
 state=signal.lfilter([.1],[1,-.9],p,axis=0,zi=.9*p[:1])[0]
 scale=np.maximum(state.mean(axis=1,keepdims=True),1e-12)
 feat=np.concatenate((p/scale,state/scale),axis=1)
 return np.clip(np.log10(feat+1e-6)/3,-1,1).astype('float32')
def trainpairs(split):
 X=[];Y=[];W=[]
 for name,s in records(split):
  clean=stft(s)
  for noise in NOISES:
   for db in LEVELS:
    key=f'{split}/{name}'
    z=stft(mix(s,key,noise,db))
    p=np.abs(z)**2
    # Real mask that minimises squared complex error, constrained to [0,1].
    mask=np.clip((clean*z.conj()).real/(p+1e-14),0,1)
    weight=p/(p.mean()+1e-12)
    X.append(features(z));Y.append(mask);W.append(weight)
 return tuple(np.concatenate(v).astype('float32') for v in (X,Y,W))
