"""Paired CirCor validation. Pilot, DSP, new mask, then event-head ablation."""
import argparse
import os
import json
import time
os.environ.update(TF_CPP_MIN_LOG_LEVEL='2',TF_NUM_INTRAOP_THREADS='1',TF_NUM_INTEROP_THREADS='1')
from pcg import *
from scipy.ndimage import uniform_filter1d
from scipy.io import wavfile
import tensorflow as tf

LEVELS=(-5,0,5)
GROUPS={'white':'main','pink':'main','bursts':'main','hum':'hum50','mixed':'mixed','none':'reference','brown':'stress'}
GRID = tuple(range(15,66,5))
SOS = signal.butter(2,[25,180],btype='bandpass',fs=SR,output='sos')


class Lite:
    def __init__(self, path):
        self.net=tf.lite.Interpreter(model_path=str(path),num_threads=1)
        self.net.allocate_tensors()
        i=self.net.get_input_details()[0]
        o=self.net.get_output_details()[0]
        self.i,self.o=i['index'],o['index']
        self.s,self.b=i['quantization']
        self.so,self.bo=o['quantization']
        self.k=o['shape'][1]
        assert i['dtype']==o['dtype']==np.int8

    def __call__(self, f):
        x=np.clip(np.rint(f/self.s)+self.b,-128,127).astype(np.int8)
        y=np.empty((len(f),self.k),dtype=np.int8)
        for j in range(len(f)):
            self.net.set_tensor(self.i,x[j:j+1])
            self.net.invoke()
            y[j]=self.net.get_tensor(self.o)[0]
        return (y.astype('float32')-self.bo)*self.so


def envelope(y):
    # Same band, smoothing, minimum peak distance and prominence as the pilot.
    b=signal.sosfiltfilt(SOS,y)
    env=np.sqrt(np.maximum(uniform_filter1d(b*b,80),0))
    return signal.find_peaks(env,distance=320,prominence=.5*np.median(env))[0]


def match(peaks,refs,valid):
    peaks=peaks[(peaks>=0)&(peaks<len(valid))]
    peaks=peaks[valid[peaks]]
    j=tp=0
    for a in refs:
        while j<len(peaks) and peaks[j]<a-160:
            j+=1
        if j<len(peaks) and peaks[j]<=a+160:
            tp+=1
            j+=1
    return dict(tp=tp,fp=len(peaks)-tp,fn=len(refs)-tp)


def wiener(z):
    p=np.abs(z)**2
    # Order 3 (zero-based) is scipy.ndimage.percentile_filter(...,20,size=16).
    trail=np.lib.stride_tricks.sliding_window_view(np.pad(p,((15,0),(0,0)),mode='edge'),16,axis=0)
    noise=np.partition(trail,3,axis=-1)[:,:,3]/(-np.log(.8))
    smooth=signal.lfilter([.55],[1,-.45],p,axis=0,zi=.45*p[:1])[0]
    return z*np.clip(1-noise/(smooth+1e-16),.04,1)


def estimate(x, pilot, joint, noise):
    z=old.stft(x)
    output={'raw':x, 'pilot':old.synth(z*pilot(old.features(z)),len(x)),
            'wiener':old.synth(wiener(z),len(x))}
    line = reject_line(x)
    output['line_only']=line
    if noise in ('hum','mixed'):
        output['net_only']=old.synth(z*joint(features(z))[:,:K],len(x))
    q=old.stft(line)
    pred=joint(features(q))
    output['d02_mask']=old.synth(q*pred[:,:K],len(x))
    return output,pred[:,K]


def run(shard,total,limit=None):
    t=time.monotonic()
    previous=ROOT.parent/'pcg_pilot/results/mask_int8.tflite'
    assert sha(previous.read_bytes())=='3ad11f297c4a016a2268498c92a13af52b5061a610def618e57358947701a233'
    pilot=Lite(previous)
    joint=Lite(OUT/'mask_int8.tflite')
    examples=set()
    rows=[]
    example_id=None
    count=0
    for idx,(r,s,ann) in enumerate(data('validation')):
        if idx%total!=shard:
            continue
        n=len(s)
        refs,valid=events(ann,n)
        if r['event_qc']!='ok':
            assert not len(refs) and not valid.any()
        if example_id is None and len(refs)>=25 and valid.sum()/n>.75 and shard==0:
            example_id=r['record']
        power=np.mean(s*s)
        assert power>0
        for noise,group in GROUPS.items():
            for level in (LEVELS if noise!='none' else (0,)):
                x=mix(s,'eval/validation/'+r['record'],noise,level)
                if noise!='none':
                    assert abs(10*np.log10(power/np.mean((x-s)**2))-level)<1e-6
                meta=dict(subject=r['subject'],record=r['record'],group=group,noise=noise,
                          snr=level if noise!='none' else '',valid_samples=int(valid.sum()),
                          events=len(refs),samples=n)
                waves,pred=estimate(x,pilot,joint,noise)
                for method,y in waves.items():
                    mse=np.mean((y-s)**2)
                    assert np.isfinite(mse)
                    gain=10*np.log10(power/max(mse,1e-24))-level if noise!='none' else ''
                    metrics=dict(gain_db=gain,nrmse_pct=100*np.sqrt(mse/power))
                    rows.append(dict(**meta,method=method,**metrics,**match(envelope(y),refs,valid)))
                assert method=='d02_mask'
                # One-frame local maximum, 2 hops minimum spacing. Offset accounts
                # for the event head's causal decision delay, not a faster device.
                peaks=signal.find_peaks(pred,distance=2)[0]
                for thr in GRID:
                    times=(peaks[pred[peaks]>=thr/100]-DELAY)*H
                    rows.append(dict(**meta,method=f'head{thr}',**metrics,**match(times,refs,valid)))
                if r['record']==example_id and noise in ('hum','mixed') and level==0 and not limit:
                    examples.add(noise)
                    np.savez(OUT/(noise+'_example.npz'),record=example_id,ref=s,**waves,
                             prob=pred,refs=refs,valid=valid)
        count+=1
        if count%20==0 or count==1:
            print(shard,count,'%.1fs'%(time.monotonic()-t),flush=True)
        if limit and count>=limit:
            break
    if not limit:
        if shard==0:
            assert len(examples)==2
        assert count==len(range(shard,489,total))
        save_csv(f'part_{shard}_of_{total}.csv',rows)
    print('done',shard,count,len(rows),'%.1fs'%(time.monotonic()-t),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--total',type=int,default=1)
    p.add_argument('--limit',type=int)
    args=p.parse_args()
    run(args.shard,args.total,args.limit)
