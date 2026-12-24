from core import *
from evaluate import Lite,wiener,tf

class FloatModel:
    def __init__(self,path=None):
        self.net=tf.lite.Interpreter(model_path=str(path or (pcg.OUT/'mask_fp32.tflite')),num_threads=1)
        self.net.allocate_tensors()
        self.i=self.net.get_input_details()[0]['index']
        self.o=self.net.get_output_details()[0]['index']
    def __call__(self,x):
        y=np.empty((len(x),130),np.float32)
        for i in range(len(x)):
            self.net.set_tensor(self.i,x[i:i+1])
            self.net.invoke()
            y[i]=self.net.get_tensor(self.o)[0]
        return y

def quant():
    return Lite(pcg.OUT/'mask_int8.tflite')

def measures(x,s):
    err=pcg.old.rms(x-s)/pcg.old.rms(s)
    return 100*err,-20*np.log10(max(err,1e-12))

def score_rows(rows,x,s,q,probe,noise,tag):
    scores=[]
    for m,y in rows.items():
        err,gain=measures(y,s)
        v=score(y,probe)
        assert len(y)==4000 and np.isfinite([err,gain,v]).all()
        scores.append(dict(split=q['split'],record=q['record'],subject=q['subject'],visit=q['visit'],
                  site=q['site'],noise=noise,method=m,score=v,alert=int(v>=probe['threshold']),
                  error_pct=err,gain_db=gain if noise!='none' else '',group=q['group'],
                  audible=q['site_listed'],input_hash=tag))
    return scores

def visits(rows):
    data=defaultdict(list)
    for r in rows:
        data[r['split'],r['visit'],r['noise'],r['method']].append(r)
    out=[]
    for (split,v,noise,m),a in data.items():
        assert len(a)==4 and set(z['site'] for z in a)==set(SITES)
        positive=a[0]['group']=='weak'
        hit=any(int(r['alert']) for r in a if not positive or int(r['audible']))
        out.append(dict(split=split,visit=v,subject=a[0]['subject'],noise=noise,method=m,
              positive=int(positive),hit=int(hit),gain_db=np.mean([float(z['gain_db']) for z in a])
              if noise!='none' else '',error_pct=np.mean([float(z['error_pct']) for z in a])))
    return out

def summarize(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r['noise'],r['method']].append(r)
    out=[]
    for (noise,m),a in sorted(groups.items()):
        pos=[r for r in a if r['positive']]
        neg=[r for r in a if not r['positive']]
        p,n=len(pos),len(neg)
        tp=sum(r['hit'] for r in pos)
        fp=sum(r['hit'] for r in neg)
        out.append(dict(noise=noise,method=m,positive=p,absent=n,tp=tp,fp=fp,
            tpr=100*tp/p,fpr=100*fp/n,accuracy=100*(tp+n-fp)/(p+n),
            balanced=50*(tp/p+1-fp/n),gain_db=np.mean([r['gain_db'] for r in a]) if noise!='none' else '',
            error_pct=np.mean([r['error_pct'] for r in a])))
    return out

def evaluate(split,alpha=None,limit=0,shard=0,parts=1):
    rows=[r for r in cohort(split) if r['use']][shard::parts]
    probe=get_probe()
    int8=quant()
    fp=FloatModel() if alpha is not None else None
    half=FloatModel(OUT/'mask_fp16w.tflite') if alpha is not None else None
    out=[]
    for j,(r,s) in enumerate(source(rows[:limit or None])):
        for noise in CONDITIONS:
            x=mix(s,r['record'],noise,split)
            if noise!='none':
                assert abs(measures(x,s)[1])<1e-6
            q=decompose(x,int8)
            if alpha is None:
                methods={f'{a:.2f}':render(q,a) for a in GRID}
            else:
                z=pcg.old.stft(x)
                methods=dict(raw=x,**{k:signal.sosfilt(f,x) for k,f in IIR.items()},
                  wiener=pcg.old.synth(wiener(z),N),d02=render(q,0),
                  fp32=render(decompose(x,fp),alpha),fp16w=render(decompose(x,half),alpha),
                  int8=render(q,alpha))
            out.extend(score_rows(methods,x,s,r,probe,noise,sha(x.tobytes())))
        if not j%200:
            print(split,j,len(rows),flush=True)
    return out
