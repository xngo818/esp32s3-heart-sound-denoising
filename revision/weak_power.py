from pathlib import Path
import os,sys
root=Path(os.environ.get('X',str(Path(__file__).resolve().parents[1])))
sys.path.insert(0,str(root/'pcg_d04'))
from run import *
def savecsv(name,a):
    with (Path('data')/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(a[0]));w.writeheader();w.writerows(a)
power=Path(os.environ.get('R',root))
p=list(csv.DictReader((power/'results/readings.csv').open()))
assert len(p)==15754
stats=[]
for j,row in enumerate(csv.DictReader((power/'pcg_power/measurement/comparison.csv').open()),1):
    t,v=np.array([(float(h['elapsed_s']),1000*float(h['power_W'])) for h in p if int(h['window'])==j]).T
    weights=np.diff(t); w=np.r_[weights,0]+np.r_[0,weights]
    mean=np.average(v,weights=w);sd=np.sqrt(np.average((v-mean)**2,weights=w))
    assert abs(mean-float(row['estimated_mean_mW']))<.000051
    stats.append(dict(mode=row['mode'],n=len(t),mean_mW=mean,within_sd_mW=sd,within_cv_pct=sd/mean*100))
savecsv('power_spread.csv',stats)
model=Lite(pcg.OUT/'mask_int8.tflite')
def filt(x):
    z=pcg.old.stft(pcg.reject_line(x))
    return pcg.old.synth(z*model(pcg.features(z))[:,:pcg.K],len(x))
inv=inventory('validation')
selected={}
for r in sorted(inv.values(),key=lambda r:(int(r['visit']),r['record'])):
    if r['group']=='absent' and r['eligible'] and r['complete'] and r['site']=='MV':
        selected.setdefault(r['subject'],r['record'])
assert len(selected)==67
ref={(r['record'],r['noise']):float(r['projection']) for r in (read('added_cases.csv') if (DEST/'added_cases.csv').exists() else []) if r['method']=='d02'}
results=defaultdict(list);ratios=[]
for src,s,ann in pcg.data('validation'):
    name=src['record']
    if name not in selected.values():continue
    active=phases(ann,len(s))==2
    signals={'100-400':injection(s,active,name)}
    env=np.zeros(len(s))
    for a,b in np.flatnonzero(np.diff(np.r_[False,active,False].astype(int))).reshape(-1,2):
        env[a:b]=signal.windows.tukey(b-a,.5)
    for freq in [100,150,200,250,300,350,400]:
        tone=env*np.sin(2*np.pi*freq*np.arange(len(s))/2000)
        signals[str(freq)]=tone*(.1*pcg.old.rms(s)/pcg.old.rms(tone[active]))
    for noise in ['hum','white']:
        x=pcg.mix(s,'eval/validation/'+name,noise,0)
        y=filt(x)
        for freq,u in signals.items():
            h=filt(x+u)
            val=fidelity(u[active],(h-y)[active])[0]
            results[noise,freq].append(val)
            if freq=='100-400':
                if ref:assert abs(val-ref[name,noise])<1e-7
                if noise=='white':
                    before=x-s;after=h-(s+u)
                    def energy(v):return np.dot(v,v)
                    def band(v):return signal.sosfiltfilt(SOS[100],v)[active]
                    ratios.append((energy(band(before))/energy(band(after)))/(energy(before)/energy(after)))
assert len(ratios)==67
savecsv('band_ratio.csv',[dict(noise='white',n=67,median=np.median(ratios),q1=np.percentile(ratios,25),q3=np.percentile(ratios,75),over_one=sum(x>1 for x in ratios))])
savecsv('projection.csv',[dict(noise=k[0],injection_Hz=k[1],n=len(v),mean_pct=np.mean(v),std_pct=np.std(v,ddof=1)) for k,v in results.items()])
