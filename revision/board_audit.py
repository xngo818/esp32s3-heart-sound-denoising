"""Compare archived raw binary outputs against board controls. No serial port access."""
import csv, re, os, sys, statistics as stat
from pathlib import Path
from collections import Counter,defaultdict
def require(test,context):
    if not test:raise ValueError(context)
def parse(file):
    return dict(re.findall(r'(\w+)=([^ \n]+)',file.read_text()))
def inspect(root):
    d=root/'pcg_stream/evidence/e06'
    base=(d/'continuous.bin').read_bytes()[:16000]
    require(len(base)==16000 and base==(root/'pcg_stream/evidence/e05/raw_0.bin').read_bytes()[:16000],'wrong control')
    paths=sorted(d.glob('trial_*.bin'))
    require(len(paths)==60,'need 60 trials')
    groups=Counter();times=defaultdict(dict)
    for j,path in enumerate(paths):
        a=parse(path.with_suffix('.log'))
        b=int(a['block']);o=int(a['offset'])
        require(path.read_bytes()==base and len(base)==16000,path)
        require(int(a['dropped'])==int(a['overflow'])==0 and int(a['samples'])==4000,path)
        groups[o,b]+=1
        times[o,j//2][b]=int(a['last_us'])
    require(groups==Counter({(o,b):10 for o in (0,400,2000) for b in (500,1600)}),groups)
    print('RQ1: 60/60 paced outputs match the continuous board output bit for bit, 240000 Float32 samples')
    print('RQ1 median savings (ms)', [stat.median((v[1600]-v[500])/1000 for (o,j),v in times.items() if o==off) for off in [0,400,2000]])
    base=root/'pcg_e082/evidence/batch';d=root/'pcg_e08/full79/runs'
    files=sorted(d.glob('*/*_[12]_[012].bin'));groups=defaultdict(dict);elapsed=[];profile=[]
    require(len(files)==1896,'need 1896 measured runs')
    for path in files:
        name,b,phase=path.stem.rsplit('_',2)
        a=parse(path.with_suffix('.log'));ref=parse(base/(name+'.log'))
        v=path.read_bytes()
        off=(0,400,2000)[int(phase)]
        require(len(v)==16000 and v==(base/(name+'.bin')).read_bytes(),path)
        require(a['input_crc']==ref['input_crc'] and int(a['offset'])==off and int(a['block'])==[0,500,1600][int(b)],path)
        require(int(a['dropped'])==int(a['overflow'])==0 and int(a['samples'])==4000 and int(a['frames'])==33,path)
        require(a['alert']==ref['alert'] and b not in groups[off,name],path)
        groups[off,name][b]=int(a['decision_us'])
        elapsed.append((int(a['classifier_us'])+int(a['frame_sum_us']))/20000)
        if 'consumer_us' in a:profile.append((100*int(a['consumer_us'])/int(a['span_us']),int(a['peak_cb_us']),int(a['cb_ge_500'])))
    require(len({n for off,n in groups})==316 and len(groups)==948 and all(len(x)==2 for x in groups.values()),'pairing')
    print('RQ2: all 7584000 Float32 samples agree with the respective batch board output')
    for off in (0,400,2000):
        saved=[(v['2']-v['1'])/1000 for (o,n),v in groups.items() if o==off]
        print('offset, n, min/median/max savings (ms)',off,len(saved),min(saved),stat.median(saved),max(saved))
    print('median summed frame and classifier elapsed time / 2 s (%)',stat.median(elapsed))
    if profile:
        require(len(profile)==1896,'mixed instrumentation')
        a,b,c=zip(*profile)
        print('median consumer share of one core (%), max observed callback body time (us), callbacks >=500 us',stat.median(a),max(b),sum(c))
    else:print('No task counters in these logs.')
if __name__=='__main__':inspect(Path(os.environ.get('X','.')))
