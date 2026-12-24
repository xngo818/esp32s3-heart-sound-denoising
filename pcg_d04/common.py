"""D04 common functions. No independent-test loader."""
import sys, csv, zipfile
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
from scipy import signal
from scipy.special import expit

HERE=Path(__file__).resolve().parent
DEST=HERE/'results'
DEST.mkdir(exist_ok=True)
sys.path.insert(0,str(HERE.parent/'pcg_d02'))
import pcg
from freeze import LOCK, RAW, PREFIX, SUMS, sha
from development import LOCK_DIGEST

SR=pcg.SR
SITES={'AV','MV','PV','TV'}
NOISES=('none','hum','white','pink','bursts','mixed')
METHODS=('raw','wiener','pilot','d02')
SOS={lo:signal.butter(4,[lo,400],fs=SR,btype='bandpass',output='sos') for lo in (25,100)}


def write(name,rows):
    with (DEST/name).open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def read(name):
    with (DEST/name).open() as f:
        return list(csv.DictReader(f))


def inventory(split):
    if split not in ('train','validation'):
        raise ValueError('development only')
    assert sha((LOCK/'SHA256SUMS').read_bytes())==LOCK_DIGEST
    hashes={p:h for h,p in (s.split() for s in (LOCK/'SHA256SUMS').read_text().splitlines())}
    fname=split+'.csv'
    assert sha((LOCK/fname).read_bytes())==hashes[fname]
    with (LOCK/fname).open() as f:
        rows=list(csv.DictReader(f))
    assert sha((RAW/'SHA256SUMS.txt').read_bytes())==SUMS
    sums={p:h for h,p in (s.split() for s in (RAW/'SHA256SUMS.txt').read_text().splitlines())}
    sites,valid,known=defaultdict(set),defaultdict(set),defaultdict(set)
    meta={}
    with zipfile.ZipFile(RAW/'circor.zip') as z:
        for r in rows:
            v=r['visit']
            if v not in meta:
                p='training_data/'+v+'.txt'
                body=z.read(PREFIX+p)
                assert sha(body)==sums[p]
                meta[v]=dict(s[1:].split(': ',1) for s in body.decode().splitlines() if s.startswith('#'))
            sites[v].add(r['site'])
            if r['event_qc']=='ok':
                valid[v].add(r['site'])
            known[r['subject']].add(r['visit_murmur'])
    output={}
    for r in rows:
        name=r['record']
        v=r['visit']
        d=meta[v]
        label=r['visit_murmur']
        assert label==d['Murmur'] and d['Murmur locations']==r['murmur_sites']
        full=SITES<=sites[v]
        complete=SITES<=valid[v]
        grade=d['Systolic murmur grading']
        audible=int(r['site_listed'])
        if label=='Unknown':
            group='unknown'
        elif label=='Absent':
            group='absent' if known[r['subject']]=={'Absent'} else 'other_visit'
        elif grade=='I/VI':
            group='grade1_full' if full else 'grade1_partial'
        elif grade in ('II/VI','III/VI'):
            group='grade23'
        else:
            group='no_systolic_grade'
        ok=r['event_qc']=='ok' and r['site'] in SITES
        target=int(label=='Present' and audible and group.startswith('grade'))
        eligible=ok and (group=='absent' or target)
        score=ok and (group=='absent' or group.startswith('grade'))
        output[name]=dict(split=split,record=name,subject=r['subject'],visit=v,site=r['site'],
            group=group,label=label,grade=grade,timing=d['Systolic murmur timing'],
            outcome=d['Outcome'],listed=audible,full=int(full),complete=int(complete),
            qc=r['event_qc'],score=int(score),eligible=int(eligible),target=target)
    return output


def phases(ann,n):
    state=np.zeros(n,np.int8)
    for a,b,c in ann:
        start,end=round(a*SR)+20,round(b*SR)-20
        if c and end>start:
            state[start:end]=int(c)
    assert all(np.any(state==c) for c in (1,2,3,4))
    return state


def acoustic(x,state):
    # 64 ms Hann frames at 8 ms spacing. Fixed reference phase at frame centre.
    frames=np.lib.stride_tricks.sliding_window_view(x,128)[::16]
    t=state[64:64+16*len(frames):16]
    f=np.fft.rfftfreq(128,1/SR)
    edges=[25,65,100,150,220,300,400,520]
    spec=abs(np.fft.rfft(frames*np.hanning(128),axis=1))**2
    p=np.stack([spec[:,(f>=a)&(f<b)].sum(axis=1) for a,b in zip(edges,edges[1:])],axis=1)
    p=np.log10(p+1e-13)
    heart=(t==1)|(t==3)
    systole=t==2
    diastole=t==4
    assert systole.any() and heart.any() and diastole.any()
    h=np.median(p[heart],axis=0)
    d=np.median(p[diastole],axis=0)
    s=np.median(p[systole],axis=0)
    strong=np.percentile(p[systole],80,axis=0)
    return np.r_[s-d,s-h,strong-d,s-h[:2].mean()]


def fidelity(ref,y):
    a=np.sum(ref**2)
    b=np.sum(y**2)
    dot=np.sum(ref*y)
    assert a>1e-18
    return [100*dot/a,dot/np.sqrt(max(1e-30,a*b)),100*np.sqrt(np.sum((y-ref)**2)/a)]


def average(rows,keys):
    # Equal records within a site, then equal sites, visits and subjects.
    g=defaultdict(list)
    for r in rows:
        g[r['subject'],r['visit'],r['site']].append([float(r[k]) for k in keys])
    for _ in range(2):
        next_groups=defaultdict(list)
        for k,values in g.items():
            next_groups[k[:-1]].append(np.mean(values,axis=0))
        g=next_groups
    return {k[0]:np.mean(v,axis=0) for k,v in g.items()}
