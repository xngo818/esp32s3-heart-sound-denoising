"""Video observations from a port-released session, using a verified creation timestamp.
No extrapolation across camera/meter outages. Inspect visibility before accepting output.
"""
import argparse
from datetime import datetime
import csv
from statistics import median,mean
import math
from pathlib import Path
from analyze_power import analyze
from run import audit,NAMES

def load(path):
    points=[]
    with path.open() as file:
        for line,r in enumerate(csv.DictReader(file),2):
            t=float(r['video_s'])
            if not math.isfinite(t) or (points and t<=points[-1][0]):raise ValueError('frame order')
            value=None
            if r['checked']=='1':
                v,a,w=[float(r[k]) for k in ('V','A','W')]
                if not (4<v<6 and 0<a<1 and 0<w<3 and abs(v*a-w)<=.0015):
                    raise ValueError(f'inconsistent line {line}')
                value=(v,a,w)
            points.append((t,line,value))
    return points

def select(points,run,epoch,mid,guard=3,shift=0):
    start=datetime.fromisoformat(run['approx_start']).timestamp()-epoch+shift
    end=start+float(run['seconds'])
    inside=[r for r in points if start+guard<=r[0]<end-guard]
    valid=[r for r in inside if r[2] and abs(r[2][0]-mid)<=.10]
    return start,end,inside,valid

def stats(t0,t1,inside,valid,guard):
    if len(valid)<6:raise ValueError('insufficient readings')
    t=[r[0] for r in valid]
    w=[r[2][2]*1000 for r in valid]
    integral=math.fsum((b-a)*(v+u)*.5 for a,b,v,u in zip(t,t[1:],w,w[1:]))
    span=t[-1]-t[0]
    n=len(valid)
    return [len(inside),n,100*n/len(inside),span,
        max([t[0]-t0-guard,t1-guard-t[-1]]+[b-a for a,b in zip(t,t[1:])]),
        integral/span,mean(w),median(w),min(w),max(w)]

def run_analysis(args):
    original=args.session/'board/serial.log'
    windows=audit(original)
    if tuple(r['mode'] for r in windows)!=NAMES:raise ValueError('require full board run')
    epoch=args.origin.timestamp()
    points=load(args.ocr)
    mid=median(val[0] for t,n,val in points if val)
    print('video span',points[0][0],points[-1][0],'median V',mid)
    ready=True
    selected=[]
    coverage=[]
    for i,r in enumerate(windows,1):
        t0,t1,inside,good=select(points,r,epoch,mid)
        if t0<points[0][0] or t1>points[-1][0]: raise ValueError('truncated recording')
        val=stats(t0,t1,inside,good,3)
        print(r['mode'],round(t0,2),round(t1,2),*[round(x,3) for x in val])
        # Require near-continuous display, not just scattered reads after resets.
        ready &= val[2]>=20 and val[3]>=108 and val[4]<=2.0
        selected.extend([[i,round(t-t0,5),format(d[2],'.4f'),f'{args.ocr.name}#L{n}@{t:.5f}s'] for t,n,d in good])
        for guard,shift in [(3,0),(3,-1),(3,1),(5,0)]:
            vals=stats(*select(points,r,epoch,mid,guard,shift),guard)
            coverage.append([i,r['mode'],guard,shift,*[round(x,6) for x in vals]])
    if not ready:print('Review failed: sparse or interrupted display.')
    if not args.out:return
    if not ready:raise ValueError('failed sampling checks')
    out=args.out
    out.mkdir(exist_ok=False)
    (out/'serial.log').write_bytes(original.read_bytes())
    (out/'alignment.txt').write_text(f'Video zero {args.origin.isoformat()}\nGuard 3 s, check +/-1 s and 5 s guard.\nSource {args.ocr.name}\n')
    for name,header,rows in [('readings','window,elapsed_s,power_W,source',selected),
                              ('sensitivity','window,mode,guard_s,window_shift_s,frames,accepted,accepted_pct,span_s,max_gap_s,weighted_mW,arithmetic_mW,median_mW,min_display_mW,max_display_mW',coverage)]:
        with (out/(name+'.csv')).open('x',newline='') as f:
            w=csv.writer(f)
            w.writerow(header.split(','))
            w.writerows(rows)
    results=analyze(out,'video')
    for row,check in zip(results,coverage[::4]):
        if abs(row['estimated_mean_mW']-check[9])>.00002:raise ValueError('integration disagreement')
    display=['mode','board_s','cycles','points','span_s','max_gap_s','estimated_mean_mW','estimated_mJ_per_clip',
        'delta_idle_mW','delta_replay_mW','delta_replay_mJ_per_clip']
    with (out/'comparison.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(display)
        for row in results:
            w.writerow([round(row[k],4) if isinstance(row.get(k),float) else row.get(k,'') for k in display])

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('session',type=Path)
    ap.add_argument('ocr',type=Path)
    ap.add_argument('origin',type=datetime.fromisoformat,help='Video zero, ISO 8601 with time zone')
    ap.add_argument('--out',type=Path,help='Only after timing and display review. New directory.')
    args=ap.parse_args()
    if args.origin.tzinfo is None:ap.error('timezone required')
    run_analysis(args)
