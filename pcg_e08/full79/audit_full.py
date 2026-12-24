"""Check each fresh board run against the D05 lock and E08.2 accelerated waveform.
Use --progress for a read-only check of completed recordings. No simulated timestamps.
"""
from collections import Counter,defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median
import argparse
import csv
import json
import sys
import numpy as np

BASE=Path(__file__).resolve().parent
E082=BASE.parents[1]/'pcg_e082'
sys.path.insert(0,str(E082/'tools'))
from verify import core, fields, crc, audit_log, audit_counter, table
EVIDENCE=E082/'evidence'
T_POS,T_NEG=2_500_000,3_000_000
PHASE=(0,400,2000)
BLOCK=(250,800)

def verify_inputs():
    lock=core.check_lock()
    probe=core.get_probe()
    assert lock['choice']==dict(alpha=0.0,threshold=probe['threshold'].item())
    manifest=json.loads((core.OUT/'verified.json').read_text())
    assert manifest['plan_sha256']==core.sha((core.OUT/'freeze.json').read_bytes())
    for key in ('formal_test_0.csv','test_summary.csv'):
        assert manifest['files'][key]==core.sha((core.OUT/key).read_bytes())
    orig=[r for r in core.read('formal_test_0.csv') if r['noise']=='none' and r['method']=='int8']
    ref={r['record']:r for r in orig}
    cohort=[r for r in core.cohort('test') if r['use']]
    assert len(ref)==len(cohort)==len(orig)==316
    assert len(set(r['visit'] for r in cohort))==79 and len(set(r['subject'] for r in cohort))==75
    assert Counter(r['group'] for r in cohort)=={'weak':36,'absent':280}
    audit_counter(EVIDENCE/'batch',316)
    records={}
    for r,x in core.source(cohort):
        key=r['record']
        f=ref[key]
        assert f['split']=='test' and all(r[k]==f[k] for k in ('visit','site','subject','group'))
        assert int(f['audible'])==int(r['site_listed'])
        assert core.sha(x.tobytes())==f['input_hash']
        wave=(x*32768).astype('<i2').tobytes()
        assert len(wave)==8000 and (BASE/'pcm'/f'{key}.pcm').read_bytes()==wave
        accelerated=audit_log(EVIDENCE/'batch'/key,'a',crc(wave),probe)
        assert accelerated['alert']==int(f['alert'])
        records[key]=dict(record=key,subject=f['subject'],visit=f['visit'],site=f['site'],group=f['group'],
                          audible=int(f['audible']),d05_score=float(f['score']),d05_alert=int(f['alert']),
                          accelerated_score=accelerated['board_score'],input_hash=f['input_hash'],raw_crc=crc(wave))
    return records,probe

def count(lines):
    line,=[s for s in lines if s.startswith('RAM ')]
    return int(fields(line)['invokes'])

def audit_runs(records,probe,partial):
    index={name:j for j,name in enumerate(sorted(records))}
    seen=set()
    results=[]
    sessions=[]
    for folder in sorted((BASE/'runs').iterdir()):
        if not folder.is_dir():continue
        pre=(folder/'start.txt').read_text().splitlines()
        assert pre[0].startswith('E08.2 ') and 'status=OK' in pre[1] and 'model_crc=75df124e' in pre[1]
        assert 'different=0 max_abs=0' in pre[4] and 'pin=48 requested=0,0,0' in pre[3]
        last=count(pre)
        finished=sorted(folder.glob('*.done'))
        previous=None
        for k,marker in enumerate(finished):
            name=marker.stem
            assert name not in seen and name in records
            seen.add(name)
            r=records[name]
            marker_data=marker.read_text().splitlines()
            assert 'model_crc=75df124e' in marker_data[1] and 'status=OK' in marker_data[1]
            assert count(marker_data)==last+1+(k+1)*198
            batch=(EVIDENCE/'batch'/f'{name}.bin').read_bytes()
            signatures=set()
            for phase in range(3):
                order=(1,2) if (index[name]+phase)%2==0 else (2,1)
                for rank,b in enumerate(order,1):
                    path=folder/f'{name}_{b}_{phase}'
                    res=audit_log(path,f'm3{b}{phase}',r['raw_crc'],probe)
                    assert path.with_suffix('.bin').read_bytes()==batch,name
                    assert res['board_score']==r['accelerated_score'] and res['alert']==r['d05_alert'],name
                    first,*info=path.with_suffix('.log').read_text().splitlines()
                    stamp=first.split()[0]
                    host=datetime.fromisoformat(stamp)
                    assert host.tzinfo is not None and (previous is None or host>previous)
                    previous=host
                    d={field:v for line in info for field,v in fields(line).items()}
                    signatures.add((d['features_crc'],d['predictions_crc'],d['pcm_crc']))
                    block,offset=res['block_ms'],res['offset_ms']
                    assert (block,offset)==(BLOCK[b-1],PHASE[phase])
                    assert int(d['packets'])==(2000+offset+block-1)//block-offset//block
                    assert abs(int(d['input_us'])-1999500)<1000
                    assert res['last_us']-res['release_us']==int(d['tail_us'])>=0
                    assert 0<int(d['first_us'])<=res['last_us']<res['decision_us']
                    assert 0<res['frame_max_us']<=int(d['frame_sum_us'])
                    assert (res['outside']==0)==(res['min_gap']>=250 and res['max_gap']<=750)
                    results.append(dict(**r,session=folder.name,started=stamp,pair_order=rank,**res,
                        **{j:int(d[j]) for j in ('dropped','overflow','samples','frames','packets','input_us','tail_us',
                                                 'first_us','frame_sum_us','heap_total','allocated')},
                        features_crc=d['features_crc'],predictions_crc=d['predictions_crc']))
            assert len(signatures)==1 and previous<=datetime.fromisoformat(marker_data[0]),name
        end=folder/'end.txt'
        if end.exists():
            assert count(end.read_text().splitlines())==last+1+198*len(finished)
            audit_counter(folder,6*len(finished))
        elif not partial:
            # Interruption is explicit. An incomplete site with no marker must be replayed in a later session.
            assert folder!=sorted(p for p in (BASE/'runs').iterdir() if p.is_dir())[-1]
        sessions.append(dict(name=folder.name,records=len(finished),closed=end.exists(),
                             start_invokes=last,verified_timed_invokes=198*len(finished)))
    if not partial:assert seen==set(records) and len(results)==1896
    return results,sessions

def one_visit(sites):
    assert len(sites)==4 and {s['site'] for s in sites}==set(core.SITES)
    assert all(len({s[k] for s in sites})==1 for k in ('subject','visit','group','block_ms','offset_ms'))
    r=sites[0]
    weak=r['group']=='weak'
    assert r['group'] in ('weak','absent')
    hits=[s for s in sites if s['alert'] and (not weak or s['audible'])]
    first=min((s['decision_us'] for s in hits),default=None)
    late=sum(s['decision_us']>T_NEG for s in sites)
    early=first is not None and first<=T_POS
    by3=first is not None and first<=T_NEG
    return dict(**{k:r[k] for k in ('subject','visit','group','offset_ms','block_ms')},
                sites=4,eligible_sites=sum((not weak or bool(s['audible'])) for s in sites),
                sites_above_threshold='|'.join(s['site'] for s in sites if s['alert']),
                eligible_triggers='|'.join(s['site'] for s in hits),first_eligible_us=first,
                last_site_us=max(s['decision_us'] for s in sites),late_sites=late,
                timeout=int(late>0),detected=int(bool(hits)),timely_tp=int(weak and early),
                late_tp=int(weak and by3 and not early),early_fp=int(not weak and early),
                late_fp=int(not weak and by3 and not early),fp_by3=int(not weak and by3),
                tn_by3=int(not weak and not by3 and not late))

def summarize(group):
    byvisit=defaultdict(list)
    for row in group:byvisit[row['visit']].append(row)
    visits=[one_visit(sites) for sites in byvisit.values()]
    p=sum(v['group']=='weak' for v in visits)
    n=len(visits)-p
    assert (p,n)==(9,70) and len(group)==316
    tp=sum(v['detected'] for v in visits if v['group']=='weak')
    fp=sum(v['detected'] for v in visits if v['group']=='absent')
    t=np.array([s['decision_us'] for s in group])
    row=dict(offset_ms=group[0]['offset_ms'],block_ms=group[0]['block_ms'],sites=len(t),
             positive=p,absent=n,tp=tp,fp=fp,fn=p-tp,tn=n-fp,
             **{k:sum(v[k] for v in visits) for k in ['timely_tp','late_tp','early_fp','late_fp','fp_by3','tn_by3','timeout']},
             by2500=int(sum(t<=T_POS)),by3000=int(sum(t<=T_NEG)),min_ms=t.min()/1000,
             median_ms=median(t)/1000,p95_ms=round(float(np.percentile(t,95)/1000),6),max_ms=t.max()/1000,
             median_release_ms=median(s['release_us'] for s in group)/1000,
             median_tail_ms=median(s['tail_us'] for s in group)/1000,
             median_classifier_ms=median(s['classifier_us'] for s in group)/1000,
             median_us_after_release=median(s['decision_us']-s['release_us'] for s in group))
    assert row['fp_by3']==row['early_fp']+row['late_fp']
    return row,visits

def differences(summary,groups):
    a,b=summary
    assert a['block_ms']==250 and b['block_ms']==800 and a['offset_ms']==b['offset_ms']
    assert a['positive']==b['positive'] and a['absent']==b['absent']
    short,long=[{r['record']:r for r in g} for g in groups]
    assert set(short)==set(long) and len(short)==316
    pairs=[]
    for key,x in short.items():
        y=long[key]
        assert x['input_crc']==y['input_crc'] and x['pcm_crc']==y['pcm_crc']
        assert x['pair_order']+y['pair_order']==3
        pairs.append(dict(record=key,offset_ms=x['offset_ms'],first_block_ms=250 if x['pair_order']==1 else 800,
                          short_us=x['decision_us'],long_us=y['decision_us'],saved_us=y['decision_us']-x['decision_us'],
                          release_delta_us=y['release_us']-x['release_us']))
    delta=[r['saved_us'] for r in pairs]
    ds=a['timely_tp']-b['timely_tp']
    df=a['fp_by3']-b['fp_by3']
    dto=a['timeout']-b['timeout']
    return dict(offset_ms=a['offset_ms'],paired_sites=len(delta),short_first=sum(r['first_block_ms']==250 for r in pairs),
         median_saved_ms=median(delta)/1000,min_saved_ms=min(delta)/1000,max_saved_ms=max(delta)/1000,
         short_faster=sum(d>0 for d in delta),delta_timely_tp=ds,delta_fp_by3=df,
         deltaS_pp=100*ds/a['positive'],deltaF_pp=100*df/a['absent'],delta_timeout=dto,
         criterion_met=int(ds>0 and df<=0 and dto<=0)),pairs

def main(progress=False,out=BASE/'results'):
    if not __debug__:raise RuntimeError('audit needs assertions enabled')
    records,probe=verify_inputs()
    rows,sessions=audit_runs(records,probe,progress)
    print('Board audit',len(rows),'timed trials,',len(rows)//6,'complete recordings,',
          'sampling outliers',sum(s['outside'] for s in rows))
    if progress:return
    summaries,visits,pairs,diffs=[],[],[],[]
    for off in PHASE:
        groups=[]
        for block in BLOCK:
            group=[r for r in rows if (r['offset_ms'],r['block_ms'])==(off,block)]
            groups.append(group)
            row,v=summarize(group)
            summaries.append(row)
            visits.extend(v)
        d,p=differences(summaries[-2:],groups)
        diffs.append(d)
        pairs.extend(p)
    assert len(visits)==474 and len(pairs)==948
    original,=[r for r in core.read('test_summary.csv') if r['noise']=='none' and r['method']=='int8']
    for s in summaries:
        assert all(s[k]==int(original[k]) for k in ['tp','fp','positive','absent'])
    report=dict(sessions=sessions,unique_subjects=len({r['subject'] for r in rows}),visits=len({r['visit'] for r in rows}),
        sites=len(records),trials=len(rows),threshold=probe['threshold'].item(),
        sums={k:sum(s[k] for s in rows) for k in ('samples','frames','dropped','overflow','outside')},
        waveform_mismatches=0,decision_mismatches=0,
        max_abs_score_error_same_wave=max(s['classifier_abs_error'] for s in rows),
        max_abs_score_error_d05=max(abs(s['d05_score']-s['board_score']) for s in rows))
    for field in ('classifier_us','frame_max_us','min_gap','max_gap','stack_left','heap_min','allocated'):
        x=[s[field] for s in rows]
        report[field]=dict(min=min(x),median=median(x),max=max(x))
    out.mkdir(parents=True,exist_ok=True)
    for name,data in [('site_trials',rows),('visits',visits),('deadlines',summaries),
                      ('paired_sites',pairs),('effects',diffs)]:
        table(out/(name+'.csv'),data)
    (out/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    for d in diffs: print(d)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--progress',action='store_true')
    parser.add_argument('--out',type=Path,default=BASE/'results')
    args=parser.parse_args()
    main(args.progress,args.out)
