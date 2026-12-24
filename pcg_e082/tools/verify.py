"""Re-score MCU outputs with the frozen NumPy implementation and audit visit timing."""
import argparse
import csv
import json
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent/'pcg_d05'))
import core

E = ROOT/'evidence'
def crc(data):
    return f'{zlib.crc32(data):08x}'

def table(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def fields(line):
    return dict(kv.split('=',1) for kv in line.split()[1:])

def audit_log(base, command, source_crc, probe):
    lines = base.with_suffix('.log').read_text().splitlines()
    assert lines[0].split()[1]==command
    timed = command!='a'
    assert [s.split()[0] for s in lines[1:]]==(['STREAM','TIME','SCORE'] if timed else ['BATCH'])
    d = {k:v for line in lines[1:] for k,v in fields(line).items()}
    buf = base.with_suffix('.bin').read_bytes()
    assert len(buf)==16000 and crc(buf)==d['pcm_crc'] and d['input_crc']==source_crc
    assert d['samples']=='4000' and d['frames']=='33' and int(d['classifier_us'])>0
    actual = float(d['score'])
    reference = core.score(np.frombuffer(buf,dtype='<f4').astype(float),probe)
    threshold = probe['threshold'].item()
    assert abs(actual-reference)<1e-4, (base, actual, reference)
    assert (actual>=threshold)==(reference>=threshold)==int(d['alert'])
    res = dict(input_crc=source_crc,pcm_crc=d['pcm_crc'],board_score=actual,host_same_wave_score=reference,
               classifier_abs_error=abs(actual-reference),alert=int(d['alert']),classifier_us=int(d['classifier_us']))
    if timed:
        b = (0,250,800)[int(command[2])]
        o = (0,400,2000)[int(command[3])]
        assert int(d['block'])==2*b and int(d['offset'])==o
        assert d['clip']==command[1] and d['method']=='4' and d['input']=='4000'
        assert d['dropped']==d['overflow']=='0'
        release = ((2000+o+b-1)//b*b-o if b else 2000)*1000
        assert abs(int(d['release_us'])-release)<1000
        t = int(d['decision_us'])
        assert t>=int(d['last_us'])+int(d['classifier_us']) and int(d['stack_left'])>1024
        res.update(block_ms=b,offset_ms=o,decision_us=t,
                   **{k:int(d[k]) for k in ('release_us','last_us','frame_max_us','min_gap','max_gap',
                                            'outside','heap_min','stack_left')})
    return res

def audit_counter(folder,n):
    def count(file):
        line, = [s for s in (folder/file).read_text().splitlines() if s.startswith('RAM ')]
        return int(fields(line)['invokes'])
    assert count('end.txt')-count('start.txt')==1+33*n
    assert len(list(folder.glob('*.bin')))==len(list(folder.glob('*.log')))==n

def visits(rows,timed):
    groups = defaultdict(list)
    for r in rows:
        groups[r['visit']].append(r)
    counts = dict(positive=0,absent=0,tp=0,fp=0)
    if timed:
        counts.update(tp_by2500=0,fp_by2500=0,fp_after2500_to3000=0,timeout_visits=0)
    for sites in groups.values():
        assert len(sites)==4 and {r['site'] for r in sites}==set(core.SITES)
        pos = sites[0]['group']=='weak'
        counts['positive' if pos else 'absent']+=1
        hits = [r for r in sites if r['alert'] and (not pos or r['audible'])]
        if hits:
            counts['tp' if pos else 'fp']+=1
        if timed:
            # The visit requires scores from all four sites. No incomplete visit is a TN.
            if any(r['decision_us']>3000000 for r in sites):
                counts['timeout_visits']+=1
                continue
            if hits:
                first = min(r['decision_us'] for r in hits)
                if first<=2500000:
                    counts['tp_by2500' if pos else 'fp_by2500']+=1
                elif not pos:
                    counts['fp_after2500_to3000']+=1
    return counts

def main():
    global E
    parser=argparse.ArgumentParser()
    parser.add_argument('--batch-only',action='store_true')
    parser.add_argument('--folder',type=Path,default=E)
    args=parser.parse_args()
    E=args.folder
    lock=core.check_lock()
    probe=core.get_probe()
    assert lock['choice']['threshold']==probe['threshold'].item()
    hashes=json.loads((core.OUT/'verified.json').read_text())['files']
    assert core.sha((core.OUT/'formal_test_0.csv').read_bytes())==hashes['formal_test_0.csv']
    ref={r['record']:r for r in core.read('formal_test_0.csv') if r['noise']=='none' and r['method']=='int8'}
    held=[r for r in core.cohort('test') if r['use']]
    assert len(held)==len(ref)==316
    batch={}
    for r,x in core.source(held):
        key=r['record']
        old=ref[key]
        assert core.sha(x.tobytes())==old['input_hash']
        raw=(x*32768).astype('<i2').tobytes()
        res=audit_log(E/'batch'/key,'a',crc(raw),probe)
        batch[key]=dict(record=key,visit=r['visit'],site=r['site'],group=r['group'],audible=int(old['audible']),
                        **res,d05_score=float(old['score']),d05_alert=int(old['alert']),
                        pipeline_abs_error=abs(res['board_score']-float(old['score'])))
    audit_counter(E/'batch',316)
    rows=list(batch.values())
    table(E/'batch_scores.csv',rows)
    summary=visits(rows,False)
    summary.update(recordings=len(rows),classifier_flips=0,
                   pipeline_flips=sum(r['alert']!=r['d05_alert'] for r in rows),
                   max_classifier_error=max(r['classifier_abs_error'] for r in rows),
                   max_pipeline_error=max(r['pipeline_abs_error'] for r in rows),
                   median_classifier_us=float(np.median([r['classifier_us'] for r in rows])),
                   max_classifier_us=max(r['classifier_us'] for r in rows))
    print('batch',summary,flush=True)
    (E/'batch_check.json').write_text(json.dumps(summary,indent=2)+'\n')
    if args.batch_only:
        return
    panel=set()
    for group in ('weak','absent'):
        panel.update(sorted({r['visit'] for r in rows if r['group']==group})[:2])
    paced=[]
    stats=[]
    audit_counter(E/'paced',96)
    for phase in range(3):
        for block in (1,2):
            group=[]
            for r in rows:
                if r['visit'] not in panel:
                    continue
                key=r['record']
                base=E/'paced'/f'{key}_{block}_{phase}'
                out=audit_log(base,f'm3{block}{phase}',r['input_crc'],probe)
                assert base.with_suffix('.bin').read_bytes()==(E/'batch'/f'{key}.bin').read_bytes()
                assert out['board_score']==r['board_score'] and out['alert']==r['alert']
                group.append(dict(**{k:r[k] for k in ('record','visit','site','group','audible')},**out))
            assert len(group)==16
            paced.extend(group)
            t=np.array([r['decision_us'] for r in group])
            stats.append(dict(offset_ms=out['offset_ms'],block_ms=out['block_ms'],sites=len(group),
                              first_to_score_min_ms=t.min()/1000,first_to_score_median_ms=np.median(t)/1000,
                              first_to_score_max_ms=t.max()/1000,sites_by2500=int((t<=2500000).sum()),
                              sites_by3000=int((t<=3000000).sum()),**visits(group,True)))
    table(E/'paced_scores.csv',paced)
    table(E/'deadlines.csv',stats)
    pairs=[]
    for offset in (0,400,2000):
        def times(block):
            return {r['record']:r['decision_us'] for r in paced
                    if r['offset_ms']==offset and r['block_ms']==block}
        short,long=times(250),times(800)
        assert short.keys()==long.keys() and len(short)==16
        delta=np.array([long[k]-v for k,v in short.items()])/1000
        a,b=[r for r in stats if r['offset_ms']==offset]
        assert a['block_ms']==250 and b['block_ms']==800 and a['positive']==a['absent']==2
        def fp(row):
            return row['fp_by2500']+row['fp_after2500_to3000']
        pairs.append(dict(offset_ms=offset,paired_sites=len(short),
                          median_saved_ms=np.median(delta),min_saved_ms=delta.min(),max_saved_ms=delta.max(),
                          deltaS_pp=100*(a['tp_by2500']-b['tp_by2500'])/a['positive'],
                          deltaF_pp=100*(fp(a)-fp(b))/a['absent'],
                          delta_timeouts=a['timeout_visits']-b['timeout_visits']))
    table(E/'paired_timing.csv',pairs)
    for r in stats:
        print(r)
    print('Paced: 96 runs; zero drops/overflows; byte-identical with batch; classifier flips 0')
    for k in ('classifier_us','frame_max_us','outside','heap_min','stack_left'):
        values=[x[k] for x in paced]
        print(k,'min,median,max',min(values),np.median(values),max(values))

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("Run without -O to enable audit checks")
    main()
