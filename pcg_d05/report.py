"""Audit the locked outputs without rerunning inference or selecting parameters."""
from engine import *
from replay import release,OFFSETS,BLOCKS

def timing(scope,stats):
    out=[]
    for r in stats:
        if r['method']!='int8':
            continue
        for s in OFFSETS:
            for tail in (0,150,450,650,1050):
                current=[]
                for B in BLOCKS:
                    elapsed=release(s,B)+tail
                    late=elapsed>3000
                    current.append(dict(scope=scope,noise=r['noise'],offset_ms=s/2,assumed_tail_ms=tail,
                        block_ms=B/2,assumed_ms=elapsed,positives=r['positive'],controls=r['absent'],
                        timely_tp=r['tp'] if elapsed<=2500 else 0,fp_by2500=r['fp'] if elapsed<=2500 else 0,
                        fp_after2500=r['fp'] if 2500<elapsed<=3000 else 0,fp_by3000=r['fp'] if not late else 0,
                        timeout_visits=(r['positive']+r['absent']) if late else 0))
                a,b=current
                ds=(a['timely_tp']-b['timely_tp'])/r['positive']
                df=(a['fp_by3000']-b['fp_by3000'])/r['absent']
                for t in current:
                    t.update(deltaS=ds,deltaF=df)
                out+=current
    return out

def main():
    lock=check_lock()
    cases=[]
    all_people=set()
    counts=[]
    for split,parts in [('train',2),('validation',1),('test',1)]:
        rows=[r for i in range(parts) for r in read(f'formal_{split}_{i}.csv')]
        eligible={r['record']:r for r in cohort(split) if r['use']}
        assert len(rows)==len(eligible)*7*9
        people={r['subject'] for r in eligible.values()}
        assert not people & all_people
        all_people|=people
        by=defaultdict(dict)
        for r in rows:
            k=(r['record'],r['noise'])
            rec=eligible[r['record']]
            assert (r['subject'],r['visit'],r['audible'])==(rec['subject'],rec['visit'],rec['site_listed'])
            assert int(r['alert'])==int(float(r['score'])>=lock['choice']['threshold'])
            assert r['method'] not in by[k]
            by[k][r['method']]=r
        for (name,noise),data in by.items():
            assert noise in CONDITIONS and len(data)==9
            assert len({v['input_hash'] for v in data.values()})==1
            assert all(data['d02'][k]==data['int8'][k] for k in ('gain_db','score','error_pct','alert'))
            if noise!='none':
                assert abs(float(data['raw']['gain_db']))<1e-8
        sets={}
        for label in ('weak','absent'):
            subset=[v for v in eligible.values() if v['group']==label]
            sets[label]={r['visit'] for r in subset}
            counts.append(dict(split=split,group=label,visits=len(sets[label]),
                 people=len({r['subject'] for r in subset}),sites=len(subset),audible=sum(int(r['site_listed']) for r in subset)))
        assert not sets['weak'] & sets['absent']
        cases.extend(rows)
    assert len(all_people)==493 and len(cases)==511*4*7*9
    assert sum(r['audible'] for r in counts if r['group']=='weak')==94
    save('denominators.csv',counts)
    grouped=visits(cases)
    save('visit_scores.csv',grouped)
    scenarios=[]
    for scope in ('test','all','validation','train'):
        selected=[r for r in grouped if scope=='all' or r['split']==scope]
        summary=summarize(selected)
        assert len(summary)==63
        if scope=='all':
            assert (summary[0]['positive'],summary[0]['absent'])==(46,465)
        save(scope+'_summary.csv',summary)
        if scope in ('all','test'):
            scenarios+=timing(scope,summary)
    save('timing_scenarios.csv',scenarios)
    # Matched neural precision comparison on the independent data only.
    weights={'fp32':pcg.OUT/'mask_fp32.tflite','int8':pcg.OUT/'mask_int8.tflite','fp16w':OUT/'mask_fp16w.tflite'}
    ablation=[]
    table={(r['record'],r['noise'],r['method']):r for r in cases if r['split']=='test'}
    vtable={(r['visit'],r['noise'],r['method']):r for r in grouped if r['split']=='test'}
    for noise in CONDITIONS:
        for method,path in weights.items():
            pairs=[(r,table[i,k,'fp32']) for (i,k,m),r in table.items() if k==noise and m==method]
            vp=[(r,vtable[i,k,'fp32']) for (i,k,m),r in vtable.items() if k==noise and m==method]
            dg=[r['gain_db']-base['gain_db'] for r,base in vp] if noise!='none' else []
            ablation.append(dict(noise=noise,method=method,bytes=path.stat().st_size,sites=len(pairs),
               site_flips=sum(r['alert']!=base['alert'] for r,base in pairs),
               visit_flips=sum(r['hit']!=base['hit'] for r,base in vp),
               mean_score_difference=np.mean([abs(float(r['score'])-float(base['score'])) for r,base in pairs]),
               delta_gain_db=np.mean(dg) if dg else '',max_abs_delta_gain_db=max(map(abs,dg)) if dg else ''))
    save('bitwidth.csv',ablation)
    print(counts)
    print('PASS',len(cases),'paired site rows',len(scenarios),'scenario rows')

if __name__=='__main__':
    main()
