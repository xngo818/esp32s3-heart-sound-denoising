"""Subject-level estimates, threshold selection and paired uncertainty."""
import argparse
import json
from collections import defaultdict
from pcg import *

GROUPS = ('main','hum50','mixed','reference','stress')
METRICS = ['gain_db','nrmse_pct','fp_min','fn_min','f1_pct','precision_pct','recall_pct']
COLS = METRICS+['fp','fn','tp','minutes']


def subject_metrics(cases, by_level=False):
    data = defaultdict(lambda: np.zeros(7))
    for r in cases:
        group = r['group']+('/'+r['snr'] if by_level else '')
        d = data[group,r['method'],r['subject']]
        d += [float(r['gain_db'] or 'nan'),float(r['nrmse_pct']),1,
              int(r['tp']),int(r['fp']),int(r['fn']),int(r['valid_samples'])]
    grouped = defaultdict(dict)
    for (group,method,person),(gain,rmse,n,tp,fp,fn,samples) in data.items():
        minutes=samples/SR/60
        assert minutes>0 and tp+fn>0
        grouped[group,method][person]=[gain/n,rmse/n,fp/minutes,fn/minutes,
            200*tp/(2*tp+fp+fn),100*tp/max(tp+fp,1),100*tp/(tp+fn),fp,fn,tp,minutes]
    return grouped


def array(group):
    assert len(group)==131
    return np.asarray([group[k] for k in sorted(group)])


def stats(group):
    a=array(group)
    return dict(zip(COLS,list(a[:,:7].mean(axis=0))+list(a[:,7:].sum(axis=0))))


def clean(r):
    return {k:('' if not np.isfinite(x) else round(float(x),6)) if isinstance(x,(float,np.floating)) else x
            for k,x in r.items()}


def select(grouped):
    base=stats(grouped['main','pilot'])
    trials=[]
    for t in range(15,66,5):
        values=stats(grouped['main',f'head{t}'])
        eligible=all(values[m]<=base[m] for m in ('fp_min','fn_min'))
        trials.append(dict(threshold=t/100,eligible=eligible,**values))
    best=max(trials,key=lambda v:(v['eligible'],v['f1_pct']))
    save_csv('thresholds.csv',[clean(r) for r in trials])
    return best


def reports(grouped, by_level=False):
    summary=[]
    people=[]
    for (g,m),subj in grouped.items():
        summary.append(clean(dict(group=g,method=m,subjects=len(subj),**stats(subj))))
        for person,metrics in subj.items():
            people.append(clean(dict(group=g,method=m,subject=person,**dict(zip(COLS,metrics)))))
    if by_level:
        save_csv('by_level.csv',summary)
    else:
        save_csv('summary.csv',summary)
        save_csv('per_subject.csv',people)
        rng=np.random.default_rng(SEED)
        sample=rng.integers(0,131,(2000,131))
        pairs=[]
        for g in GROUPS:
            for ref in ('pilot','raw','wiener','d02_mask','line_only'):
                diff=array(grouped[g,'d02'])-array(grouped[g,ref])
                for i,k in enumerate(METRICS):
                    if not np.isfinite(diff[:,i]).all():
                        continue
                    lo,hi=np.percentile(diff[:,i][sample].mean(axis=1),[2.5,97.5])
                    pairs.append(clean(dict(group=g,contrast='d02-'+ref,metric=k,
                        change=diff[:,i].mean(),lo=lo,hi=hi)))
        save_csv('paired_deltas.csv',pairs)


def main(parts):
    cases=[]
    for j in range(parts):
        with (OUT/f'part_{j}_of_{parts}.csv').open() as f:
            cases.extend(csv.DictReader(f))
    cases.sort(key=lambda r:(r['record'],r['noise'],r['snr'],r['method']))
    selection=select(subject_metrics(r for r in cases if r['group']=='main'))
    chosen='head'+str(round(selection['threshold']*100))
    print('selected',selection)
    keep=[]
    for r in cases:
        if r['method'].startswith('head'):
            if r['method']!=chosen:
                continue
            r['method']='d02'
        keep.append(r)
    assert len(keep)==489*(19*6+6)
    assert len({(r['record'],r['noise'],r['snr'],r['method']) for r in keep})==len(keep)
    assert all(int(r['events'])==int(r['tp'])+int(r['fn']) for r in keep)
    assert all(abs(float(r['gain_db']))<1e-6 for r in keep if r['method']=='raw' and r['gain_db'])
    save_csv('cases.csv',keep)
    by_subject=subject_metrics(keep)
    reports(by_subject)
    reports(subject_metrics(keep,True),True)
    for group in GROUPS:
        for method in ('raw','pilot','wiener','line_only','net_only','d02_mask','d02'):
            if (group,method) in by_subject:
                s=stats(by_subject[group,method])
                print(group,method,*(round(float(s[k]),3) for k in METRICS[:5]))
    oldhum=stats(by_subject['hum50','pilot'])
    hum=stats(by_subject['hum50','d02'])
    base=stats(by_subject['main','pilot'])
    joint=stats(by_subject['main','d02'])
    result=dict(threshold=selection['threshold'],cases=len(keep),inputs=489*19,
                hum_gain_improved=bool(hum['gain_db']>max(0,oldhum['gain_db'])),
                main_fp_reduced=bool(base['fp_min']>joint['fp_min']),
                main_fn_not_increased=bool(base['fn_min']>=joint['fn_min']),
                main_f1_improved=bool(base['f1_pct']<joint['f1_pct']),
                model_sha256=sha((OUT/'mask_int8.tflite').read_bytes()),data_lock=LOCK_DIGEST)
    (OUT/'status.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--parts',type=int,default=1)
    main(p.parse_args().parts)
