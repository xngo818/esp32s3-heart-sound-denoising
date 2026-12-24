"""Matched full-record D04 measurements for the already selected setting."""
from engine import *
sys.path.append(str(ROOT.parent/'pcg_d04'))
from common import inventory,phases,fidelity,average,SOS
from run import injection

def main():
    choice=json.loads((OUT/'choice.json').read_text())['alpha']
    alpha=choice or .05
    inv=inventory('validation')
    eligible={r['record'] for r in inv.values() if r['eligible'] and r['group']=='grade1_full'}
    added={r['record'] for r in csv.DictReader((ROOT.parent/'pcg_d04/results/added_cases.csv').open())}
    assert len(eligible)==13 and len(added)==67
    model=quant()
    out=[]
    for r,s,ann in pcg.data('validation'):
        name=r['record']
        if name not in eligible|added:
            continue
        active=phases(ann,len(s))==2
        synthetic=name in added
        ref=injection(s,active,name) if synthetic else signal.sosfiltfilt(SOS[100],s)
        for noise in ('none','hum','white','pink','bursts','mixed'):
            x=pcg.mix(s,'eval/validation/'+name,noise,0)
            q=decompose(x,model)
            if synthetic:
                qu=decompose(x+ref,model)
            for a in (0.,alpha):
                y=render(q,a,len(s))
                delta=render(qu,a,len(s))-y if synthetic else signal.sosfiltfilt(SOS[100],y)
                p,c,e=fidelity(ref[active],delta[active])
                out.append(dict(kind='injected' if synthetic else 'real',noise=noise,alpha=a,
                    record=name,subject=r['subject'],visit=r['visit'],site=r['site'],
                    projection=p,cosine=c,error=e))
    save('guard_cases.csv',out)
    summary=[]
    for kind,f in [('injected','added_cases'),('real','real_cases')]:
        with (ROOT.parent/f'pcg_d04/results/{f}.csv').open() as file:
            base={(r['record'],r['noise']):float(r['projection' if kind=='injected' else 'projection100'])
                  for r in csv.DictReader(file) if r['method']=='d02'}
        for noise in ('none','hum','white','pink','bursts','mixed'):
            paired=[]
            for a in (0.,alpha):
                rows=[r for r in out if r['kind']==kind and r['noise']==noise and r['alpha']==a]
                if a==0:
                    assert max(abs(base[r['record'],noise]-r['projection']) for r in rows)<1e-6
                people=average(rows,['projection','cosine','error'])
                paired.append(np.stack([people[i] for i in sorted(people)]))
            b,t=paired
            assert len(b)==(67 if kind=='injected' else 5)
            summary.append(dict(kind=kind,noise=noise,alpha=alpha,people=len(b),
                old_projection=b[:,0].mean(),new_projection=t[:,0].mean(),
                old_error=b[:,2].mean(),new_error=t[:,2].mean(),old_cos=b[:,1].mean(),new_cos=t[:,1].mean(),
                closer=int(np.sum(abs(t[:,0]-100)<abs(b[:,0]-100)))))
    save('guard_summary.csv',summary)
    print('guard audit passed',len(out))

if __name__=='__main__':
    main()
