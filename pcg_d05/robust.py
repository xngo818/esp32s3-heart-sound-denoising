"""Development revision 2. Fit a single noise-augmented classifier on train only."""
from fit import train
from engine import *
rows=cohort('train')
net=quant()
X,meta=[],[]
for r,s in source([v for v in rows if v['site'] in SITES and (v['visit_murmur']=='Absent' or
                    (v['visit_murmur']=='Present' and v['grade']!='nan' and v['site_listed']=='1'))]):
    # Identical condition and preprocessing for the four sites of each training visit.
    k=pcg.key_seed('augment/'+r['visit'])
    kind=CONDITIONS[1+k%6]
    x=mix(s,r['record'],kind,'fit')
    q=decompose(x,net)
    for tag,y in [('ref',s),('noisy',x),('processed',render(q,[0,.1,.2,.3][(k//6)%4]))]:
        X.append(acoustic(y))
        meta.append({**r,'tag':tag,'noise':kind if tag!='ref' else 'none'})
    if len(meta)%1200==0:
        print(len(meta),flush=True)
X=np.stack(X)
y=np.array([int(r['site_listed']) for r in meta])
people=np.array([r['subject'] for r in meta])
folds=np.array([pcg.key_seed('fold/'+p)%5 for p in people])
preds=np.zeros(len(y))
for i in range(5):
    use=folds!=i
    a=train(X[use],y[use],people[use])
    preds[~use]=expit((((X[~use]-a['mu'])/a['sd'])*a['beta'][:-1]).sum(1)+a['beta'][-1])
negative=defaultdict(list)
for r,p in zip(meta,preds):
    if r['use'] and r['group']=='absent':
        negative[r['visit'],r['tag']].append(p)
assert len(negative)==325*3 and all(len(x)==4 for x in negative.values())
threshold=float(np.quantile([max(v) for v in negative.values()],.85,method='higher'))
np.savez(OUT/'probe.npz',**train(X,y,people),threshold=threshold)
save('fit.csv',[dict(record=r['record'],subject=r['subject'],visit=r['visit'],label=t,fold=f,
                oof=p,tag=r['tag'],noise=r['noise']) for r,t,f,p in zip(meta,y,folds,preds)])
print(len(y),len(set(people)),y.sum(),threshold)
