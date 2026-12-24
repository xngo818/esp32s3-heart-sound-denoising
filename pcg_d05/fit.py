from core import *
from scipy.optimize import minimize

def train(X,y,people):
    labels=list(zip(people,y))
    counts=Counter(labels)
    n=Counter(c for pid,c in counts)
    w=np.array([.5/n[c]/counts[p,c] for p,c in labels])
    mu=(X*w[:,None]).sum(0)
    sd=np.sqrt(((X-mu)**2*w[:,None]).sum(0)).clip(min=1e-6)
    z=np.c_[(X-mu)/sd,np.ones(len(y))]
    def fun(b):
        v=(z*b).sum(1)
        reg=.05*np.r_[b[:-1],0.]
        return ((np.logaddexp(0,v)-y*v)*w).sum()+.5*(b*reg).sum(),(z*(w*(expit(v)-y))[:,None]).sum(0)+reg
    a=minimize(fun,np.zeros(z.shape[1]),method='L-BFGS-B',jac=True,options={'gtol':1e-9,'ftol':1e-12})
    assert a.success and np.isfinite(a.x).all()
    return dict(mu=mu,sd=sd,beta=a.x)

if __name__=='__main__':
    rows=cohort('train')
    fitrows=[r for r in rows if r['site'] in SITES and (r['visit_murmur']=='Absent' or
        (r['visit_murmur']=='Present' and r['grade']!='nan' and r['site_listed']=='1'))]
    X=np.stack([acoustic(x) for _,x in source(fitrows)])
    y=np.array([int(r['site_listed']) for r in fitrows])
    people=np.array([r['subject'] for r in fitrows])
    folds=np.array([pcg.key_seed('fold/'+p)%5 for p in people])
    preds=np.zeros(len(y))
    for i in range(5):
        use=folds!=i
        a=train(X[use],y[use],people[use])
        preds[~use]=expit((((X[~use]-a['mu'])/a['sd'])*a['beta'][:-1]).sum(1)+a['beta'][-1])
    negative=defaultdict(list)
    for r,p in zip(fitrows,preds):
        if r['use'] and r['group']=='absent':
            negative[r['visit']].append(p)
    assert len(negative)==325 and all(len(x)==4 for x in negative.values())
    threshold=float(np.quantile([max(v) for v in negative.values()],.85,method='higher'))
    np.savez(OUT/'probe.npz',**train(X,y,people),threshold=threshold)
    save('fit.csv',[dict(record=r['record'],subject=r['subject'],visit=r['visit'],label=t,fold=f,oof=p)
                    for r,t,f,p in zip(fitrows,y,folds,preds)])
    print(len(y),len(set(people)),y.sum(),threshold)
