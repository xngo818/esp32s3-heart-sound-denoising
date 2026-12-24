"""Linear readout fitted only to uncorrupted train data."""
from common import *
from scipy.optimize import minimize
import json

inv=inventory('train')
write('train_inventory.csv',list(inv.values()))
rows=[]
X=[]
for row,s,ann in pcg.data('train'):
    r=inv[row['record']]
    if r['eligible']:
        rows.append(r)
        X.append(acoustic(s,phases(ann,len(s))))
X=np.asarray(X)
assert np.isfinite(X).all()
y=np.array([r['target'] for r in rows])
ids=[(r['subject'],r['target']) for r in rows]
sizes=Counter(ids)
counts=Counter(c for person,c in sizes)
w=np.array([.5/counts[c]/sizes[person,c] for person,c in ids])
mu=(w[:,None]*X).sum(axis=0)
std=np.sqrt((w[:,None]*(X-mu)**2).sum(axis=0)).clip(min=1e-6)
x=np.c_[(X-mu)/std,np.ones(len(X))]
def objective(beta):
    z=(x*beta).sum(axis=1)
    penalty=.03*np.r_[beta[:-1],0.]
    loss=(w*(np.logaddexp(0,z)-y*z)).sum()+.5*(beta*penalty).sum()
    grad=(x*(w*(expit(z)-y))[:,None]).sum(axis=0)+penalty
    assert np.isfinite(loss) and np.isfinite(grad).all()
    return loss,grad
fit=minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',
             options=dict(maxiter=500,gtol=1e-9,ftol=1e-12))
assert fit.success and abs(w.sum()-1)<1e-10
assert np.isfinite(fit.x).all() and max(abs(fit.jac))<1e-5
np.savez(DEST/'probe.npz',mu=mu,std=std,beta=fit.x)
spec=dict(threshold=.5,features=len(mu),l2=.03,train_records=len(rows),
          positive_people=counts[1],negative_people=counts[0],positives=int(y.sum()),
          sha256=sha((DEST/'probe.npz').read_bytes()),split_lock=LOCK_DIGEST)
(DEST/'probe.json').write_text(json.dumps(spec,indent=2))
print(spec)
