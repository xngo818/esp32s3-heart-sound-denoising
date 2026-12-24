"""Compare a newly generated held-out table with the reference host experiment."""
import sys, json
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'pcg_d05'))
from engine import check_lock, read, visits, summarize, sha, OUT, np
if not __debug__: raise RuntimeError('Use normal Python, no -O')
check_lock()
ref=json.loads((OUT/'verified.json').read_text())
assert sha((OUT/'freeze.json').read_bytes())==ref['plan_sha256']
for f,digest in ref['files'].items():
    assert sha((OUT/f).read_bytes())==digest, f+' differs from archived host output'
r=read('formal_test_0.csv')
assert len(r)==19908 and len({i['subject'] for i in r})==75
assert len({(i['record'],i['noise'],i['method']) for i in r})==19908
s=summarize(visits(r))
baseline=read('test_summary.csv')
assert len(s)==len(baseline)==63
for a,b in zip(s,baseline):
    assert a['positive']==9 and a['absent']==70
    for k in a:
        if k in ['method','noise'] or a[k]=='':assert a[k]==b[k]
        else:np.testing.assert_allclose(a[k],float(b[k]),rtol=0,atol=1e-9)
print('PASS: 19,908 held-out rows and 63 summary rows match the original host run.')
