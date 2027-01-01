"""Public aggregate checks. The optional argument is a fresh host output directory."""
import sys, csv, math
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parents[0]
data=Path(sys.argv[1]) if len(sys.argv)>1 else here/'expected'
def check(ok,message):
    if not ok:raise ValueError(message)
def read(file):
    with (data/file).open() as f:return list(csv.DictReader(f))
def equal(x,y,tol=1e-6):
    check(math.isclose(float(x),float(y),abs_tol=tol,rel_tol=0),f'{x} != {y}')
check((here/'accepted_readings.csv').read_bytes()==(root/'results/readings.csv').read_bytes(),'reading archive differs')
q=read('calibration.csv')
check(len(q)==5,'variants')
c=read('by_condition.csv')
for r,(m,flips,ba,snr) in zip(q,[('fp32',0,46.48,8.841),('ptq768',6,44.63,8.827),('ptq10000',9,46.93,8.825),('ptq50000',10,46.48,8.820),('qat768',14,45.08,8.771)],strict=True):
    check(r['method']==m,m)
    equal(r['visit_flips'],flips);equal(r['n'],553)
    equal(r['BA_pct'],ba,.005);equal(r['snr_gain_dB'],snr,.0005)
    z=[a for a in c if a['method']==m and a['noise']!='none']
    check(len(z)==6,m)
    equal(sum(50*(int(x['tp'])/9+1-int(x['fp'])/70) for x in z)/6,r['BA_pct'])
    equal(sum(float(x['gain_db']) for x in z)/6,r['snr_gain_dB'])
    equal(float(r['BA_pct'])-float(q[0]['BA_pct']),r['delta_pp'])
    equal(float(r['snr_gain_dB'])-float(q[0]['snr_gain_dB']),r['delta_dB'])
layers=read('layers.csv');bins=read('bin_errors.csv')
check(len(layers)==12 and len(bins)==516,'layer counts')
for l in layers:
    if l['layer']=='gains':
        errors=[float(row['mae']) for row in bins if row['method']==l['method']]
        check(len(errors)==129,'bins')
        equal(l['mae'],sum(errors)/129)
        equal(l['n'],72996*129)
p=read('projection.csv');check(len(p)==16,'probes')
for row in p:
    equal(row['n'],67)
    if row['injection_Hz']=='100-400':
        equal(row['mean_pct'],92.7 if row['noise']=='hum' else 16.4,.05)
equal(read('band_ratio.csv')[0]['median'],1.39,.005)
with (here/'accepted_readings.csv').open() as f:raw=list(csv.DictReader(f))
check(len(raw)==15754,'readings')
power=read('power_spread.csv');check(len(power)==7,'power windows')
for i,r in enumerate(power,1):
    points=[(float(x['elapsed_s']),float(x['power_W'])*1000) for x in raw if int(x['window'])==i]
    equal(len(points),r['n'])
    def avg(k):
        return sum((b-a)*(u**k+v**k)/2 for (a,u),(b,v) in zip(points,points[1:]))/(points[-1][0]-points[0][0])
    equal(avg(1),r['mean_mW']);equal(math.sqrt(avg(2)-avg(1)**2),r['within_sd_mW'])
print('PASS: five variants, matched noise means, layer and bin errors, probes and seven power windows.')
