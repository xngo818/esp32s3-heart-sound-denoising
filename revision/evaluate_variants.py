import os,sys,csv,json
from pathlib import Path
sys.path.insert(0,str(Path(os.environ.get('X',str(Path(__file__).resolve().parents[1])))/'pcg_d05'))
from engine import *
folder=Path('data')
def write(name,rows):
    with (folder/name).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
check_lock()
ids=[{r['subject'] for r in csv.DictReader((LOCK/(s+'.csv')).open())} for s in ('train','validation','test')]
assert [len(s) for s in ids]==[610,131,131] and len(set.union(*ids))==872
rows=[r for r in cohort('test') if r['use']]
assert len(rows)==316
probe=get_probe()
models={'fp32':FloatModel(),'ptq768':quant(),**{m:Lite(folder/(m+'.tflite')) for m in ('ptq10000','ptq50000','qat768')}}
frozen={(r['record'],r['noise'],r['method']):r for r in read('formal_test_0.csv') if r['method'] in ['fp32','int8']}
errors=defaultdict(list);collected=[];mx=0
def layers(m):
    mapping={r['index']:r for r in m.net.get_tensor_details()}
    return [mapping[k['outputs'][0]] for k in m.net._get_ops_details() if k['op_name']=='FULLY_CONNECTED']
# Materialise the non-delegated kernels only for the two internal ReLU diagnostics.
inspectors={}
for name,m in models.items():
    path=(pcg.OUT/'mask_fp32.tflite') if name=='fp32' else (pcg.OUT/'mask_int8.tflite') if name=='ptq768' else folder/(name+'.tflite')
    net=tf.lite.Interpreter(model_path=str(path),num_threads=1,experimental_preserve_all_tensors=True,experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    net.allocate_tensors()
    body=[op['outputs'][0] for op in net._get_ops_details() if op['op_name']=='FULLY_CONNECTED'][:2]
    info={r['index']:r for r in net.get_tensor_details()}
    inspectors[name]=(net,net.get_input_details()[0]['index'],[(j,*info[j]['quantization']) for j in body])
def hidden(name,m,f):
    net,i,body=inspectors[name]
    x=f if name=='fp32' else np.clip(np.rint(f/m.s)+m.b,-128,127).astype(np.int8)
    a=np.empty((2,len(x),96),dtype=np.float32)
    for j,row in enumerate(x):
        net.set_tensor(i,row[None]);net.invoke()
        for l,(k,s,z) in enumerate(body):a[l,j]=net.get_tensor(k)[0]
    if name!='fp32':
        for l,(k,s,z) in enumerate(body):a[l]=(a[l]-z)*s
    return a
for count,(r,s) in enumerate(source(rows)):
    for noise in CONDITIONS:
        x=mix(s,r['record'],noise,'test')
        z=pcg.old.stft(pcg.reject_line(x))
        f=pcg.features(z)
        waves={}
        for name,m in models.items():
            gains=m(f)[:,:129]
            waves[name]=render((z,gains),0.)
            h=hidden(name,m,f)
            if name=='fp32':fref=gains;href=h
            else:
                for j in range(2):errors[name,'relu'+str(j+1)].append(h[j]-href[j])
                errors[name,'gains'].append(gains-fref)
        new=score_rows(waves,x,s,r,probe,noise,sha(x.tobytes()))
        for t,prev in zip(new[:2],['fp32','int8']):
            p=frozen[t['record'],noise,prev]
            assert p['input_hash']==t['input_hash'] and int(p['alert'])==t['alert']
            mx=max(mx,abs(t['score']-float(p['score'])))
        collected+=new
    if not count%50: print('sites',count,mx,flush=True)
assert mx<1e-6
a=visits(collected)
summary=summarize(a)
write('by_condition.csv',summary)
compare=[]
for name in models:
    k=[r for r in summary if r['method']==name and r['noise']!='none']
    va={(v['visit'],v['noise']):v['hit'] for v in a if v['method']==name}
    if name=='fp32':base=va
    assert len(va)==553 and len(k)==6
    score=float(np.mean([r['balanced'] for r in k])); db=float(np.mean([r['gain_db'] for r in k]))
    if name=='fp32':ba0=score;db0=db
    compare.append(dict(method=name,snr_gain_dB=db,delta_dB=db-db0,BA_pct=score,delta_pp=score-ba0,visit_flips=sum(h!=base[i] for i,h in va.items()),n=553))
    print(compare[-1])
assert compare[1]['visit_flips']==6
write('calibration.csv',compare)
metrics=[];perbin=[]
def stats(x):return dict(n=x.size,bias=x.mean(),mae=np.abs(x).mean(),sd_delta=x.std(),sd_abs=np.abs(x).std(),max_abs=np.max(np.abs(x)),p95_abs=np.percentile(np.abs(x),95))
for (m,l),data in errors.items():
    x=np.vstack(data).astype(float)
    metrics.append(dict(method=m,layer=l,**stats(x)))
    if l=='gains':
        for j in range(129):perbin.append(dict(method=m,bin=j,Hz=j*2000/256,**stats(x[:,j])))
write('layers.csv',metrics);write('bin_errors.csv',perbin)
print('max delta archived',mx,'frames',x.shape)
