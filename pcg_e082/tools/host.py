import ctypes as c
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root.parent/'pcg_d05'))
import core
parameters=core.get_probe()
with tempfile.TemporaryDirectory() as folder:
    target=Path(folder)/'probe.so'
    src=Path(folder)/'wrap.cc'
    src.write_text('#include "probe.h"\nextern "C" double run(const float *p){return probe::score(p);}\n')
    subprocess.run(['c++','-std=c++17','-O2','-shared','-fPIC','-I',str(root/'main'),str(src),str(root/'main/probe.cc'),'-o',str(target)],check=True)
    run=c.CDLL(str(target)).run
    run.restype=c.c_double
    run.argtypes=[np.ctypeslib.ndpointer(dtype=np.float32,shape=(4000,),flags='C_CONTIGUOUS')]
    cases=[np.zeros(4000), np.ones(4000)*.03, np.arange(4000)==2200]
    cases.extend(np.frombuffer(f.read_bytes()[:16000],'<f4') for f in
                 sorted((root.parent/'pcg_filters/evidence/trials').glob('*_0.bin')))
    cases.extend(x for _,x in core.source([r for r in core.cohort('test') if r['use']]))
    errors=[]
    for x in cases:
        y=np.asarray(x,dtype=np.float32)
        a,b=run(y),core.score(y.astype(float),parameters)
        assert (a>=parameters['threshold'])==(b>=parameters['threshold']),(a,b)
        errors.append(abs(a-b))
    print('host cases',len(cases),'max_abs_error',max(errors),'flips 0')
    assert max(errors)<1e-4
