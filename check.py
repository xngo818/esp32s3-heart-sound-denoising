"""Offline smoke and regression tests. No device or patient recordings required."""
from pathlib import Path
import csv
import hashlib
import json
import re
import subprocess
import sys
import zlib
import numpy as np
if not __debug__: raise RuntimeError('Checks require Python without -O')
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'pcg_d05'))
import core
from engine import quant
from replay import packets,streaming
core.check_lock()
for p in root.rglob('*.py'):
    if not set(p.parts)&{'.venv','managed_components','build'}:
        compile(p.read_bytes(),str(p),'exec')
d=root/'pcg_d02/results'
blob=(d/'mask_int8.tflite').read_bytes()
def header(path,key):
    text=(d/path).read_text().split(key+'[] = {')[1].split('}')[0]
    return [int(i) for i in re.findall(r'-?\d+',text)]
assert bytes(header('mask_int8.h','kPcgMask'))==blob
assert len(blob)==61232 and zlib.crc32(blob)==0x75df124e
assert hashlib.sha256(blob).hexdigest()==json.loads((d/'model_info.json').read_text())['int8']['sha256']
net=quant()
x=np.asarray(header('golden.h','kInput'),dtype='int8')[None,:]
net.net.set_tensor(net.i,x)
net.net.invoke()
np.testing.assert_array_equal(net.net.get_tensor(net.o)[0],header('golden.h','kExpected'))
t=np.arange(4000)/2000
tone=.1*np.sin(2*np.pi*77*t)+.03*np.sin(2*np.pi*50*t)
for offset in (0,800,4000):
    a,b=[streaming(packets(tone,offset,step),net,0) for step in (500,1600)]
    assert np.isfinite(a).all() and len(a)==4000
    np.testing.assert_array_equal(a,b)
print('PASS: stored model, INT8 test vector and three synthetic packet comparisons',flush=True)
for file in ('pcg_e07/tools/test_checks.py','pcg_e08/full79/test_protocol.py','pcg_power/measurement/test_analyze_power.py'):
    subprocess.run([sys.executable,str(root/file)],cwd=root,check=True)
