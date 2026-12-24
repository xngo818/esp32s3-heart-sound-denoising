from core import *
files=['PROTOCOL.md','engine.py','core.py','fit.py','robust.py','select_guard.py','guard_audit.py',
       'replay.py','fp16.py','results/probe.npz','results/choice.json','results/mask_fp16w.tflite',
       'results/selection.csv','../pcg_d02/pcg.py','../pcg_d02/evaluate.py',
       '../pcg_pilot/signals.py','../pcg_data/freeze.py','../pcg_data/development.py',
       '../pcg_d02/results/mask_fp32.tflite','../pcg_d02/results/mask_int8.tflite',
       '../pcg_d02/results/mask.keras']
choice=json.loads((OUT/'choice.json').read_text())
assert choice['alpha']==0 and choice['threshold']==float(get_probe()['threshold'])
assert len(read('block_equality.csv'))==360
assert len(read('guard_cases.csv'))==960
info={'split':LOCK_DIGEST,'choice':choice,'files':{f:sha((ROOT/f).read_bytes()) for f in files}}
with (OUT/'freeze.json').open('x') as f:
    json.dump(info,f,indent=2)
print('Frozen',sha((OUT/'freeze.json').read_bytes()))
