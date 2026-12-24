"""Create unlabelled 2 kHz PCM16 inputs locally. No site labels are sent to the MCU."""
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'pcg_d05'))
import core
dest=Path(sys.argv[1])
dest.mkdir(parents=True,exist_ok=True)
rows=[r for r in core.cohort('test') if r['use']]
scores={r['record']:r for r in core.read('formal_test_0.csv') if r['noise']=='none' and r['method']=='int8'}
assert len(scores)==len(rows)==316
for r,x in core.source(rows):
    key=r['record']
    assert core.sha(x.tobytes())==scores[key]['input_hash']
    (dest/(key+'.pcm')).write_bytes((x*32768).astype('<i2').tobytes())
visits={group:sorted({r['visit'] for r in rows if r['group']==group})[:2] for group in ('weak','absent')}
subset=sorted(r['record'] for r in rows if r['visit'] in visits['weak']+visits['absent'])
assert len(subset)==16
(dest/'panel.txt').write_text('\n'.join(subset)+'\n')
print('316 recordings, 4000 samples each. Paced subset:',visits)
