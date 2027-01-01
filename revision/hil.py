"""Two-stage board acquisition. Never builds or flashes firmware; defaults to a dry run."""
import argparse, sys,subprocess
from pathlib import Path
from board_audit import inspect
root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser()
p.add_argument('stage',choices=['rq1','rq2','audit'])
p.add_argument('--collect',action='store_true',help='Acquire from the board with the matching firmware already installed')
p.add_argument('--port',default='')
a=p.parse_args()
if a.stage=='audit':
    inspect(root);sys.exit()
if a.collect:
    from serial.tools.list_ports import comports
    ports=[z.device for z in comports() if (z.vid,z.pid)==(0x303a,0x1001)]
    if not a.port or ports!=[a.port]:sys.exit('Connect exactly one ESP32-S3 through native USB and specify its port.')
port=a.port or '<PORT>'
if a.stage=='rq1':
    commands=[['pcg_stream/tools/acquire.py',s,'--port',port] for s in ('e05','e06')]+[['pcg_stream/tools/paired_timing.py']]
    dest=['pcg_stream/evidence/e05','pcg_stream/evidence/e06']
else:
    commands=[['pcg_e082/tools/capture.py','pcg_e08/full79/pcm','pcg_e082/evidence/batch','batch','--port',port],['pcg_e082/tools/verify.py','--batch-only'],['pcg_e08/full79/capture_full.py'],['pcg_e08/full79/audit_full.py']]
    dest=['pcg_e082/evidence/batch','pcg_e08/full79/runs','pcg_e08/full79/results']
if a.collect:
    for cmd in commands:
        if not (root/cmd[0]).is_file():sys.exit('Complete Reproduction_Guide.md preparation first: '+cmd[0])
    for d in dest:
        if (root/d).exists():sys.exit('Preserving existing evidence. Use a fresh acquisition workspace: '+d)
    if a.stage=='rq2' and len(list((root/'pcg_e08/full79/pcm').glob('*.pcm')))!=316:sys.exit('Expected 316 PCM inputs.')
for cmd in commands:
    print('EXECUTE' if a.collect else 'PLAN',*cmd,flush=True)
    if a.collect:subprocess.run([sys.executable,*cmd],cwd=root,check=True)
if a.collect and a.stage=='rq2':inspect(root)
