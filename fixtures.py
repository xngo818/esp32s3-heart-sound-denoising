"""Rebuild the audio headers locally from the public recording. No serial I/O."""
import subprocess, sys, shutil, hashlib, csv
from pathlib import Path
root=Path(__file__).resolve().parent
if not __debug__: raise RuntimeError('Run Python without -O for data and model checks')
clip=root/'public_data/training-a__a0007.wav'
with (root/'pcg_pilot/results/manifest.csv').open() as f:
    entry,=[r for r in csv.DictReader(f) if r['filename']==clip.name]
assert hashlib.sha256(clip.read_bytes()).hexdigest()==entry['sha256']
def run(name,*args):
    subprocess.run([sys.executable,name,*args],check=True,cwd=root)
run('heart_sound_replay/tools/prepare_clip.py',clip)
run('pcg_filters/tools/vectors.py')
for dest in ('pcg_e07','pcg_e082'):
    shutil.copyfile(root/'pcg_filters/main/noisy.h',root/dest/'main/noisy.h')
print('Audio fixtures prepared locally. Do not commit the generated headers.')
