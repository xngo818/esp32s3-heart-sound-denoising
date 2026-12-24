"""Run E08.2 with the ESP-IDF Python environment. One client only."""
import argparse
import datetime
import struct
import zlib
from pathlib import Path
import serial

parser=argparse.ArgumentParser()
parser.add_argument('inputs',type=Path)
parser.add_argument('output',type=Path)
parser.add_argument('kind',choices=('batch','paced'))
parser.add_argument('--port',required=True)
args=parser.parse_args()
dest=args.output
dest.mkdir(exist_ok=False,parents=True)
def need(ok,detail):
    if not ok:
        raise ValueError(detail)
def receive(tag):
    raw=port.readline()
    need(raw.startswith(tag.encode()),(tag,raw))
    return raw.decode().strip()
def get(n):
    data=port.read(n)
    need(len(data)==n,len(data))
    return data
def upload(data):
    port.write(b'u')
    receive('READY bytes=8004')
    need(len(data)==8000,len(data))
    packet=data+struct.pack('<I',zlib.crc32(data))
    need(port.write(packet)==len(packet),'short write')
    receive('LOADED')
def run(name,cmd,crc):
    start=datetime.datetime.now().astimezone().isoformat()
    port.write(cmd.encode())
    lines=[receive(tag) for tag in (['BATCH '] if cmd=='a' else ['STREAM ','TIME ','SCORE '])]
    fields=dict(p.split('=') for line in lines for p in line.split()[1:])
    need(fields['input_crc']==crc and fields['samples']=='4000' and fields['frames']=='33',lines)
    need(fields['alert'] in ('0','1') and 0<=float(fields['score'])<=1,lines)
    if cmd!='a':
        need(fields['dropped']==fields['overflow']=='0',lines)
    port.write(b'y')
    receive('PCM5')
    buf=get(16000)
    receive('END5')
    need(f'{zlib.crc32(buf):08x}'==fields['pcm_crc'],name)
    (dest/(name+'.bin')).write_bytes(buf)
    (dest/(name+'.log')).write_text('\n'.join([start+' '+cmd,*lines])+'\n')
with serial.Serial(args.port,115200,timeout=5,write_timeout=5,exclusive=True) as port:
    port.reset_input_buffer()
    port.write(b'Mig')
    pre=[receive(tag) for tag in ('E08.2 ','PCG_E03 status=OK','RAM ','OUT type=g')]
    need('different=0 max_abs=0' in pre[3] and 'model_crc=75df124e' in pre[1],pre)
    (dest/'start.txt').write_text('\n'.join(pre)+'\n')
    names=sorted(p.stem for p in args.inputs.glob('*.pcm')) if args.kind=='batch' else (args.inputs/'panel.txt').read_text().splitlines()
    need(len(names)==(316 if args.kind=='batch' else 16),len(names))
    for j,k in enumerate(names):
        data=(args.inputs/(k+'.pcm')).read_bytes()
        crc=f'{zlib.crc32(data):08x}'
        upload(data)
        if args.kind=='batch':
            run(k,'a',crc)
        else:
            for phase in range(3):
                for block in ([1,2] if (j+phase)%2==0 else [2,1]):
                    run(f'{k}_{block}_{phase}',f'm3{block}{phase}',crc)
        if j%20==0 or args.kind=='paced' or j==len(names)-1:
            print(datetime.datetime.now().isoformat(),j+1,len(names),k,flush=True)
    port.write(b'io')
    post=[receive(tag) for tag in ('PCG_E03 status=OK','RAM ','RGB pin=48 requested=0,0,0')]
    (dest/'end.txt').write_text('\n'.join(post)+'\n')
