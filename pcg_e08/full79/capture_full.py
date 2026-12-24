"""Timed on-device runs for all original test visits. Do not expose labels to the MCU."""
import csv
from datetime import datetime
import json
from pathlib import Path
import struct
import time
import zlib
import serial
from serial.tools.list_ports import comports

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parents[1]/'pcg_e082/evidence'
RAW=ROOT/'runs'
def now():
    return datetime.now().astimezone().isoformat(timespec='milliseconds')

def crc(data):
    return f'{zlib.crc32(data):08x}'

def check(test,msg):
    if not test: raise RuntimeError(msg)

def fields(line):
    return dict(p.split('=',1) for p in line.split()[1:])

def read(port,tag):
    line=port.readline().decode('ascii').strip()
    check(line.startswith(tag+' ' ) or line==tag,(tag,line))
    return line

def start(port):
    time.sleep(.25)
    port.reset_input_buffer()
    port.write(b'Miog')
    lines=[read(port,k) for k in ['E08.2','PCG_E03','RAM','RGB','OUT']]
    check('model_crc=75df124e' in lines[1] and 'status=OK' in lines[1] and
          'pin=48 requested=0,0,0' in lines[3] and 'different=0 max_abs=0' in lines[4],lines)
    return lines

def status(port):
    port.write(b'i')
    lines=[read(port,k) for k in ['PCG_E03','RAM']]
    check('model_crc=75df124e' in lines[0] and 'status=OK' in lines[0],lines)
    return lines

def play(port,folder,name,command,source,ref):
    stamp=now()
    port.write(command.encode('ascii'))
    reply=[read(port,t) for t in ['STREAM','TIME','SCORE']]
    port.write(b'y')
    read(port,'PCM5')
    buf=port.read(16000)
    read(port,'END5')
    (folder/(name+'.bin')).write_bytes(buf)
    (folder/(name+'.log')).write_text('\n'.join([stamp+' '+command,*reply])+'\n')
    m={k:v for line in reply for k,v in fields(line).items()}
    check(m['input_crc']==crc(source) and m['pcm_crc']==crc(buf) and len(buf)==16000,reply)
    check(m['samples']==m['input']=='4000' and m['frames']=='33',reply)
    check(m['block']==('500' if command[2]=='1' else '1600') and
          m['offset']==('0','400','2000')[int(command[3])],reply)
    if buf!=ref or m['outside']!='0' or m['dropped']!='0' or m['overflow']!='0':
        print('REVIEW',name,reply,flush=True)

def main():
    ports=[p.device for p in comports() if (p.vid,p.pid)==(0x303a,0x1001)]
    check(len(ports)==1,ports)
    names=sorted(p.stem for p in (ROOT/'pcm').glob('*.pcm'))
    with (BASE/'batch_scores.csv').open() as f:
        old={r['record']:r for r in csv.DictReader(f)}
    check(len(names)==316 and names==sorted(old),'input set')
    for key in names:
        raw=(ROOT/'pcm'/f'{key}.pcm').read_bytes()
        check(len(raw)==8000 and crc(raw)==old[key]['input_crc'],key)
    done=set()
    for marker in RAW.glob('*/*.done'):
        key=marker.stem
        check(key in old and key not in done,key)
        check(len(list(marker.parent.glob(key+'_*.log')))==6 and
              len(list(marker.parent.glob(key+'_*.bin')))==6,key)
        done.add(key)
    if len(done)==len(names):return
    folder=RAW/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    folder.mkdir(parents=True,exist_ok=False)
    print(now(),folder.name,'remaining',len(names)-len(done),flush=True)
    with serial.Serial(ports[0],115200,timeout=7,write_timeout=5,exclusive=True) as port:
        pre=start(port)
        (folder/'start.txt').write_text('\n'.join(pre)+'\n')
        initial=int(fields(pre[2])['invokes'])
        completed=0
        for j,key in enumerate(names):
            if key in done:continue
            raw=(ROOT/'pcm'/f'{key}.pcm').read_bytes()
            ref=(BASE/'batch'/f'{key}.bin').read_bytes()
            port.write(b'u')
            check(read(port,'READY')=='READY bytes=8004','upload')
            packet=raw+struct.pack('<I',zlib.crc32(raw))
            check(port.write(packet)==8004,'write')
            read(port,'LOADED')
            for phase in range(3):
                for block in ([1,2] if (j+phase)%2==0 else [2,1]):
                    play(port,folder,f'{key}_{block}_{phase}',f'm3{block}{phase}',raw,ref)
            post=status(port)
            completed+=1
            check(int(fields(post[1])['invokes'])-initial==1+198*completed,post)
            (folder/(key+'.done')).write_text('\n'.join([now(),*post])+'\n')
            print(now(),completed+len(done),'/',len(names),key,flush=True)
        (folder/'end.txt').write_text('\n'.join(status(port))+'\n')
    print(now(),'FINISHED',flush=True)
if __name__=='__main__': main()
