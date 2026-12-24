"""Collect E06.1 serial traces. The output folder must be new."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import argparse, time, zlib

ROOT=Path(__file__).resolve().parents[1]
METHODS=('butter','cheby1','ellip','wiener','int8')
INPUTS=('raw','hum','mixed')
BLOCKS=(0,250,800)

def plan():
    for block,ms in enumerate(BLOCKS):
        for clip,label in enumerate(INPUTS):
            for method,name in enumerate(METHODS):
                cmd=('z' if method==4 else f'f{method}')+f'{clip}{block}0'
                yield f'{name}_{label}_{ms}',cmd,method,clip,ms

def need(ok,msg):
    if not ok: raise ValueError(msg)

def line(p,tag):
    s=p.readline().decode('ascii').strip()
    need(s.startswith(tag),f'expected {tag}, received {s!r}')
    return s

def crc(data):
    return '%08x'%zlib.crc32(data)

def main():
    import serial
    from serial.tools.list_ports import comports
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',required=True)
    parser.add_argument('--out',type=Path,default=ROOT/'evidence/trials')
    args=parser.parse_args()
    need(any(z.device==args.port and (z.vid,z.pid)==(0x303a,0x1001) for z in comports()),'port')
    d=args.out
    with serial.Serial(args.port,115200,timeout=6,write_timeout=2) as p:
        time.sleep(.2)
        p.reset_input_buffer()
        p.write(b'?iog')
        pre=[line(p,t) for t in ('E06.1 ','PCG_E03 status=OK','RAM ','RGB pin=48 requested=0,0,0','OUT type=g ')]
        need('different=0 max_abs=0' in pre[-1],'self-test failed')
        d.mkdir(parents=True,exist_ok=False)
        (d/'boot.log').write_text('\n'.join(pre)+'\n')
        for tag,cmd,method,clip,ms in plan():
            stamp=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='milliseconds')
            p.write(cmd.encode())
            a,b=line(p,'STREAM '),line(p,'TIME ')
            p.write(b'x')
            line(p,'TRACE5')
            data=p.read(30487)
            need(len(data)==30487 and line(p,'END5')=='END5','incomplete trace')
            (d/(tag+'.log')).write_text(f'{stamp} {cmd}\n{a}\n{b}\n')
            (d/(tag+'.bin')).write_bytes(data)
            need('pcm_crc='+crc(data[:16000]) in a and f'method={method}' in a, tag)
            print(tag,cmd,crc(data[:16000]),flush=True)
        p.write(b'i')
        (d/'end.log').write_text(line(p,'PCG_E03 status=OK')+'\n'+line(p,'RAM ')+'\n')

if __name__=='__main__': main()
