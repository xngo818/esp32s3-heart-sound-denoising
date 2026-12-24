"""E07.1: run timed workloads or check a saved serial log. No meter data invented."""
import argparse, csv, datetime as dt, re, struct, time, zlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
NAMES = ('idle','replay','butter','cheby1','ellip','wiener','int8')
CLIPS = ('raw','hum','mixed')

def need(ok, message):
    if not ok:
        raise ValueError(message)

def crc(b):
    return f'{zlib.crc32(b):08x}'

def references(clip):
    # Offline export from E06.1 first-block board traces. No raw audio bundled.
    import json
    data = json.loads((ROOT/'reference_crc.json').read_text())
    return tuple(data[clip])

def fields(line):
    return dict(v.split('=',1) for v in line.split()[1:])

def check(arm, end):
    a,b = fields(arm),fields(end)
    m,c,n = (int(a[k]) for k in ('state','clip','slots'))
    need(0<=m<7 and 0<=c<3 and n in (2,58) and a['cpu_mhz']=='240' and a['warmup']=='1','configuration')
    need(b['status']=='ok' and all(a[k]==b[k] for k in ('state','clip','slots')),end)
    length = 120000000*n//58
    elapsed = int(b['elapsed_us'])
    need(length==int(a['window_us']) and 0<=elapsed-length<=2500,'window duration')
    need(a['lead_ms']=='1000' and 0<=int(b['start_us'])-int(a['target_us'])<=2500,'start time')
    need(0<=int(b['max_late_us'])<=2500 and int(b['stack_left'])>0,'scheduling')
    count = n if m else 0
    need([int(b[k]) for k in ('cycles','samples','invokes')]==[count,4000*count,33*n if m==6 else 0],'work counts')
    source,output = references(c)
    need(b['input_crc']==(source if m else '00000000') and b['pcm_crc']==output[m],'waveform mismatch')
    for k in ('max_frame_us','max_tail_us'):
        need((0<int(b[k])<64000) if m else int(b[k])==0,k)
    return dict(mode=NAMES[m],source=CLIPS[c],kind='120s' if n==58 else 'short',
                seconds=f'{elapsed/1e6:.6f}',**b)

def audit(path):
    lines=path.read_text().splitlines()
    need(lines and ' E07.1 ' in lines[0], 'not an E07.1 log')
    rows=[]
    pending=None
    for line in lines:
        stamp,msg=line.split(' ',1)
        dt.datetime.fromisoformat(stamp)
        if pending:
            need(msg.startswith('END '),'missing END or unexpected output')
            row=check(pending[1],msg)
            estimate=dt.datetime.fromisoformat(pending[0])+dt.timedelta(seconds=1)
            rows.append(dict(arm_time=pending[0],approx_start=estimate.isoformat(timespec='milliseconds'),
                             end_time=stamp,**row))
            pending=None
        elif msg.startswith('ARM '):
            pending=(stamp,msg)
        elif msg.startswith(('END ','ERROR ')):
            raise ValueError(msg)
    need(pending is None and rows,'incomplete data')
    return rows

def save_rows(path,rows):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])+['meter_mean_mW','meter_source'])
        w.writeheader()
        w.writerows(rows)

def schedule(modes,rounds):
    for r in range(rounds):
        order=list(modes)
        shift=(r//2)%len(order)
        order=order[shift:]+order[:shift]
        if r%2: order.reverse()
        yield from order

def run(args):
    import serial
    from serial.tools.list_ports import comports
    ports=[p.device for p in comports() if (p.vid,p.pid)==(0x303a,0x1001)]
    port=args.port or (ports[0] if len(ports)==1 else None)
    need(port in ports, f'Choose one ESP USB port with --port. Found {ports}')
    clip=CLIPS.index(args.clip)
    references(clip)
    modes=list(range(7)) if args.mode=='all' else [NAMES.index(args.mode)]
    need(args.rounds>0 and args.gap>=0,'invalid rounds or gap')
    args.out.mkdir(parents=True,exist_ok=False)
    log=args.out/'serial.log'
    with serial.Serial(port,115200,timeout=6,write_timeout=2) as p, log.open('x') as f:
        def read(prefix):
            msg=p.readline().decode('ascii').strip()
            stamp=dt.datetime.now().astimezone().isoformat(timespec='milliseconds')
            print(stamp,msg,file=f,flush=True)
            need(msg.startswith(prefix),f'expected {prefix}: {msg!r}')
            return msg
        time.sleep(.2)
        p.reset_input_buffer()
        p.write(b'Piog')
        read('E07.1 ')
        need('model_crc=75df124e' in read('PCG_E03 status=OK'),'model CRC')
        read('RAM ')
        read('RGB pin=48 requested=0,0,0')
        need('different=0 max_abs=0' in read('OUT type=g '),'golden')
        for i,m in enumerate(schedule(modes,args.rounds),1):
            if i>1: time.sleep(args.gap)
            cmd=('q' if args.quick else 'p')+str(m)+str(clip)
            print(f'[{i}/{len(modes)*args.rounds}] {NAMES[m]}  {cmd}  预热中',flush=True)
            try:
                p.timeout=6
                p.write(cmd.encode())
                a=read('ARM ')
                arm_clock=time.monotonic()
                spec=fields(a)
                need((spec['state'],spec['clip'],spec['slots'])==(str(m),str(clip),'2' if args.quick else '58'),'unexpected ARM')
                release=getattr(args,'release_port',False)
                if release:
                    p.close()
                    print('关闭串口',dt.datetime.now().astimezone().isoformat(timespec='milliseconds'),flush=True)
                print('1 秒后开始，保持 USB 连接。Ctrl+C 可停止。',flush=True)
                time.sleep(max(0,arm_clock+1-time.monotonic()))
                print('开始',dt.datetime.now().isoformat(timespec='milliseconds'),
                      '短测' if args.quick else '120 秒',flush=True)
                if release:
                    # The ESP32 schedules autonomously. Reopen before END is sent.
                    end_at=arm_clock+float(spec['lead_ms'])/1000+float(spec['window_us'])/1e6
                    time.sleep(max(0,end_at-time.monotonic()-.40))
                    p.open()
                    print('重开串口',dt.datetime.now().astimezone().isoformat(timespec='milliseconds'),flush=True)
                    need(time.monotonic()<end_at,'late serial reopen')
                p.timeout=6 if release else (11 if args.quick else 127)
                b=read('END ')
                row=check(a,b)
            except (KeyboardInterrupt,Exception):
                if not p.is_open: p.open()
                p.write(b'!')
                raise
            print('结束',dt.datetime.now().isoformat(timespec='milliseconds'),row['seconds'],
                  's',row['cycles'],'段，采样间隔异常',row['gap_outliers'],flush=True)
        p.timeout=5
        p.write(b'i')
        read('PCG_E03 status=OK')
        read('RAM ')
    rows=audit(log)
    need(len(rows)==len(modes)*args.rounds,'incomplete schedule')
    save_rows(args.out/'summary.csv',rows)
    print(args.out/'summary.csv')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port')
    parser.add_argument('--mode',choices=(*NAMES,'all'),default='all')
    parser.add_argument('--clip',choices=CLIPS,default='mixed')
    parser.add_argument('--quick',action='store_true')
    parser.add_argument('--release-port',action='store_true',
                        help='Close port after ARM, reopen 400 ms before expected END for C0 video')
    parser.add_argument('--rounds',type=int,default=1)
    parser.add_argument('--gap',type=int,default=5)
    parser.add_argument('--out',type=Path,default=ROOT/'runs'/dt.datetime.now().strftime('%Y%m%d-%H%M%S'))
    parser.add_argument('--audit',type=Path)
    args=parser.parse_args()
    if args.audit:
        for row in audit(args.audit):
            print(row['kind'],row['mode'],row['source'],row['seconds'],row['cycles'],row['gap_outliers'])
    else:
        run(args)
