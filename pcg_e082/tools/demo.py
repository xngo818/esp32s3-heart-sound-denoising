"""Small serial client for the E08.2 classifier. No classification on the Mac."""
import argparse
from pathlib import Path
import struct
import subprocess
import zlib
import serial
import serial.tools.list_ports

ROOT=Path(__file__).resolve().parents[1]
def expect(port,prefix):
    line=port.readline().decode().strip()
    if not line.startswith(prefix):
        raise RuntimeError(f'期待 {prefix}，收到 {line!r}')
    return {k:v for k,v in (item.split('=',1) for item in line.split()[1:] if '=' in item)}

def example(name):
    # Decode a checked public recording in the project audio environment.
    script="""
import sys
sys.path.insert(0,'../pcg_d05')
import core
key=sys.argv[1]
r, = [r for r in core.cohort('test') if r['use'] and r['record']==key]
(_,x), = core.source([r])
sys.stdout.buffer.write((x*32768).astype('<i2').tobytes())
"""
    data=subprocess.check_output([ROOT.parent/'pcg_pilot/.venv/bin/python','-c',script,name],cwd=ROOT)
    if len(data)!=8000:
        raise ValueError('PCM 长度不正确')
    return data

def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('--port')
    parser.add_argument('--record',help='CirCor recording code, for example 45843_MV')
    parser.add_argument('--block',choices=('250','800','both'),default='both')
    args=parser.parse_args()
    ports=[p.device for p in serial.tools.list_ports.comports() if (p.vid,p.pid)==(0x303a,0x1001)]
    name=args.port or (ports[0] if len(ports)==1 else None)
    if name not in ports:
        raise RuntimeError('请检查 ESP32-S3 原生 USB 连接，并关闭其他串口程序。')
    items=[args.record] if args.record else ['45843_MV','49659_AV']
    print('E08.2  |  单部位心音演示  |  固定阈值 0.6284054554  |  仅限课程实验')
    print('首样本至出分包含降噪与分类，音频预载和串口传输不计入。')
    with serial.Serial(name,115200,timeout=6,write_timeout=5,exclusive=True) as port:
        port.reset_input_buffer()
        port.write(b'Mo')
        expect(port,'E08.2 ')
        expect(port,'RGB pin=48 requested=0,0,0')
        for item in items:
            data=example(item)
            crc=zlib.crc32(data)
            port.write(b'u')
            expect(port,'READY bytes=8004')
            port.write(data+struct.pack('<I',crc))
            expect(port,'LOADED')
            previous=None
            for block in ('250','800') if args.block=='both' else [args.block]:
                port.write(b'm310' if block=='250' else b'm320')
                a=expect(port,'STREAM ')
                b=expect(port,'TIME ')
                c=expect(port,'SCORE ')
                if (a['input_crc']!=f'{crc:08x}' or a['samples']!='4000' or a['dropped']!='0'
                    or a['overflow']!='0' or int(a['block'])!=2*int(block) or b['outside']!='0'):
                    raise RuntimeError('输入或时序校验未通过')
                result=a['pcm_crc'],c['score'],c['alert']
                if previous and previous!=result:
                    raise RuntimeError('两种交付方式的输出不一致')
                previous=result
                ms=int(c['decision_us'])/1000
                decision='触发' if c['alert']=='1' else '未触发'
                timing='按时' if ms<=2500 else '超过 2.5 s'
                print(f"{item:14} {block} ms 分块   分数 {float(c['score']):.6f}   {decision}   "
                      f"分类 {int(c['classifier_us'])/1000:.2f} ms   总计 {ms:.2f} ms   {timing}",flush=True)
    if not args.record:
        print('默认演示选用一段触发和一段未触发的录音。完整独立集结果见实验记录。')

if __name__=='__main__':
    run()
