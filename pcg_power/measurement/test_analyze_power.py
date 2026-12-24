"""Offline unit and CLI tests. All fake session files stay in temporary storage."""
import csv
import datetime as dt
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import analyze_power as power
from run import references


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.serial = self.root/'serial.log'
        self.readings = self.root/'readings.csv'
        self.output = self.root/'power_summary.csv'

    def session(self, modes=(0, 1, 2, 3, 4, 5, 6)):
        source, outputs = references(2)
        start = dt.datetime(2000, 1, 1)
        lines = [f'{start.isoformat()} E07.1 synthetic tests only']
        for i, m in enumerate(modes):
            target = 130000000*i+1000000
            stamp = start+dt.timedelta(seconds=130*i)
            end = stamp+dt.timedelta(seconds=121)
            count = 58 if m else 0
            lines += [
                f'{stamp.isoformat()} ARM state={m} clip=2 slots=58 window_us=120000000 '
                f'target_us={target} lead_ms=1000 cpu_mhz=240 warmup=1',
                f'{end.isoformat()} END status=ok state={m} clip=2 start_us={target} '
                f'elapsed_us=120001000 slots=58 cycles={count} samples={4000*count} '
                f'invokes={1914 if m==6 else 0} input_crc={source if m else "00000000"} '
                f'pcm_crc={outputs[m]} max_late_us=10 max_frame_us={m} max_tail_us={m} '
                'gap_outliers=0 stack_left=1000']
        self.serial.write_text('\n'.join(lines)+'\n')
        # Synthetic power ramps from 0.100 W + 0.010 per mode at 0.001 W/s.
        with self.readings.open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(power.FIELDS)
            for i, m in enumerate(modes, 1):
                for t in (5, 20, 35, 60, 80, 90, 105, 115):
                    writer.writerow([i, t, (100+10*m+t)/1000, 'synthetic,test'])

    def cli(self):
        return subprocess.run([sys.executable, '-B', power.__file__, str(self.root),
                               '--input-type', 'video'], text=True, capture_output=True)

    def test_integral_pairs_and_cli(self):
        self.session(tuple(range(7))+tuple(reversed(range(7))))
        before = [f.read_bytes() for f in (self.serial, self.readings)]
        result = self.cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(before, [f.read_bytes() for f in (self.serial, self.readings)])
        with self.output.open(newline='') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows),14)
        self.assertEqual(rows[0]['estimated_mJ_per_clip'], '')
        for i in (6, 7):
            row = rows[i]
            self.assertEqual(row['mode'], 'int8')
            self.assertEqual(int(row['paired_round']), 1+i//7)
            self.assertEqual(row['input_type'], 'video')
            self.assertEqual(float(row['estimated_mean_mW']), 220)
            self.assertEqual(float(row['observed_mJ']), 220*110)
            self.assertAlmostEqual(float(row['coverage_pct']), 11000/120.001)
            self.assertEqual(float(row['max_gap_s']), 25)
            self.assertAlmostEqual(float(row['estimated_mJ_per_clip']), 220*120.001/58)
            self.assertEqual(float(row['delta_idle_mW']), 60)
            self.assertAlmostEqual(float(row['delta_replay_mJ_per_clip']), 50*120.001/58)

    def test_single_no_pair_and_blank_template(self):
        self.session((6,))
        rows=power.analyze(self.root)
        self.assertEqual(rows[0]['input_type'], 'manual')
        self.assertNotIn('delta_idle_mW', rows[0])
        self.session()
        self.readings.write_text(''.join(line for line in self.readings.read_text().splitlines(True)
                                         if not line.startswith('7,'))+'7,5,,\n')
        rows=power.analyze(self.root)
        self.assertTrue(all('paired_round' not in r for r in rows))
        self.assertEqual(rows[-1]['status'],'no_readings')
        self.assertNotIn('estimated_mean_mW',rows[-1])

    def test_bad_inputs(self):
        self.session((1,))
        original = self.readings.read_text()
        for bad in ('0,10,0.1,x', '2,10,0.1,x', '1,-1,0.1,x', '1,121,0.1,x',
                    '1,nan,0.1,x', '1,115,0.1,x', '1,117,inf,x', '1,117,0,x',
                    '1,117,-1,x', '1,117,0.1,', '1,117,,x', '1,117,0.1,x,y'):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                self.readings.write_text(original+bad+'\n')
                power.analyze(self.root)
        for times in ([], [10], [1, 30, 110], [15, 30, 45, 60, 75, 90, 105],
                      [0, 15, 30, 45, 95, 110]):
            with self.subTest(times=times),self.assertRaises(ValueError):
                self.readings.write_text(','.join(power.FIELDS)+'\n'+''.join(
                    f'1,{t},0.1,x\n' for t in times))
                power.analyze(self.root)
        self.assertFalse(self.output.exists())

    def test_bad_board_and_protected_output(self):
        for field, bad in [('gap_outliers=0','gap_outliers=1'),('status=ok','status=cancel'),
                           ('samples=232000','samples=7'), ('slots=58','slots=2')]:
            self.session((6,))
            self.serial.write_text(self.serial.read_text().replace(field,bad))
            with self.assertRaises(ValueError):
                power.analyze(self.root)
        self.assertNotEqual(self.cli().returncode, 0)
        self.assertFalse(self.output.exists())
        self.session((6,))
        self.output.write_text('manual notes')
        with self.assertRaises(ValueError):
            power.analyze(self.root)
        self.assertEqual(self.output.read_text(),'manual notes')


if __name__=='__main__':
    unittest.main()
