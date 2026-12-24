"""Integrate time-stamped, instantaneous USB power readings from one E07 session.

Run python3 analyze_power.py SESSION [--input-type manual|video|logger].
SESSION contains serial.log and readings.csv (window,elapsed_s,power_W,source).
Window numbering starts at 1. Times are seconds from that window's start, not
wall times. Supply W, not mW, Wh, a display maximum or a moving average.
The source should identify the original video, meter log or written record.

power_summary.csv is a derived table. No extrapolation is used in the observed
integral. Per-clip estimates assume the observed mean represents the entire
board-timed window, including inter-clip waits. The coverage checks below are
sampling quality screens, not accuracy guarantees or instrument specifications.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'pcg_e07/tools'))
from run import NAMES, audit

MIN_POINTS = 6
MIN_SPAN_S = 108.0
MAX_GAP_S = 25.0
FIELDS = ('window', 'elapsed_s', 'power_W', 'source')
OUTPUT = ('window', 'mode', 'clip', 'board_s', 'cycles', 'input_type', 'status',
          'points', 'first_s', 'last_s', 'span_s', 'coverage_pct', 'max_gap_s',
          'observed_mJ', 'estimated_mean_mW', 'estimated_mJ_per_clip',
          'paired_round', 'delta_idle_mW', 'delta_idle_mJ_per_clip',
          'delta_replay_mW', 'delta_replay_mJ_per_clip', 'sources',
          'serial_sha256', 'readings_sha256')


def load_points(path, runs):
    points = [[] for _ in runs]
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = csv.DictReader(f, strict=True)
        if not rows.fieldnames or sorted(rows.fieldnames) != sorted(FIELDS):
            raise ValueError('readings.csv columns must be ' + ','.join(FIELDS))
        for row in rows:
            where = f'readings.csv line {rows.line_num}'
            if None in row or None in row.values():
                raise ValueError(f'{where}: wrong number of fields')
            index, elapsed, power, source = (row[k].strip() for k in FIELDS)
            if not power and not source:
                continue  # unfilled template row
            if not source:
                raise ValueError(f'{where}: missing source')
            try:
                i, t, w = int(index) - 1, float(elapsed), float(power)
            except ValueError as exc:
                raise ValueError(f'{where}: invalid window, elapsed_s or power_W') from exc
            if not 0 <= i < len(runs) or not 0 <= t <= float(runs[i]['seconds']):
                raise ValueError(f'{where}: window or elapsed_s outside timed run')
            if not math.isfinite(w) or w <= 0:
                raise ValueError(f'{where}: power_W must be finite and positive')
            if points[i] and t <= points[i][-1][0]:
                raise ValueError(f'{where}: repeated or out-of-order timestamp')
            points[i].append((t, w, source))
    if not any(points):
        raise ValueError('No meter readings. No power estimates produced.')
    return points


def integrate(index, run, samples, kind):
    seconds, n = float(run['seconds']), int(run['cycles'])
    result = dict(window=index, mode=run['mode'], clip=run['source'],
                  board_s=seconds, cycles=n, input_type=kind,
                  status='no_readings', points=len(samples))
    if not samples:
        return result
    start, end = samples[0][0], samples[-1][0]
    span = end - start
    if len(samples) < MIN_POINTS or span < MIN_SPAN_S:
        raise ValueError(f'Window {index}: need >= {MIN_POINTS} readings spanning >= {MIN_SPAN_S} s')
    gaps = [b[0] - a[0] for a, b in zip(samples, samples[1:])]
    if max(gaps) > MAX_GAP_S:
        raise ValueError(f'Window {index}: maximum gap exceeds {MAX_GAP_S} s')
    energy = math.fsum(500 * (a[1] + b[1]) * gap
                       for a, b, gap in zip(samples, samples[1:], gaps))
    if not math.isfinite(energy):
        raise ValueError(f'Window {index}: non-finite energy')
    mean = energy / span
    result.update(status='sampled_estimate', first_s=start, last_s=end,
                  span_s=span, coverage_pct=100 * span / seconds, max_gap_s=max(gaps),
                  observed_mJ=energy, estimated_mean_mW=mean,
                  sources=json.dumps(list(dict.fromkeys(x[2] for x in samples)), ensure_ascii=False))
    if n:
        result['estimated_mJ_per_clip'] = mean * seconds / n
    return result


def pair_rounds(rows):
    """Pair only complete, consecutively logged sets of seven distinct modes."""
    for start in range(0, len(rows), len(NAMES)):
        group = rows[start:start+len(NAMES)]
        by_mode = {r['mode']: r for r in group}
        if (set(by_mode) != set(NAMES) or len({r['clip'] for r in group if r['cycles']}) != 1
                or any(not r['points'] for r in group)):
            continue
        for row in group:
            row['paired_round'] = start // len(NAMES) + 1
            if not row['cycles']:
                continue
            for ref in ('idle', 'replay'):
                if row['mode'] == ref:
                    continue
                delta = row['estimated_mean_mW'] - by_mode[ref]['estimated_mean_mW']
                row[f'delta_{ref}_mW'] = delta
                row[f'delta_{ref}_mJ_per_clip'] = delta * row['board_s'] / row['cycles']


def analyze(session, kind='manual'):
    log, data = session / 'serial.log', session / 'readings.csv'
    hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in (log, data)]
    runs = audit(log)
    if any(r['kind'] != '120s' or int(r['gap_outliers']) != 0 for r in runs):
        raise ValueError('Only 120 s windows without timing outliers are eligible')
    samples = load_points(data, runs)
    results = [integrate(i, r, pts, kind)
               for i, (r, pts) in enumerate(zip(runs, samples), 1)]
    pair_rounds(results)
    for row in results:
        row.update(serial_sha256=hashes[0], readings_sha256=hashes[1])
    if hashes != [hashlib.sha256(p.read_bytes()).hexdigest() for p in (log, data)]:
        raise ValueError('Inputs changed during analysis, retry on completed logs')
    output = session / 'power_summary.csv'
    if output.exists():
        with output.open(encoding='utf-8', newline='') as f:
            if next(csv.reader(f), []) != list(OUTPUT):
                raise ValueError('Unrecognized existing power_summary.csv, refusing to replace')
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=session,
                                     newline='', delete=False) as f:
        temp = Path(f.name)
        try:
            writer = csv.DictWriter(f, fieldnames=OUTPUT)
            writer.writeheader()
            for row in results:
                writer.writerow({k: round(v, 8) if isinstance(v, float) else v
                                 for k, v in row.items()})
        except Exception:
            temp.unlink(missing_ok=True)
            raise
    os.replace(temp, output)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('session', type=Path)
    parser.add_argument('--input-type', choices=('manual', 'video', 'logger'), default='manual')
    args = parser.parse_args()
    try:
        table = analyze(args.session, args.input_type)
    except (OSError, ValueError, csv.Error, KeyError, IndexError, ArithmeticError) as error:
        parser.error(str(error))
    print(args.session / 'power_summary.csv')
    print('Time-weighted estimates over the observed span only. Check coverage and meter resolution.')
    for r in table:
        label = f"{r['window']} {r['mode']}"
        if r['points']:
            print(f"{label}: ~{r['estimated_mean_mW']:.2f} mW, {r['points']} points, "
                  f"coverage {r['coverage_pct']:.1f}%, max gap {r['max_gap_s']:.2f} s")
        else:
            print(label, 'no readings')
