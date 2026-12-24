"""D03. Deterministic subject-level split, with no model inference or scoring."""
import argparse
import csv
import hashlib
import io
import json
import wave
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from itertools import combinations

import numpy as np
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'raw'
LOCK = ROOT / 'v1'
PREFIX = 'the-circor-digiscope-phonocardiogram-dataset-1.0.3/'
SUMS = '9724d3f0fc2fb65edfa29fe22ea7a9f3aceda96d5fd94b649ff8e52b53b2e50c'
SPLITS = ('train', 'validation', 'test')
SEED = '314'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def audio(raw, rate):
    with wave.open(io.BytesIO(raw), 'rb') as h:
        require((h.getnchannels(), h.getframerate(), h.getsampwidth()) == (1, rate, 2), 'PCM format')
        n = h.getnframes()
        pcm = h.readframes(n)
        require(len(pcm) == n*2 and n > 0 and any(pcm), 'empty or truncated WAV')
        return pcm


def to_2k(pcm):
    x = np.frombuffer(pcm, dtype='<i2').astype(np.float64)
    y = resample_poly(x, 1, 2, window=('kaiser', 5.0))
    return np.clip(np.rint(y), -32768, 32767).astype('<i2').tobytes()


def pilot_hashes():
    old = ROOT.parent / 'pcg_pilot/results/manifest.csv'
    src = ROOT.parent / 'public_data'
    seen = set()
    with old.open() as f:
        for r in csv.DictReader(f):
            wav = (src / r['filename']).read_bytes()
            require(sha(wav) == r['sha256'], r['record'])
            seen.add(sha(audio(wav, 2000)))
    require(len(seen) == 62, 'pilot list changed')
    return seen


def group_visits(visits):
    groups = defaultdict(list)
    for v, row in visits.items():
        other = row['Additional ID']
        if other == 'nan':
            group = v
        else:
            require(v != other and visits[other]['Additional ID'] == v, 'non-reciprocal link '+v)
            group = min(v, other, key=int)
        groups[group].append(v)
    require(len(groups) == 872 and len(visits) == 942, 'unexpected person count')
    return groups


def allocate(groups, visits):
    strata = defaultdict(list)
    for group, ids in groups.items():
        labels = {visits[i]['Murmur'] for i in ids}
        require(labels <= {'Present', 'Unknown', 'Absent'}, 'invalid label')
        tag = next(t for t in ('Present', 'Unknown', 'Absent') if t in labels)
        strata[tag].append(group)
    # Each holdout gets 131 independent people. Largest remainders by stratum.
    size = round(len(groups)*0.15)
    counts = {k: len(v)*size//len(groups) for k, v in strata.items()}
    order = sorted(strata, key=lambda k: (-(len(strata[k])*size % len(groups)), k))
    for k in order[:size-sum(counts.values())]:
        counts[k] += 1
    mapping = {}
    for tag, ids in strata.items():
        ids.sort(key=lambda g: sha(f'circor-v1/{SEED}/{tag}/{g}'.encode()))
        n = counts[tag]
        for i, g in enumerate(ids):
            split = 'test' if i < n else 'validation' if i < 2*n else 'train'
            mapping[g] = (split, tag)
    return mapping


def event_check(body, seconds):
    rows = [(float(a), float(b), int(c)) for a, b, c in
            (line.split() for line in body.decode().splitlines() if line.strip())]
    if not rows or any(c not in range(5) for a, b, c in rows):
        return 'invalid_state_or_empty'
    if any(a < 0 or b > seconds+.00025 or b < a or (c and a == b) for a,b,c in rows):
        return 'invalid_time'
    if not {1, 3} <= {c for a,b,c in rows}:
        return 'missing_S1_or_S2'
    if any(x[1] - y[0] > .001000001 for x, y in zip(rows,rows[1:])):
        return 'overlap_gt_1ms'
    return 'ok'


def csv_bytes(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode()


def build(z):
    sums = (RAW/'SHA256SUMS.txt').read_bytes()
    require(sha(sums) == SUMS and z.read(PREFIX+'SHA256SUMS.txt') == sums, 'release hash')
    expected = {name: value for value, name in (s.split() for s in sums.decode().splitlines())}
    require(len(expected) == 10434, 'incomplete release')
    verified = set()

    def read(name):
        data = z.read(PREFIX+name)
        require(sha(data) == expected[name], 'checksum '+name)
        verified.add(name)
        return data

    read('LICENSE.txt')
    records = read('RECORDS').decode().splitlines()
    meta = list(csv.DictReader(io.StringIO(read('training_data.csv').decode())))
    visits = {r['Patient ID']: r for r in meta}
    require(len(meta) == len(visits), 'duplicate visit ID')
    groups = group_visits(visits)
    assignment = allocate(groups, visits)
    people, visit_group, listed = [], {}, set()
    for g in sorted(groups, key=int):
        split, tag = assignment[g]
        people.append(dict(subject=g, split=split, stratum=tag, visit_ids='+'.join(sorted(groups[g], key=int))))
        for v in groups[g]:
            visit_group[v] = g
            lines = read(f'training_data/{v}.txt').decode().splitlines()
            fields = dict(s[1:].split(': ', 1) for s in lines if s.startswith('#'))
            for key in ('Additional ID','Murmur','Murmur locations'):
                require(fields[key].strip() == visits[v][key], 'metadata mismatch '+v)
            for s in lines[1:]:
                if s and not s.startswith('#'):
                    wav = s.split()[2]
                    require(wav.startswith(v+'_') and wav.endswith('.wav'), 'record owner')
                    listed.add('training_data/'+wav[:-4])
    require(len(records) == len(listed) == 3163 and listed == set(records), 'record inventory')
    pilot = pilot_hashes()
    rows = []
    for path in sorted(records):
        name = path.split('/')[-1]
        v, site = name.split('_')[:2]
        g = visit_group[v]
        split, tag = assignment[g]
        visit = visits[v]
        read(path+'.hea')
        raw = read(path+'.wav')
        pcm = audio(raw, 4000)
        converted = to_2k(pcm)
        seconds = len(pcm)/8000
        tsv = read(path+'.tsv')
        qc = event_check(tsv, seconds)
        rows.append(dict(record=name, subject=g, visit=v, split=split, site=site,
                         visit_murmur=visit['Murmur'], murmur_sites=visit['Murmur locations'],
                         site_listed=int(site in visit['Murmur locations'].split('+')),
                         event_qc=qc, samples_4k=len(pcm)//2, samples_2k=len(converted)//2,
                         wav_sha256=sha(raw), pcm4k_sha256=sha(pcm), pcm2k_sha256=sha(converted),
                         tsv_sha256=sha(tsv)))
    require(verified == set(expected), 'missing file verification')
    require({r['visit'] for r in rows} == set(visits), 'visit without recording')
    require(not pilot.intersection(r['pcm2k_sha256'] for r in rows), 'pilot overlap')
    for key in ('record','wav_sha256','pcm4k_sha256','pcm2k_sha256'):
        require(len({r[key] for r in rows}) == len(rows), 'duplicate '+key)
    out = {'subjects.csv': csv_bytes(people)}
    summary = dict(dataset='PhysioNet CirCor 1.0.3', seed=SEED, official_files_verified=len(verified),
                   sha256sums=SUMS, linked_pairs=sum(len(x)==2 for x in groups.values()),
                   pilot_pcm_checked=len(pilot), pilot_exact_matches=0, split={}, overlaps={})
    subsets = {k:[r for r in rows if r['split']==k] for k in SPLITS}
    for a,b in combinations(SPLITS,2):
        checks = {}
        for key in ('subject','visit','record','pcm4k_sha256','pcm2k_sha256'):
            checks[key] = len({r[key] for r in subsets[a]} & {r[key] for r in subsets[b]})
        require(not any(checks.values()), 'leakage')
        summary['overlaps'][a+'-'+b] = checks
    for k, subset in subsets.items():
        out[k+'.csv'] = csv_bytes(subset)
        summary['split'][k] = dict(subjects=len({r['subject'] for r in subset}),
             strata=dict(Counter(p['stratum'] for p in people if p['split']==k)),
             visits=len({r['visit'] for r in subset}), recordings=len(subset),
             seconds=sum(r['samples_4k'] for r in subset)/4000,
             site_listed_recordings=sum(r['site_listed'] for r in subset),
             event_qc=dict(Counter(r['event_qc'] for r in subset)))
    out['event_flags.csv'] = csv_bytes([r for r in rows if r['event_qc'] != 'ok'])
    out['audit.json'] = (json.dumps(summary, indent=2, sort_keys=True)+'\n').encode()
    out['SHA256SUMS'] = ''.join(f'{sha(out[k])}  {k}\n' for k in sorted(out)).encode()
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--create', action='store_true', help='only usable if v1 does not exist')
    args = parser.parse_args()
    with zipfile.ZipFile(RAW/'circor.zip') as archive:
        outputs = build(archive)
    if args.create:
        LOCK.mkdir(exist_ok=False)
        for file, data in outputs.items():
            (LOCK/file).write_bytes(data)
    for file, data in outputs.items():
        require((LOCK/file).read_bytes() == data, 'lock mismatch '+file)
    print(outputs['audit.json'].decode(), 'PASS', sha(outputs['SHA256SUMS']))
