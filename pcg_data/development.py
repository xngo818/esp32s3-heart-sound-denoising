"""Stream one recording at a time. No final-test mode in this development loader."""
import csv
import io
import zipfile
import numpy as np

from freeze import LOCK, RAW, PREFIX, audio, require, sha, to_2k

LOCK_DIGEST = '13d2d7c16e018923404893688f7ffcb9e7379c7def6e0b41ab79c3e58c2e2b4b'


def recordings(split):
    """Yield (row, float32 mono samples at 2000 Hz). Fit and calibrate on train only."""
    if split not in ('train', 'validation'):
        raise ValueError('Development accepts train or validation only.')
    digest_file = (LOCK/'SHA256SUMS').read_bytes()
    require(sha(digest_file) == LOCK_DIGEST, 'v1 checksum manifest changed')
    sums = {p: h for h, p in (s.split() for s in digest_file.decode().splitlines())}
    name = split+'.csv'
    data = (LOCK/name).read_bytes()
    require(sha(data) == sums[name], name+' changed')
    with zipfile.ZipFile(RAW/'circor.zip') as z:
        for row in csv.DictReader(io.StringIO(data.decode())):
            require(row['split'] == split, 'wrong split')
            source = z.read(PREFIX+'training_data/'+row['record']+'.wav')
            require(sha(source) == row['wav_sha256'], 'WAV digest')
            pcm = to_2k(audio(source, 4000))
            require(sha(pcm) == row['pcm2k_sha256'], 'resampling mismatch')
            yield row, np.frombuffer(pcm, dtype='<i2').astype('float32')/32768


if __name__ == '__main__':
    try:
        next(recordings('test'))
    except ValueError as e:
        require('Development accepts' in str(e), 'unexpected error')
    else:
        raise RuntimeError('test should be blocked')
    for split, expected in [('train', 2183), ('validation', 489)]:
        n = 0
        for row, x in recordings(split):
            require(len(x) == int(row['samples_2k']) and np.isfinite(x).all(), row['record'])
            n += 1
        require(n == expected, 'count')
        print(split, n, 'PASS')
    print('test blocked PASS')
