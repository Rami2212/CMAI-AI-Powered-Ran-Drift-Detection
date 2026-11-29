"""Download the public Zenodo archive in verified, resumable HTTP ranges."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import time
import urllib.request

URL = 'https://zenodo.org/records/17815388/files/Dataset_03.zip?download=1'
SIZE = 709421773
MD5 = 'f9e3517853f6a21f3b49ad089f1b8da0'
ROOT = Path('data/raw')
PARTS = ROOT / 'Dataset_03.parts'
BLOCK = 8 * 1024 * 1024

def fetch(i):
    start, end = i * BLOCK, min((i + 1) * BLOCK, SIZE) - 1
    target = PARTS / f'{i:04d}.part'
    if target.exists() and target.stat().st_size == end - start + 1:
        return i
    for attempt in range(5):
        try:
            req = urllib.request.Request(URL, headers={'Range': f'bytes={start}-{end}'})
            with urllib.request.urlopen(req, timeout=90) as response:
                if response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{SIZE}':
                    raise ValueError('Server did not honor range request')
                with target.with_suffix('.tmp').open('wb') as out:
                    while chunk := response.read(1024 * 1024):
                        out.write(chunk)
            if target.with_suffix('.tmp').stat().st_size != end - start + 1:
                raise ValueError('Incomplete range')
            target.with_suffix('.tmp').replace(target)
            return i
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)

def main():
    PARTS.mkdir(parents=True, exist_ok=True)
    count = (SIZE + BLOCK - 1) // BLOCK
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for completed, i in enumerate(pool.map(fetch, range(count)), 1):
            print(f'Downloaded {completed}/{count} parts', flush=True)
    checksum = hashlib.md5()
    dest = ROOT / 'Dataset_03.verified.zip'
    with dest.with_suffix('.tmp').open('wb') as out:
        for i in range(count):
            with (PARTS / f'{i:04d}.part').open('rb') as stream:
                while chunk := stream.read(1024 * 1024):
                    out.write(chunk)
                    checksum.update(chunk)
    if checksum.hexdigest() != MD5:
        raise ValueError('Archive checksum mismatch')
    dest.with_suffix('.tmp').replace(dest)
    print(f'Archive verified: {dest}', flush=True)

if __name__ == '__main__':
    main()
