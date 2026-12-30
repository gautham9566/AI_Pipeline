"""Download and verify the original speech model packs used by this service."""
import argparse
import csv
import gzip
import hashlib
import os
import shutil
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(os.getenv('VOICE_MODELS_DIR', Path(__file__).resolve().parent / 'models'))
PINS = {
    'ta-te-kn-ml.tzf': 'f00f25e36f8c93b2fa5dc013551082da6084efc23154eab9f60aaf35500659e4',
    'en-es-it-pt.tzf': '93d31b5893148bc52012611ad0075fd84d1b51eee5b32bac8fca39fa1c8afdf3',
    'hi-mr-ur.tzf': '8b936c34c4aa1857425c016e5e304db87419129d3509835fd539ade5ddd4a133',
    'tinylid.bin': 'fd4535843d26625a3267b5ca269e145007c62188da718672930bb409653e64bc',
}
M3_REPO = 'Gautham9566/TinyASR-M3C-FP32'
M3_REVISION = '5a6f61cbc5475809acab3e829848945ca8e503e7'
V3_REVISION = '7197819b0fd186d776e564a7eab23395867fe53e'
V3_PREFIX = 'ensemble-v3-quantized/assets/'
M3_PINS = {
    'M3C-epoch-03-b08f5b76b470.tzf': 'a6a36df3a25864a34cc3f78ccf7d002348e8bc806bb5f08b30837f8bda8bfd50',
    'M3C-epoch-03-b08f5b76b470.mdyn': '8919281002137b92e341f888628f787d8ae3137ddaa64f2a962193253f452eba',
    'M3C-epoch-03-b08f5b76b470.json': 'af21324c6538f242a22140b44afc3752125dae6c25e890951a164dac1633a62e',
}

def verify(path, digest):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() == digest

def ensure_private_m3(verify_only=False):
    from huggingface_hub import hf_hub_download
    destination = ROOT / 'm3c'
    missing = [name for name, digest in M3_PINS.items()
               if not (destination / name).is_file() or not verify(destination / name, digest)]
    if not missing:
        return
    if verify_only:
        raise RuntimeError('Missing or invalid M3C files: ' + ', '.join(missing))
    token = os.environ.get('HF_TOKEN')
    if not token:
        raise RuntimeError('HF_TOKEN is required to download the private M3C model')
    destination.mkdir(parents=True, exist_ok=True)
    for name in missing:
        path = Path(hf_hub_download(repo_id=M3_REPO, filename=name, revision=M3_REVISION,
                                    local_dir=destination, token=token))
        if not verify(path, M3_PINS[name]):
            path.unlink(missing_ok=True)
            raise RuntimeError('M3C checksum mismatch: ' + name)

def ensure_private_v3(verify_only=False):
    from huggingface_hub import hf_hub_download
    home = Path(os.environ['TINYASR_V3_HOME'])
    root = Path(os.environ['TINYASR_V3_ASSETS'])
    download_root = ROOT / 'v3'
    if root.resolve() != (download_root / V3_PREFIX).resolve():
        raise RuntimeError('Unexpected V3 asset directory')
    with (home / 'assets.csv').open(newline='', encoding='utf8') as source:
        rows = list(csv.DictReader(source))
    token = os.environ.get('HF_TOKEN')
    for row in rows:
        name = row['file'].replace('\\', '/')
        path = Path(name)
        if path.is_absolute() or '..' in path.parts:
            raise RuntimeError('Invalid V3 asset path')
        target = root / path
        if target.is_file() and target.stat().st_size == int(row['bytes']) and verify(target, row['SHA256'].lower()):
            continue
        if verify_only:
            raise RuntimeError('Missing or invalid V3 asset: ' + name)
        if not token:
            raise RuntimeError('HF_TOKEN is required to download private V3 assets')
        print('Downloading V3 asset:', name, flush=True)
        downloaded = Path(hf_hub_download(repo_id=M3_REPO, filename=V3_PREFIX + name, revision=V3_REVISION,
                                          local_dir=download_root, token=token))
        if downloaded.stat().st_size != int(row['bytes']) or not verify(downloaded, row['SHA256'].lower()):
            downloaded.unlink(missing_ok=True)
            raise RuntimeError('V3 asset checksum mismatch: ' + name)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, digest in PINS.items():
        dest = ROOT / name
        if dest.is_file() and verify(dest, digest):
            continue
        if args.verify_only:
            raise RuntimeError('Missing or invalid model: ' + str(dest))
        temp = dest.with_suffix('.partial')
        url = 'https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/' + name + '.gz'
        print('Downloading', name, flush=True)
        try:
            with urlopen(url, timeout=120) as response, gzip.GzipFile(fileobj=response) as data, temp.open('wb') as out:
                shutil.copyfileobj(data, out)
            if not verify(temp, digest):
                raise RuntimeError('Model checksum mismatch: ' + name)
            temp.replace(dest)
        finally:
            temp.unlink(missing_ok=True)
    if os.getenv('TINYASR_M3_MODEL'):
        ensure_private_m3(args.verify_only)
    if os.getenv('TINYASR_V3_ASSETS'):
        ensure_private_v3(args.verify_only)
    print('Speech model packs verified')

if __name__ == '__main__':
    main()
