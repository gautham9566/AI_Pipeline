"""Download and verify the original TinyASR model packs used by this service."""
import argparse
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

def verify(path, digest):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() == digest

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
    print('TinyASR model packs verified')

if __name__ == '__main__':
    main()
