"""Load an M3 FP32 model with its required dynamic decoder sidecar."""
import ctypes as c
import hashlib
import json
from pathlib import Path


def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


class M3Model:
    def __init__(self, model, vad, runtime, threads=4):
        model = Path(model).resolve()
        sidecar = model.with_suffix('.mdyn')
        metadata = json.loads(model.with_suffix('.json').read_text(encoding='utf8'))
        if sha256(model) != metadata['runtime_sha256'] or sha256(sidecar) != metadata['sidecar_sha256']:
            raise ValueError('M3 model or sidecar checksum mismatch')
        self.lib = c.CDLL(str(Path(runtime).resolve()))
        ptr, string, size, num = c.c_void_p, c.c_char_p, c.c_size_t, c.c_uint32
        for name, result, args in [
            ('load_file', ptr, [string, string, string, size]),
            ('free', None, [ptr]), ('set_threads', None, [ptr, num]),
            ('m3_attach', c.c_int, [ptr, ptr, size, string, size]),
            ('file_new', ptr, [ptr, string, num, string, size]),
            ('file_push', None, [ptr, ptr, size]), ('file_finish', None, [ptr]),
            ('file_next', string, [ptr]), ('file_free', None, [ptr]),
        ]:
            fn = getattr(self.lib, 'tinyasr_' + name)
            fn.argtypes, fn.restype = args, result
        self.handle = None
        err = c.create_string_buffer(1024)
        self.handle = self.lib.tinyasr_load_file(str(model).encode('utf8'), str(vad).encode('utf8'), err, len(err))
        if not self.handle:
            raise RuntimeError('M3 model failed to load: ' + err.value.decode('utf8', 'replace'))
        try:
            data = sidecar.read_bytes()
            buf = c.create_string_buffer(data)
            if not self.lib.tinyasr_m3_attach(self.handle, buf, len(data), err, len(err)):
                raise RuntimeError('M3 sidecar rejected: ' + err.value.decode('utf8', 'replace'))
            self.lib.tinyasr_set_threads(self.handle, threads)
        except BaseException:
            self.close()
            raise

    def recognize(self, samples, language):
        err = c.create_string_buffer(1024)
        handle = self.lib.tinyasr_file_new(self.handle, language.encode('ascii'), 4, err, len(err))
        if not handle:
            raise RuntimeError('M3 decoder failed: ' + err.value.decode('utf8', 'replace'))
        tokens = []
        try:
            samples = samples.astype('<f4', copy=False)
            self.lib.tinyasr_file_push(handle, c.c_void_p(samples.ctypes.data), samples.size)
            self.lib.tinyasr_file_finish(handle)
            while part := self.lib.tinyasr_file_next(handle):
                tokens.extend(json.loads(part))
            return ''.join(('' if t.get('join') else ' ') + t['text'] for t in tokens).strip()
        finally:
            self.lib.tinyasr_file_free(handle)

    def close(self):
        if self.handle:
            self.lib.tinyasr_free(self.handle)
            self.handle = None
