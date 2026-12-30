"""TinyASR's on-device language detector, called through its C API."""
import ctypes as c
from pathlib import Path
import numpy as np


class UnsupportedLanguageError(Exception):
    def __init__(self, language):
        super().__init__(f"Detected language '{language}' is not in an installed TinyASR pack.")


class LanguageDetector:
    def __init__(self, library, model, vad, threads=4):
        self.lib = c.CDLL(str(Path(library).resolve()))
        ptr, size, num, fp = c.c_void_p, c.c_size_t, c.c_uint32, c.POINTER(c.c_float)
        specs = [
            ('load', ptr, [ptr, size]), ('free', None, [ptr]),
            ('set_threads', None, [ptr, num]), ('set_vad', c.c_int32, [ptr, ptr, size]),
            ('num_languages', num, [ptr]), ('language', c.c_char_p, [ptr, num]),
            ('speech', c.c_int64, [ptr, fp, size, fp]),
            ('predict_parallel', c.c_int32, [ptr, fp, size, num, c.c_int32, fp]),
        ]
        for name, result, args in specs:
            fn = getattr(self.lib, 'tinylid_' + name)
            fn.argtypes, fn.restype = args, result
        data = Path(model).read_bytes()
        buf = c.create_string_buffer(data)
        self.handle = self.lib.tinylid_load(buf, len(data))
        if not self.handle: raise RuntimeError('Could not load language detector')
        try:
            data = Path(vad).read_bytes(); buf = c.create_string_buffer(data)
            if self.lib.tinylid_set_vad(self.handle, buf, len(data)) != 0:
                raise RuntimeError('Could not load language detector VAD')
            self.lib.tinylid_set_threads(self.handle, threads)
            self.count = self.lib.tinylid_num_languages(self.handle)
            self.languages = [self.lib.tinylid_language(self.handle, i).decode('utf8') for i in range(self.count)]
        except BaseException:
            self.close(); raise

    def detect(self, samples):
        samples = np.ascontiguousarray(samples, dtype=np.float32)
        speech = np.empty_like(samples)
        fp = c.POINTER(c.c_float)
        n = self.lib.tinylid_speech(self.handle, samples.ctypes.data_as(fp), samples.size, speech.ctypes.data_as(fp))
        if n < 0: raise RuntimeError('Language detection VAD failed')
        if n == 0: return None
        scores = np.empty(self.count, dtype=np.float32)
        if self.lib.tinylid_predict_parallel(self.handle, speech.ctypes.data_as(fp), n, 16000, 0, scores.ctypes.data_as(fp)) != 0:
            raise RuntimeError('Language detection failed')
        index = int(np.argmax(scores))
        return self.languages[index], float(scores[index])

    def close(self):
        if self.handle:
            self.lib.tinylid_free(self.handle)
            self.handle = None
