import asyncio
import os
import threading
import tempfile
import wave
import json
import subprocess
import sys
from pathlib import Path
from collections import deque
from time import perf_counter

import numpy as np
import soxr
from tinyasr import Model
from deepfilter_stream import DeepFilterModel
from pipecat.audio.filters.base_audio_filter import BaseAudioFilter
from pipecat.audio.turn.smart_turn.base_smart_turn import EndOfTurnState, SmartTurnParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams, VADState
from pipecat.frames.frames import InputAudioRawFrame
from pipecat.processors.frame_processor import FrameProcessor

from setup_models import ROOT
from language_detector import LanguageDetector, UnsupportedLanguageError

PACKS = {'south': 'ta-te-kn-ml.tzf', 'western': 'en-es-it-pt.tzf', 'hindi': 'hi-mr-ur.tzf'}
LANGUAGE_PACK = {language: pack for pack, languages in {
    'south': ('ta', 'te', 'kn', 'ml'), 'western': ('en', 'es', 'it', 'pt'),
    'hindi': ('hi', 'mr', 'ur')}.items() for language in languages}


class DeepFilter(BaseAudioFilter):
    def __init__(self, model):
        self.model = model
        self.enabled = True

    async def start(self, sample_rate):
        self.rate = sample_rate
        self.stream = self.model.new_stream()

    async def stop(self):
        self.stream.reset()

    async def process_frame(self, frame):
        self.enabled = getattr(frame, "enable", self.enabled)

    async def filter(self, audio):
        if not self.enabled:
            return audio
        samples = np.frombuffer(audio, "<i2").astype("float32") / 32768
        clean = self.stream.process(samples, self.rate)
        return (np.clip(clean, -1, 1) * 32767).astype("<i2").tobytes()


class Speech:
    def __init__(self, log, model_id='tinyasr', pack='south'):
        self.log = log
        self.filter = DeepFilterModel(intra_op_num_threads=1)
        self.lock = threading.Lock()
        if model_id not in ('m3c', 'tinyasr', 'ensemble-v3'):
            raise ValueError('Invalid model or language pack')
        self.model_id = model_id
        self.pack = None
        self.language = 'hi' if model_id == 'm3c' else None
        from pipecat.audio.vad import silero
        vad = Path(silero.__file__).parent / "data" / "silero_vad.onnx"
        self.m3 = model_id == 'm3c'
        self.ensemble = model_id == 'ensemble-v3'
        if self.m3:
            from m3_service_adapter import M3Model
            model_path = Path(os.environ['TINYASR_M3_MODEL'])
            runtime = os.environ['TINYASR_M3_RUNTIME']
            self.asr = M3Model(model_path, vad, runtime, int(os.getenv("TINYASR_THREADS", "4")))
        elif self.ensemble:
            self.ensemble_home = Path(os.environ['TINYASR_V3_HOME'])
            self.ensemble_assets = Path(os.getenv('TINYASR_V3_ASSETS', str(self.ensemble_home / 'assets')))
            self.asr = self.ensemble_home / ('tinyasr-v3-lowram.exe' if sys.platform == 'win32' else 'tinyasr-v3-lowram')
            if not self.asr.is_file() or not (self.ensemble_assets / 'm4a' / 'dynamic.mdyn').is_file() or not (self.ensemble_assets / 'm4a' / 'model.tzf').is_file():
                raise RuntimeError('V3 ensemble executable or M4A assets are missing')
        else:
            self.vad_path = vad
            self.threads = int(os.getenv("TINYASR_THREADS", "4"))
            library = 'tinylid.dll' if sys.platform == 'win32' else 'libtinyasr.so'
            self.detector = LanguageDetector(Path(__file__).parent / 'native' / library,
                                             ROOT / 'tinylid.bin', vad, self.threads)
            self.asr = None

    async def _offload(self, operation, *args):
        # Native calls already in progress cannot be interrupted. Skip
        # cancelled operations still waiting on the CPU worker or model lock.
        cancelled = threading.Event()
        try:
            return await asyncio.to_thread(operation, *args, cancelled=cancelled)
        finally:
            cancelled.set()

    async def recognize_async(self, pcm, preview=False):
        return await self._offload(self.recognize, pcm, preview)

    def recognize(self, pcm, preview=False, *, cancelled=None):
        samples = np.frombuffer(pcm, "<i2").astype("float32") / 32768
        if samples.size < 1600 or np.max(np.abs(samples)) < .002:
            return ""
        with self.lock:
            if cancelled and cancelled.is_set():
                return ""
            if self.m3:
                return self.asr.recognize(samples, self.language)
            if self.ensemble:
                process = subprocess.Popen([str(self.asr), '--stdin', '--use-m4a', '--assets', str(self.ensemble_assets)],
                                           cwd=str(self.ensemble_home), stdin=subprocess.PIPE,
                                           stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                           creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                try:
                    payload = pcm
                    deadline = perf_counter() + 120
                    while True:
                        try:
                            out, err = process.communicate(input=payload, timeout=.25)
                            break
                        except subprocess.TimeoutExpired:
                            payload = None
                            if cancelled and cancelled.is_set():
                                process.kill()
                                process.communicate()
                                return ''
                            if perf_counter() >= deadline:
                                raise TimeoutError('V3 ensemble recognition timed out')
                    if process.returncode:
                        raise RuntimeError('V3 ensemble recognition failed: ' + err.decode('utf8', 'replace')[-500:])
                    return ' '.join(obj.get('text', '').strip() for obj in
                                    (json.loads(line) for line in out.decode('utf8').splitlines())
                                    if obj.get('text', '').strip())
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.communicate()
            detected = self.detector.detect(samples)
            if detected is None:
                return ''
            language, confidence = detected
            pack = LANGUAGE_PACK.get(language)
            if pack is None or not (ROOT / PACKS[pack]).is_file():
                raise UnsupportedLanguageError(language)
            self.log('Language detected', language=language, confidence=round(confidence, 3), pack=pack)
            if self.pack != pack:
                self.asr = Model(ROOT / PACKS[pack], vad=self.vad_path, offline=True, threads=self.threads)
                self.pack = pack
            # The binding's full-context API accepts a file path. Keep the
            # recording local and remove the temporary WAV after decoding.
            with tempfile.TemporaryDirectory(prefix="devcorp-asr-") as folder:
                path = Path(folder) / "speech.wav"
                with wave.open(str(path), "wb") as audio:
                    audio.setnchannels(1)
                    audio.setsampwidth(2)
                    audio.setframerate(16000)
                    audio.writeframes(pcm)
                if cancelled and cancelled.is_set():
                    return ""
                return self.asr.transcribe(path, language=language).text.strip()

    def close(self):
        with self.lock:
            if self.m3 and self.asr is not None:
                self.asr.close()
            elif not self.m3 and not self.ensemble:
                self.detector.close()
            self.asr = None


class Microphone(FrameProcessor):
    def __init__(self, session):
        super().__init__()
        self.session = session
        self.filter = DeepFilter(session.speech.filter)
        self.resampler = soxr.ResampleStream(48000, 16000, 1, dtype="int16", quality="LQ")
        self.pause = float(os.getenv("PAUSE_SECONDS", "0.64"))
        self.vad = SileroVADAnalyzer(params=VADParams(start_secs=0.096, stop_secs=self.pause))
        self.vad.set_sample_rate(16000)
        self.turn = LocalSmartTurnAnalyzerV3(sample_rate=16000, params=SmartTurnParams(stop_secs=max(1.4, self.pause + 0.4)))
        self.turn.set_sample_rate(16000)
        self.leading = deque(maxlen=12)
        self.audio = bytearray()
        self.active = False
        self.last_voice = None
        self.pending = bytearray()
        self.filter_ms = 0
        self.vad_ms = 0
        self.frames = 0
        self.preview = None
        self.transcript = None
        self.next_preview = 64000

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if not isinstance(frame, InputAudioRawFrame):
            await self.push_frame(frame, direction)
            return
        try:
            start = perf_counter()
            clean = await self.filter.filter(frame.audio)
            if not clean:
                return
            self.pending.extend(self.resampler.resample_chunk(np.frombuffer(clean, "<i2")).tobytes())
            self.filter_ms += (perf_counter()-start)*1000
            self.frames += 1
            while len(self.pending) >= 1024:
                block = bytes(self.pending[:1024])
                del self.pending[:1024]
                await self.consume(block)
        except Exception as exc:
            await self.session.error(exc)

    async def preview_text(self, audio, generation):
        try:
            text = await self.session.transcribe(audio, preview=True)
        except UnsupportedLanguageError:
            return
        if text and self.session.generation == generation and self.active:
            await self.session.send("Listening", partial=text)

    async def consume(self, block):
        start = perf_counter()
        state = await self.vad.analyze_audio(block)
        self.vad_ms += (perf_counter()-start)*1000
        talking = state == VADState.SPEAKING
        if talking:
            if self.transcript:
                self.transcript.cancel()
                self.transcript = None
            if not self.active:
                if not self.audio:
                    await self.session.interrupt(continuation=True)
                await self.session.send("Listening")
                self.active = True
                if not self.audio:
                    self.audio.extend(b"".join(self.leading))
            self.last_voice = start
        complete = self.turn.append_audio(block, talking) == EndOfTurnState.COMPLETE
        self.leading.append(block)
        if self.active or self.audio:
            self.audio.extend(block)
        # Decode during the pause. Discard this hypothesis if speech resumes.
        if (not self.session.speech.ensemble and state == VADState.STOPPING and self.active and not self.transcript
                and start - self.last_voice >= self.pause - 0.23):
            self.transcript = asyncio.create_task(self.session.transcribe(bytes(self.audio)))
        if not self.session.speech.ensemble and talking and len(self.audio) >= self.next_preview:
            if not self.preview or self.preview.done():
                self.preview = asyncio.create_task(self.preview_text(bytes(self.audio), self.session.generation))
                self.next_preview = len(self.audio) + 80000
        if self.active and state == VADState.QUIET:
            self.active = False
            before = perf_counter()
            if not complete:
                decision, _ = await self.turn.analyze_end_of_turn()
                complete = decision == EndOfTurnState.COMPLETE
            self.session.log("Smart Turn", ms=round((perf_counter()-before)*1000),
                             complete=complete, filter_ms_per_frame=round(self.filter_ms/self.frames, 2),
                             vad_ms_per_frame=round(self.vad_ms/self.frames, 2))
        if self.audio and ((complete and not talking) or len(self.audio) >= 32000*60):
            if self.preview:
                self.preview.cancel()
            self.next_preview = 64000
            self.session.begin(bytes(self.audio), self.last_voice, self.transcript)
            self.transcript = None
            self.audio.clear()
            self.leading.clear()
            self.turn.clear()
            self.active = False

    async def cleanup(self):
        jobs = [task for task in (self.preview, self.transcript) if task]
        for task in jobs:
            task.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
        await self.filter.stop()
        await self.turn.cleanup()
        await self.vad.cleanup()
        await super().cleanup()
