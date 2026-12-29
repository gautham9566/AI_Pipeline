import asyncio
import os
import threading
import tempfile
import wave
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
    def __init__(self, log):
        self.log = log
        self.filter = DeepFilterModel(intra_op_num_threads=1)
        self.lock = threading.Lock()
        language = os.getenv("TINYASR_LANGUAGE", "te").lower()
        packs = {"te": "ta-te-kn-ml.tzf", "ta": "ta-te-kn-ml.tzf", "kn": "ta-te-kn-ml.tzf", "ml": "ta-te-kn-ml.tzf", "en": "en-es-it-pt.tzf"}
        if language not in packs:
            raise ValueError("TINYASR_LANGUAGE must be one of te, ta, kn, ml, en")
        self.language = language
        from pipecat.audio.vad import silero
        vad = Path(silero.__file__).parent / "data" / "silero_vad.onnx"
        self.asr = Model(ROOT / packs[language], vad=vad, offline=True,
                         threads=int(os.getenv("TINYASR_THREADS", "4")))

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
                return self.asr.transcribe(path, language=self.language).text.strip()

    def close(self):
        with self.lock:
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
        text = await self.session.transcribe(audio, preview=True)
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
        if (state == VADState.STOPPING and self.active and not self.transcript
                and start - self.last_voice >= self.pause - 0.23):
            self.transcript = asyncio.create_task(self.session.transcribe(bytes(self.audio)))
        if talking and len(self.audio) >= self.next_preview and self.session.speech.asr:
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
