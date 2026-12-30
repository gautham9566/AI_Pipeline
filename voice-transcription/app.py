"""Standalone, local speech-to-text WebSocket service."""
import asyncio
import json
import logging
import os
import sys
import uuid
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pipecat.frames.frames import InputAudioRawFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.workers.runner import WorkerRunner

from audio import Microphone, Speech
from language_detector import UnsupportedLanguageError
from setup_models import ROOT

log = logging.getLogger("voice")

@asynccontextmanager
async def lifespan(app):
    app.state.speech = None
    app.state.slot = asyncio.Lock()
    try:
        yield
    finally:
        if app.state.speech is not None:
            await asyncio.to_thread(app.state.speech.close)

def log_event(event, **fields):
    log.info("%s %s", event, fields)

app = FastAPI(lifespan=lifespan)

@app.get('/health')
async def health():
    speech = app.state.speech
    available = {name: (ROOT / filename).is_file() for name, filename in {
        'south': 'ta-te-kn-ml.tzf', 'western': 'en-es-it-pt.tzf', 'hindi': 'hi-mr-ur.tzf'}.items()}
    model = os.getenv('TINYASR_M3_MODEL')
    runtime = os.getenv('TINYASR_M3_RUNTIME')
    m3 = bool(model and runtime and all(p.is_file() for p in (Path(model), Path(model).with_suffix('.mdyn'), Path(model).with_suffix('.json'), Path(runtime))))
    v3_path = os.getenv('TINYASR_V3_HOME')
    v3_assets = Path(os.getenv('TINYASR_V3_ASSETS', str(Path(v3_path) / 'assets'))) if v3_path else None
    executable = 'tinyasr-v3-lowram.exe' if sys.platform == 'win32' else 'tinyasr-v3-lowram'
    v3 = bool(v3_path and (Path(v3_path) / executable).is_file() and (v3_assets / 'm4a' / 'model.tzf').is_file() and (v3_assets / 'm4a' / 'dynamic.mdyn').is_file())
    library = 'tinylid.dll' if sys.platform == 'win32' else 'libtinyasr.so'
    detector = (ROOT / 'tinylid.bin').is_file() and (Path(__file__).parent / 'native' / library).is_file()
    return {'ready': (any(available.values()) and detector) or m3 or v3, 'active': app.state.slot.locked(), 'recognizer': speech.model_id if speech else None, 'language': speech.language if speech else None, 'packs': available, 'm3c': m3, 'tinyasr_auto': detector and any(available.values()), 'ensemble_v3': v3}

class Session:
    def __init__(self, socket, speech):
        self.socket, self.speech = socket, speech
        self.generation = 0
        self.turn_id = str(uuid.uuid4())
        self.tasks = set()
        self.closed = False

    async def send(self, state, **values):
        if not self.closed:
            await self.socket.send_json({'state': state, 'generation': self.generation,
                                         'turnId': self.turn_id, 'revision': 0, **values})

    def log(self, event, **fields):
        log_event(event, **fields)

    async def error(self, error):
        log.warning('Voice processing error: %s', type(error).__name__)
        if isinstance(error, UnsupportedLanguageError):
            await self.send('Ready', message=str(error))
        else:
            await self.send('Error', message='Transcription failed. Please try again.')

    async def interrupt(self, **kwargs):
        self.generation += 1
        self.turn_id = str(uuid.uuid4())
        for task in tuple(self.tasks):
            task.cancel()

    async def transcribe(self, audio, preview=False):
        return await self.speech.recognize_async(audio, preview=preview)

    def begin(self, audio, end, transcript):
        generation = self.generation
        async def finish():
            try:
                text = await transcript if transcript else await self.transcribe(audio)
                if self.closed or generation != self.generation:
                    return
                if text:
                    await self.send('Transcript', text=text, final=True)
                else:
                    await self.send('Ready', message='No speech recognized. Please try again.')
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if not self.closed and generation == self.generation:
                    await self.error(exc)
        task = asyncio.create_task(finish())
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

@app.websocket('/voice')
async def voice(socket: WebSocket):
    # Default to local use. Deployments can explicitly allow their own origin.
    origin = socket.headers.get('origin')
    host = socket.headers.get('host', '')
    allowed = {f'http://{host}', f'https://{host}'} | {
        x.strip() for x in os.getenv('VOICE_ALLOWED_ORIGINS', '').split(',') if x.strip()
    }
    if origin and origin not in allowed:
        await socket.close(code=1008)
        return
    await socket.accept()
    if app.state.slot.locked():
        await socket.send_json({'state': 'Error', 'message': 'Voice service is busy.'})
        await socket.close(code=1013)
        return
    async with app.state.slot:
        model = socket.query_params.get('model', 'tinyasr')
        pack = socket.query_params.get('pack', 'south')
        if model not in ('tinyasr', 'm3c', 'ensemble-v3') or pack not in ('south', 'western', 'hindi'):
            await socket.send_json({'state': 'Error', 'message': 'Unknown model or language pack.'})
            await socket.close(code=1008)
            return
        current = app.state.speech
        if current is None or current.model_id != model:
            try:
                replacement = await asyncio.to_thread(Speech, log_event, model, pack)
                app.state.speech = replacement
                if current is not None:
                    await asyncio.to_thread(current.close)
            except Exception:
                log.exception('Unable to load selected model')
                await socket.send_json({'state': 'Error', 'message': 'Unable to load the selected model.'})
                await socket.close(code=1011)
                return
        session = Session(socket, app.state.speech)
        mic = worker = runner_task = None
        try:
            mic = await asyncio.to_thread(Microphone, session)
            await mic.filter.start(48000)
            worker = PipelineWorker(Pipeline([mic]), enable_rtvi=False, idle_timeout_secs=None)
            started = asyncio.Event()
            @worker.event_handler('on_pipeline_started')
            async def pipeline_started(_worker, _frame):
                started.set()
            runner_task = asyncio.create_task(WorkerRunner(handle_sigint=False).run(worker))
            await asyncio.wait_for(started.wait(), timeout=15)
            await session.send('Ready')
            while True:
                event = await socket.receive()
                if event['type'] == 'websocket.disconnect':
                    break
                if event.get('bytes') is not None:
                    pcm = event['bytes']
                    if len(pcm) != 1920:
                        await session.send('Error', message='Expected 20 ms of 48 kHz mono PCM16 audio.')
                        continue
                    await worker.queue_frame(InputAudioRawFrame(audio=pcm, sample_rate=48000, num_channels=1))
                elif event.get('text'):
                    try:
                        command = json.loads(event['text'])
                    except (ValueError, TypeError):
                        await session.send('Error', message='Invalid command.')
                        continue
                    if isinstance(command, dict) and command.get('type') == 'interrupt':
                        await session.interrupt()
                        await session.send('Ready')
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            await session.error(exc)
        finally:
            session.closed = True
            await session.interrupt()
            if session.tasks:
                await asyncio.gather(*session.tasks, return_exceptions=True)
            if worker and runner_task and not runner_task.done():
                await worker.cancel()
            if runner_task:
                await asyncio.gather(runner_task, return_exceptions=True)

if __name__ == '__main__':
    import uvicorn
    uvicorn.run('app:app', host='127.0.0.1', port=8791, workers=1)
