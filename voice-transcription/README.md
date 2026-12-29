# Voice transcription service

Standalone WebSocket speech-to-text service: DeepFilterNet, Silero VAD, Smart Turn and original TinyASR INT4. It does not require an LLM, Java or Ollama.

## Setup

Use Python 3.13 in a virtual environment and install `requirements.txt`. The independent `tinyasr` Python binding is built from source on Windows and requires a Rust toolchain; a locally built wheel can also be installed. Run `python setup_models.py` to download and verify the original Telugu-family and English packs. `VOICE_MODELS_DIR` overrides the model directory; `python setup_models.py --verify-only` checks both files. DeepFilterNet and Pipecat manage their own assets. Run `.venv\Scripts\python.exe app.py` on 127.0.0.1:8791.

Set `TINYASR_LANGUAGE` to `te` (default), `ta`, `kn`, `ml`, or `en`. The service uses one selected language at startup; it does not yet automatically detect language or guarantee mixed Telugu-English recognition. `TINYASR_THREADS` defaults to 4. The binding uses the Silero model bundled with Pipecat. For full-context recognition, speech is temporarily written to a local WAV and removed immediately after transcription. GPL-3.0 terms apply to TinyASR; review them before distribution.

`GET /health` reports readiness, language and whether the single session is active. `/voice` accepts binary 20 ms frames of 48 kHz mono PCM16 (1920 bytes), sent at real-time speed, including silence. The service emits `Ready`, `Listening`, `Transcript`, and `Error` JSON events. Send `{"type":"interrupt"}` to invalidate pending results. Set `VOICE_ALLOWED_ORIGINS` to comma-separated exact origins for a separately hosted browser. Origin checks are not authentication; use authentication and TLS before public deployment.

The existing frontend was not changed and uses a different status and event contract. Connecting it to this service requires separate frontend integration.

## Test

Set `VOICE_TEST_AUDIO` to a raw 48 kHz mono float32 speech fixture and run `python test_network.py`. Optionally set `VOICE_TEST_EXPECT` to a substring expected in the transcript. The test starts a temporary server and uses local models.
