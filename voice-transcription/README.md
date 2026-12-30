# Voice transcription service

Standalone WebSocket speech-to-text service: DeepFilterNet, Silero VAD, Smart Turn, and selectable TinyASR original or M3C FP32. It does not require an LLM, Java or Ollama.

## Setup

Use Python 3.13 in a virtual environment and install `requirements.txt`. The independent `tinyasr` Python binding is built from source on Windows and requires a Rust toolchain; a locally built wheel can also be installed. Run `python setup_models.py` to download and verify the original Telugu-family and English packs. `VOICE_MODELS_DIR` overrides the model directory; `python setup_models.py --verify-only` checks both files. DeepFilterNet and Pipecat manage their own assets. Run `.venv\Scripts\python.exe app.py` on 127.0.0.1:8791.

Choose M3C or TinyASR in the UI. TinyASR detects a language per utterance and switches among the installed packs; mixed-language recognition is not guaranteed. M3C uses its trained Hindi profile. Start the local service with `start-local.ps1` to configure the M3C files. `TINYASR_THREADS` defaults to 4. The binding uses the Silero model bundled with Pipecat. For full-context recognition, speech is temporarily written to a local WAV and removed immediately after transcription. GPL-3.0 terms apply to TinyASR; review them before distribution.

`GET /health` reports readiness, language and whether the single session is active. `/voice` accepts binary 20 ms frames of 48 kHz mono PCM16 (1920 bytes), sent at real-time speed, including silence. The service emits `Ready`, `Listening`, `Transcript`, and `Error` JSON events. Send `{"type":"interrupt"}` to invalidate pending results. Set `VOICE_ALLOWED_ORIGINS` to comma-separated exact origins for a separately hosted browser. Origin checks are not authentication; use authentication and TLS before public deployment.

The DevCorp voice page connects to this service through the `/health` and `/voice` routes.

## Linux container

The Docker builder compiles the M3 native C API and TinyLID into `native/libtinyasr.so`. The runtime image downloads the original packs and the private M3C files into the persistent model volume, verifies the pinned SHA-256 values, and then starts the service. It needs a Hugging Face fine-grained token with read-only access to `Gautham9566/TinyASR-M3C-FP32` as `HF_TOKEN`; do not commit the token or model weights. The GitHub deployment workflow reads the `M3C_HF_TOKEN` Actions secret and installs it on the server as `~/app/.env.hf` with owner-only permissions. Docker administrators can still inspect container environment variables.

The Linux validation workflow builds the image and exercises the native runtime and both recognizers with synthetic audio before production deployment. M3C uses its paired `.tzf`, `.mdyn`, and metadata; loading only the `.tzf` omits its dynamic weights.

## Test

Set `VOICE_TEST_AUDIO` to a raw 48 kHz mono float32 speech fixture and run `python test_network.py`. Optionally set `VOICE_TEST_EXPECT` to a substring expected in the transcript. The test starts a temporary server and uses local models.
