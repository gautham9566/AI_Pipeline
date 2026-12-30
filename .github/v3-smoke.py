"""Exercise both deployed recognizers over WebSocket with synthetic PCM fixtures."""
import asyncio, json, os, time
from pathlib import Path
import httpx, websockets


async def main():
    async with httpx.AsyncClient(trust_env=False) as client:
        health = (await client.get('http://127.0.0.1:8791/health')).json()
        assert health['ready'] and health['tinyasr_auto'] and health['ensemble_v3'], health
        models = [('tinyasr','english.pcm')]
        if os.getenv('SMOKE_PUBLIC_ONLY') != '1':
            assert health['m3c'], health
            models.append(('m3c','hindi.pcm'))
            models.extend([('ensemble-v3','english.pcm'), ('ensemble-v3','hindi.pcm')])
        for model, fixture in models:
            async with websockets.connect('ws://127.0.0.1:8791/voice?model='+model,
                                          origin='http://127.0.0.1:8791', open_timeout=30) as ws:
                first = json.loads(await asyncio.wait_for(ws.recv(), 45))
                assert first['state'] == 'Ready', first
                active = (await client.get('http://127.0.0.1:8791/health')).json()
                assert active['active'] and active['recognizer'] == model, active
                audio = Path('/test', fixture).read_bytes() + bytes(48000*2*3)
                started = time.monotonic()
                for offset in range(0,len(audio),1920):
                    await ws.send(audio[offset:offset+1920].ljust(1920,b'\0'))
                    await asyncio.sleep(max(0,started+(offset//1920+1)*.02-time.monotonic()))
                async with asyncio.timeout(45):
                    while True:
                        event = json.loads(await ws.recv())
                        if event['state'] == 'Error' or (event['state'] == 'Ready' and event.get('message')):
                            raise RuntimeError(event)
                        if event['state'] == 'Transcript':
                            assert event['final'] and event['text'].strip(), event
                            print('PASS:', model, 'returned a transcript', flush=True)
                            break
            for _ in range(100):
                if not (await client.get('http://127.0.0.1:8791/health')).json()['active']: break
                await asyncio.sleep(.1)
            else: raise RuntimeError('session did not release')

asyncio.run(main())
