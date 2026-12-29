import asyncio, json, os, socket, subprocess, sys, time
from pathlib import Path
import httpx, numpy as np, websockets

async def run():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'app:app', '--host', '127.0.0.1', '--port', str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f'http://127.0.0.1:{port}'
    try:
        async with httpx.AsyncClient(trust_env=False) as client:
            for _ in range(100):
                if proc.poll() is not None: raise RuntimeError('Server exited')
                try:
                    r = await client.get(url+'/health', timeout=1)
                    if r.status_code == 200: break
                except httpx.HTTPError: pass
                await asyncio.sleep(.2)
            else: raise TimeoutError('Server startup')
            assert r.json()['ready']
            wsurl=f'ws://127.0.0.1:{port}/voice'
            async with websockets.connect(wsurl, origin=url) as ws:
                assert json.loads(await asyncio.wait_for(ws.recv(), 15))['state']=='Ready'
                async with websockets.connect(wsurl, origin=url) as other:
                    assert json.loads(await other.recv())['message']=='Voice service is busy.'
                await ws.send(b'bad')
                assert json.loads(await ws.recv())['state']=='Error'
                x=np.fromfile(Path(os.environ['VOICE_TEST_AUDIO']),dtype=np.float32)
                pcm=(np.clip(x,-1,1)*32767).astype('<i2').tobytes()+bytes(48000*2*3)
                start=time.monotonic()
                for pos in range(0,len(pcm),1920):
                    await ws.send(pcm[pos:pos+1920].ljust(1920,b'\0'))
                    await asyncio.sleep(max(0,start+(pos//1920+1)*.02-time.monotonic()))
                async with asyncio.timeout(10):
                    while True:
                        event=json.loads(await ws.recv())
                        if event['state']=='Transcript':
                            assert event['final'] and event['text'].strip(),event
                            expected = os.getenv('VOICE_TEST_EXPECT', '').casefold()
                            assert not expected or expected in event['text'].casefold(), event
                            print('Final transcript:',event['text'])
                            break
            for _ in range(50):
                if not (await client.get(url+'/health')).json()['active']:break
                await asyncio.sleep(.1)
            else: raise AssertionError('Session slot not released')
            async with websockets.connect(wsurl,origin=url) as ws:
                assert json.loads(await asyncio.wait_for(ws.recv(),15))['state']=='Ready'
            try:
                async with websockets.connect(wsurl,origin='https://untrusted.invalid'): pass
                raise AssertionError('Untrusted origin accepted')
            except websockets.exceptions.InvalidStatus: pass
            print('PASS health, audio, busy, invalid frame, disconnect, reconnect and origin')
    finally:
        proc.terminate()
        try: proc.wait(timeout=15)
        except subprocess.TimeoutExpired: proc.kill(); proc.wait()

asyncio.run(run())
