import asyncio
import json
import websockets

async def test():
    uri = 'ws://127.0.0.1:8001/ws'
    async with websockets.connect(uri) as ws:
        print('connected')
        msg = await ws.recv()
        print('recv1', msg)
        await ws.send(json.dumps({'action':'set_jammer','jammer_type':1}))
        print('sent jam')
        msg = await ws.recv()
        print('recv2', msg)
        await ws.send(json.dumps({'action':'mitigate','drone_id':0,'channel':3}))
        print('sent mit')
        msg = await ws.recv()
        print('recv3', msg)

asyncio.run(test())
