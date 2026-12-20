"""Exercise the app's live session routes with a pre-existing sample video."""
import asyncio
from pathlib import Path
import cv2
from demo import app

class Request:
    def __init__(self,data):self.data=data
    async def body(self):return self.data

async def main():
    ident=app.start_session('slovo_compare')['id'];video=Path(__file__).resolve().parents[1]/'data/slovo-video-pilot/train-school.mp4';cap=cv2.VideoCapture(str(video));count=0
    try:
        assert app.capture(ident,'begin')['ok']
        while count<25:
            ok,frame=cap.read()
            if not ok:break
            frame=cv2.flip(frame,1);h,w=frame.shape[:2];frame=cv2.resize(frame,(480,round(480*h/w)));_,jpg=cv2.imencode('.jpg',frame)
            response=await app.frame(ident,Request(jpg.tobytes()),auto=False);count+=1
            assert response['progress']==count
        result=app.capture(ident,'finish');assert result['frames']==count and len(result['results'])==2
        print('pass: route begin -> frames -> finish; results',[(x['model'],x['label']) for x in result['results']])
    finally:cap.release();app.stop_session(ident)
    assert ident not in app.sessions
    original=app.start_session('original')['id'];app.stop_session(original)
    print('pass: original model session still opens and closes')
asyncio.run(main())
