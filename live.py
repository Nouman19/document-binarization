"""Local browser demo. Binds only to this computer. Stop with Ctrl+C."""
from http.server import BaseHTTPRequestHandler,HTTPServer
from pathlib import Path
from urllib.parse import urlparse,parse_qs
import base64
import json
import cv2
import numpy as np
from pipeline import pipeline,Settings

ROOT = Path(__file__).resolve().parent
class Handler(BaseHTTPRequestHandler):
    def reply(self,status,mime,data):
        self.send_response(status)
        self.send_header("Content-Type",mime)
        self.send_header("Content-Length",str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path != '/':
            return self.send_error(404)
        self.reply(200,'text/html; charset=utf-8',(ROOT/'live.html').read_bytes())

    def do_POST(self):
        try:
            url = urlparse(self.path)
            if url.path != '/run' or self.headers.get('X-Demo') != 'local':
                return self.send_error(403)
            q = {k:v[0] for k,v in parse_qs(url.query).items()}
            cfg = Settings(k=float(q['k']), median=int(q['median']),clip=float(q['clip']),
                           cutoff=float(q['cutoff']),window=int(q['window']),color=q['color'],
                           background=int(q['background']),area=int(q['area']))
            size = int(self.headers.get('Content-Length',0))
            if not 0<=size<=20_000_000:
                raise ValueError('Select an image under 20 MB.')
            if size:
                data = self.rfile.read(size)
            else:
                name = q['sample']
                if name not in ('shadow','lamp','noise','motion','clutter','occlusion','scan'):
                    raise ValueError('Unknown sample.')
                data = (ROOT/'samples'/(name+'.png')).read_bytes()
            a = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
            if a is None:
                raise ValueError('Use a readable PNG or JPEG file.')
            st,features = pipeline(a,cfg)
            views = {'input':cv2.resize(a,st['gray'].shape[::-1])}
            views.update(st)
            images = {k:base64.b64encode(cv2.imencode('.png',v)[1]).decode()
                      for k,v in views.items()}
            self.reply(200,'application/json',json.dumps(dict(images=images,info=features)).encode())
        except (KeyError,ValueError,cv2.error,OSError) as e:
            self.reply(400,'text/plain',str(e).encode())

if __name__=='__main__':
    print("Open http://127.0.0.1:8765 in a browser. Stop with Ctrl+C.",flush=True)
    HTTPServer(('127.0.0.1',8765),Handler).serve_forever()
