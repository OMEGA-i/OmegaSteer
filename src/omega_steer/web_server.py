"""Authenticated viewer and isolated Ω-Steer inference requests."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
import mimetypes
import base64
import hashlib
import hmac
import threading
import traceback

GENERATION_SLOT = threading.BoundedSemaphore(1)

ROBOTS = ('g1', 'a3', 'h2', 'sih2300')


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def status(runs):
    result = []
    for robot in ROBOTS:
        stages = {}
        for stage in ('tokenizer', 'root', 'pose'):
            folder = runs / robot / 'fsq100k_25fps' / stage
            sync = read_json(folder / 'swanlab_sync.json')
            complete = read_json(folder / 'completed.json')
            stages[stage] = {'state': 'failed' if (folder / 'failed.json').exists() else 'completed' if complete else 'started' if (folder / 'audit.json').exists() else 'pending', 'step': complete.get('global_step', sync.get('last_step', 0)), 'url': sync.get('url'), 'throughput': read_json(folder / 'throughput.json')}
        # Generation requires an independently validated inference adapter, not just files.
        result.append({'id': robot, 'stages': stages, 'generation_ready': all(stages[s]['state'] == 'completed' and (runs/robot/'fsq100k_25fps'/s/ck).is_file() for s,ck in [('tokenizer','last.ckpt'),('root','best.ckpt'),('pose','best.ckpt')])})
    return {'robots': result, 'output_fps': 25, 'consumer_hz': 50}


def safe_file(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        return None
    return path


def handler(web, assets, runs, credentials=None):
    streams = None
    expected = hashlib.sha256((credentials["username"]+":"+credentials["password"]).encode()).digest() if credentials else None
    class Handler(BaseHTTPRequestHandler):
        def authenticated(self):
            if expected is None:
                return True
            try:
                scheme, value = self.headers.get('Authorization', '').split(' ', 1)
                raw = base64.b64decode(value, validate=True) if scheme.lower() == 'basic' else b''
            except (ValueError, TypeError):
                raw = b''
            if hmac.compare_digest(hashlib.sha256(raw).digest(), expected):
                return True
            body = b'Authentication required.'
            self.send_response(401)
            self.send_header('WWW-Authenticate', 'Basic realm="OmegaSteer", charset="UTF-8"')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Type', 'text/plain; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            if self.command != 'HEAD':
                self.wfile.write(body)
            return False

        def do_HEAD(self):
            if self.authenticated():
                self.send_response(200)
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()

        def do_POST(self):
            nonlocal streams
            if not self.authenticated():
                return
            if self.path not in ('/api/generate', '/api/stream', '/api/stream/close'):
                return self.send_error(404)
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 1024:
                    raise ValueError('Invalid request size')
                args = json.loads(self.rfile.read(size))
                robot = args['robot']
                vx, vy = float(args['vx']), float(args['vy'])
                wz = float(args.get('wz',0))
                if robot not in ROBOTS or not (-2 <= vx <= 2 and -2 <= vy <= 2 and -.6 <= wz <= .6):
                    raise ValueError('Invalid robot or velocity')
            except (ValueError, KeyError, TypeError):
                return self.send_error(400)
            if self.path == '/api/stream/close':
                with GENERATION_SLOT:
                    if streams is not None:
                        streams.sessions.pop(args.get('session'), None)
                return self.respond(b'{}', 'application/json')
            if not next(r for r in status(runs)['robots'] if r['id'] == robot)['generation_ready']:
                return self.respond(json.dumps({'error':'该本体模型尚未训练完成'}).encode(), 'application/json', status_code=409)
            if not GENERATION_SLOT.acquire(blocking=False):
                return self.send_error(429, 'Generation busy')
            try:
                if self.path == '/api/stream':
                    from .streaming import StreamManager
                    if streams is None:
                        streams = StreamManager(runs, assets)
                    motion = streams.request(robot, args.get('session'), args.get('sequence', 0), vx, vy, wz)
                else:
                    from .web_generate import generate
                    motion = generate(robot, vx, vy, runs, assets)
                return self.respond(json.dumps(motion, allow_nan=False).encode(), 'application/json')
            except ValueError as error:
                return self.respond(json.dumps({'error':str(error)}).encode(), 'application/json', status_code=409)
            except Exception:
                traceback.print_exc()
                return self.send_error(500, 'Generation failed')
            finally:
                GENERATION_SLOT.release()

        def do_GET(self):
            if not self.authenticated():
                return
            route = urlparse(self.path).path
            if route == '/api/status':
                return self.respond(json.dumps(status(runs)).encode(), 'application/json')
            if route == '/api/library':
                library = read_json(assets / 'library.json')
                return self.respond(json.dumps(library or {'motions': []}).encode(), 'application/json')
            if route.startswith('/assets/'):
                name = route.removeprefix('/assets/')
                allowed = {f for files in read_json(assets / 'library.json').get('assets', {}).values() for f in files}
                path = safe_file(assets, name) if name in allowed else None
            elif route.startswith('/motions/'):
                # Only explicitly published motion JSON, never run directories or checkpoints.
                name = route.removeprefix('/motions/')
                allowed = {m.get('file') for m in read_json(assets / 'library.json').get('motions', [])}
                path = safe_file(assets, name) if name in allowed else None
            else:
                path = safe_file(web, 'index.html' if route == '/' else route.lstrip('/'))
            if not path:
                return self.send_error(404)
            kind = mimetypes.guess_type(str(path))[0] or 'application/octet-stream'
            compressed = safe_file(assets, str(path.relative_to(assets.resolve()))+'.gz') if path.is_relative_to(assets.resolve()) else None
            if compressed and 'gzip' in self.headers.get('Accept-Encoding', ''):
                return self.respond(compressed.read_bytes(), kind, compressed=True)
            self.respond(path.read_bytes(), kind)

        def respond(self, body, kind, compressed=False, status_code=200):
            self.send_response(status_code)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'private, no-store')
            self.send_header('Vary', 'Accept-Encoding')
            if compressed:
                self.send_header('Content-Encoding', 'gzip')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self'; img-src 'self' data:; connect-src 'self'; object-src 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)
    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--web', type=Path, default=Path('web/dist'))
    p.add_argument('--assets', type=Path, required=True)
    p.add_argument('--runs', type=Path, required=True)
    p.add_argument('--bind', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8790)
    p.add_argument('--auth-file', type=Path, required=True, help='Private JSON username/password file, outside served folders')
    a = p.parse_args()
    if not (a.web / 'index.html').is_file():
        p.error('Build web assets with npm ci && npm run build in web/')
    secret = a.auth_file.resolve(strict=True)
    if secret.is_relative_to(a.web.resolve()) or secret.is_relative_to(a.assets.resolve()):
        p.error('Credentials must be outside served directories')
    if secret.stat().st_mode & 0o077:
        p.error('Credential file must have mode 0600')
    credentials = read_json(secret)
    if any(not isinstance(credentials.get(k), str) or not credentials[k] for k in ('username', 'password')) or ':' in credentials['username']:
        p.error('Invalid credentials')
    server = ThreadingHTTPServer((a.bind, a.port), handler(a.web, a.assets, a.runs, credentials))
    print(f'Ω-Steer web http://{a.bind}:{a.port}', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
