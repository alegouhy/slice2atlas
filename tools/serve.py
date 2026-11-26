#!/usr/bin/env python3
import hashlib, http.server, json, os, sys, threading, urllib.parse

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
SAVE_DIR = os.path.join(ROOT, 'annotations')
LOCK = threading.Lock()


class H(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header('Cache-Control', 'no-cache')
        super().end_headers()

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        rel = urllib.parse.parse_qs(u.query).get('path', [''])[0]
        dst = os.path.abspath(os.path.join(ROOT, rel))
        if u.path != '/save' or os.path.dirname(dst) != SAVE_DIR or not dst.endswith('.json'):
            return self.send_error(403)
        data = self.rfile.read(int(self.headers.get('Content-Length', 0)))
        try:
            json.loads(data)
        except ValueError:
            return self.send_error(400)
        # X-Base: sha256 of the version the client last loaded/saved ('none' = no file); refuse if it changed since
        with LOCK:
            cur = open(dst, 'rb').read() if os.path.exists(dst) else None
            have = hashlib.sha256(cur).hexdigest() if cur is not None else 'none'
            if self.headers.get('X-Base', have) != have:
                self.send_response(409)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(cur or b'null')
                return
            os.makedirs(SAVE_DIR, exist_ok=True)
            with open(dst + '.tmp', 'wb') as f:
                f.write(data)
            os.replace(dst + '.tmp', dst)
        self.send_response(204)
        self.end_headers()


os.chdir(ROOT)
port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
print(f'http://localhost:{port}')
http.server.ThreadingHTTPServer(('127.0.0.1', port), H).serve_forever()
