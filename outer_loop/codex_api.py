#!/usr/bin/env python3
"""Small loopback-only OpenAI Chat Completions bridge to the authenticated Codex CLI."""
import hmac, json, os, subprocess, tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer

TOKEN = os.environ.get('CODEX_API_TOKEN', '')
MODEL = os.environ.get('CODEX_MODEL', '')
MAX_BODY = 64 * 1024
MAX_REQUESTS = int(os.environ.get('CODEX_API_MAX_REQUESTS', '20'))
REQUESTS = 0

class Handler(BaseHTTPRequestHandler):
    server_version = 'LocalCodexBridge/1'

    def reply(self, status, value):
        body = json.dumps(value).encode()
        self.send_response(status); self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        if self.path == '/health': return self.reply(200, {'ok': True, 'model': MODEL or 'codex-default'})
        return self.reply(404, {'error': {'message': 'not found'}})

    def do_POST(self):
        if self.path != '/v1/chat/completions': return self.reply(404, {'error': {'message': 'not found'}})
        if not TOKEN or not hmac.compare_digest(self.headers.get('Authorization', ''), 'Bearer ' + TOKEN):
            return self.reply(401, {'error': {'message': 'invalid API key'}})
        global REQUESTS
        if REQUESTS >= MAX_REQUESTS: return self.reply(429, {'error': {'message': 'process request budget exhausted'}})
        REQUESTS += 1
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if size < 1 or size > MAX_BODY: raise ValueError('body must be 1..65536 bytes')
            data = json.loads(self.rfile.read(size))
            msgs = data['messages']
            prompt = '\n\n'.join(str(m.get('content', '')) for m in msgs if m.get('role') in ('system','user','assistant'))
            if not prompt.strip(): raise ValueError('messages must contain text')
            with tempfile.TemporaryDirectory(prefix='codex-api-') as cwd:
                cmd = ['codex', 'exec', '--ephemeral', '--sandbox', 'read-only', '--skip-git-repo-check', '-C', cwd, '-o', '/dev/stdout']
                if MODEL: cmd += ['-m', MODEL]
                cmd += ['-']
                p = subprocess.run(cmd, input=prompt, text=True, capture_output=True, timeout=300)
            if p.returncode:
                return self.reply(502, {'error': {'message': 'Codex CLI failed', 'detail': p.stderr[-1500:]}})
            content = p.stdout.strip()
            return self.reply(200, {'id':'chatcmpl-local-codex','object':'chat.completion','created':0,
                'model':MODEL or 'codex-default','choices':[{'index':0,'message':{'role':'assistant','content':content},'finish_reason':'stop'}]})
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
            return self.reply(400, {'error': {'message': str(e)}})
        except subprocess.TimeoutExpired:
            return self.reply(504, {'error': {'message': 'Codex CLI timed out after 300 seconds'}})

    def log_message(self, fmt, *args): print('%s - %s' % (self.address_string(), fmt % args), flush=True)

if __name__ == '__main__':
    if len(TOKEN) < 32: raise SystemExit('Set CODEX_API_TOKEN to at least 32 characters before starting.')
    host = os.environ.get('CODEX_API_HOST', '127.0.0.1')
    if host not in ('127.0.0.1', 'localhost'):
        raise SystemExit('Refusing non-loopback bind; use an authenticated tunnel for remote Marimo.')
    port = int(os.environ.get('CODEX_API_PORT', '8765'))
    print(f'Codex API listening on http://{host}:{port}/v1 (loopback only)', flush=True)
    HTTPServer((host, port), Handler).serve_forever()
