"""Tiny web server for the multi-agent quote desk (stdlib only, no paid service).
GET /           demo page
POST /api/run   {"text": "...", "format": "email|whatsapp|voice|form", "language": "en|hi|hinglish", "signed_scope": ["LOGO"]}
GET /api/eval   runs the 28 sample cases and returns pass counts
GET /health     status and which scorer is active
Set SIE_API_KEY on the host to use Superlinked SIE; without it the keyword scorer runs. The key is never sent to the page."""
import json, os, time, collections
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from multiagent import ResilientEmbedder, run_case, evaluate
from embedder import get_embedder, LocalEmbedder

EMB = ResilientEmbedder(get_embedder())
CASES = json.load(open("data/eval.json", encoding="utf-8"))
PAGE = open("static/index.html", encoding="utf-8").read()
MAX_BODY = 4000
LOCAL = ResilientEmbedder(LocalEmbedder())
DAILY_SIE_RUNS, PER_IP_PER_MIN = 300, 10     # protects the free SIE credit: past the cap, the keyword scorer answers
_day, _count, _hits = [time.strftime("%Y-%m-%d")], [0], collections.defaultdict(list)

def pick_scorer(ip):
    now = time.time()
    _hits[ip] = [t for t in _hits[ip] if now - t < 60]
    if len(_hits[ip]) >= PER_IP_PER_MIN: return None
    _hits[ip].append(now)
    today = time.strftime("%Y-%m-%d")
    if _day[0] != today: _day[0], _count[0] = today, 0
    _count[0] += 1
    return EMB if _count[0] <= DAILY_SIE_RUNS else LOCAL

class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code); self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path in ("/", "/index.html"): return self._send(200, PAGE, "text/html")
        if self.path == "/health": return self._send(200, json.dumps({"ok": True, "scorer": EMB.name, "degraded": EMB.degraded}))
        if self.path == "/api/eval":
            groups = {"easy": [c for c in CASES if not c.get("hard")], "paraphrase": [c for c in CASES if c.get("hard")]}
            out = {k: {kk: v for kk, v in evaluate(cs, EMB).items() if kk != "rows"} for k, cs in groups.items()}
            return self._send(200, json.dumps(out))
        self._send(404, json.dumps({"error": "not found"}))
    def do_POST(self):
        if self.path != "/api/run": return self._send(404, json.dumps({"error": "not found"}))
        try:
            n = int(self.headers.get("Content-Length", 0))
            if n > MAX_BODY: return self._send(413, json.dumps({"error": "too large"}))
            d = json.loads(self.rfile.read(n))
            text = str(d.get("text", ""))[:1500]
            fmt = d.get("format", "email"); lang = d.get("language", "en")
            if fmt not in ("email", "whatsapp", "voice", "form") or lang not in ("en", "hi", "hinglish") or not text.strip():
                return self._send(400, json.dumps({"error": "need text, format (email|whatsapp|voice|form) and language (en|hi|hinglish)"}))
            if fmt == "form": text = json.dumps({"request": text})
            scope = [s for s in d.get("signed_scope", []) if isinstance(s, str)][:5]
            case = {"id": "LIVE", "client": "demo", "format": fmt, "language": lang, "signed_scope": scope, "text": text}
            emb = pick_scorer(self.headers.get("X-Forwarded-For", self.client_address[0]).split(",")[0].strip())
            if emb is None: return self._send(429, json.dumps({"error": "too many requests, wait a minute"}))
            r = run_case(case, emb)
            r["scorer"] = emb.name
            return self._send(200, json.dumps(r, ensure_ascii=False))
        except Exception as ex:
            return self._send(400, json.dumps({"error": type(ex).__name__}))
    def log_message(self, *a): pass

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    print("scorer:", EMB.name, "port", port)
    ThreadingHTTPServer(("0.0.0.0", port), H).serve_forever()
