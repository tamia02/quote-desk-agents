"""Swappable similarity layer.
Default: local keyword overlap (no network).
With SIE_API_KEY set, `SIEEmbedder` is used (Superlinked Inference Engine).
"""
import json, math, os, re, urllib.parse, urllib.request
URL = "https://api.superlinked.com/v1/encode/"
MODEL = "Snowflake/snowflake-arctic-embed-l-v2.0"

def tokens(s):
    return set(re.findall(r"[\w\u0900-\u097F]+", s.lower()))

class LocalEmbedder:
    name = "local-keyword"
    def score(self, text, item):
        t = text.lower()
        best = 0.0
        for kw in item["keywords"]:
            if kw.lower() in t:
                best = max(best, 0.55 + 0.45 * min(1.0, len(kw) / 14))
            else:
                a, b = tokens(kw), tokens(t)
                if a:
                    best = max(best, 0.5 * len(a & b) / len(a))
        return round(min(best, 1.0), 2)

class SIEEmbedder(LocalEmbedder):
    """Hybrid scorer. Dense embeddings come from Superlinked SIE Serverless
    (POST /v1/encode/<model>, multilingual model, so Hindi and Hinglish work).
    Final score = 0.6 * keyword score + 0.4 * rescaled cosine similarity."""
    name = "sie:" + MODEL
    def __init__(self, key):
        self.key, self.cache = key, {}
    def _encode(self, texts):
        need = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if need:
            req = urllib.request.Request(
                URL + urllib.parse.quote(MODEL, safe=""),
                data=json.dumps({"items": [{"text": t} for t in need],
                                 "params": {"output_types": ["dense"]}}).encode(),
                headers={"Authorization": "Bearer " + self.key, "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                for t, it in zip(need, json.load(r)["items"]):
                    self.cache[t] = it["dense"]["values"]
        return [self.cache[t] for t in texts]
    def score(self, text, item):
        local = super().score(text, item)
        doc = item["name"] + ": " + ", ".join(item["keywords"])
        a, b = self._encode([text, doc])
        cos = sum(x * y for x, y in zip(a, b)) / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
        sem = max(0.0, min(1.0, (cos - 0.30) / 0.30))
        return round(0.6 * local + 0.4 * sem, 2)

def _semantic(self, text, items):
    """Raw cosine similarity of the message to each rate-card item (SIE dense embeddings)."""
    out = []
    for it in items:
        doc = it["name"] + ": " + ", ".join(it["keywords"])
        a, b = self._encode([text, doc])
        out.append(sum(x * y for x, y in zip(a, b)) / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b)))
    return out
SIEEmbedder.semantic = _semantic

def get_embedder():
    key = os.environ.get("SIE_API_KEY")
    if key:
        try:
            e = SIEEmbedder(key)
            e._encode(["ping"])
            return e
        except Exception as ex:  # no network or bad key: fall back, say so
            print("SIE unavailable, using local scorer:", ex)
    return LocalEmbedder()
