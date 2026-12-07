"""Multi-agent quote desk. Six specialist agents talk through a message bus and an
orchestrator routes the messages. No LLM is used: each agent is a deterministic policy,
and the value is in the routing, the failure handling and the human-approval gate.

Agents: intake -> matcher -> policy -> reply -> guard -> followup. Anything that raises,
times out or comes back unsure is routed to `human` (the freelancer's approval queue).
Nothing is ever sent. Synthetic data only."""
import json, time
import agent as A
from embedder import LocalEmbedder, get_embedder

MAX_HOPS = 40
SEM_FLOOR, SEM_MARGIN = 0.47, 0.05

class Msg:
    def __init__(self, sender, to, kind, payload):
        self.sender, self.to, self.kind, self.payload = sender, to, kind, payload
    def log(self):
        return {"from": self.sender, "to": self.to, "kind": self.kind}

class ResilientEmbedder:
    """Wraps an embedder: retry with backoff, then a circuit breaker that drops to the local
    keyword scorer and says so (`degraded`). Used by the matcher agent."""
    def __init__(self, primary, retries=2, breaker=3, sleep=time.sleep):
        self.primary, self.local = primary, LocalEmbedder()
        self.retries, self.breaker, self.fails, self.sleep = retries, breaker, 0, sleep
        self.degraded, self.events = False, []
    @property
    def name(self):
        return self.local.name if self.degraded else self.primary.name
    def semantic(self, text, items):
        """Raw semantic similarities, or None when SIE is unavailable (degraded or local only)."""
        if self.degraded or not hasattr(self.primary, "semantic"):
            return None
        for attempt in range(self.retries + 1):
            try:
                return self.primary.semantic(text, items)
            except Exception as ex:
                self.events.append(f"semantic error attempt {attempt + 1}: {type(ex).__name__}")
                self.sleep(0.5 * (2 ** attempt))
        self.fails += 1
        if self.fails >= self.breaker:
            self.degraded = True
            self.events.append("circuit open: using local keyword scorer for the rest of the run")
        return None
    def score(self, text, item):
        if self.degraded or self.primary is self.local:
            return self.local.score(text, item)
        for attempt in range(self.retries + 1):
            try:
                s = self.primary.score(text, item)
                self.fails = 0
                return s
            except Exception as ex:
                self.events.append(f"embed error attempt {attempt + 1}: {type(ex).__name__}")
                self.sleep(0.5 * (2 ** attempt))
        self.fails += 1
        if self.fails >= self.breaker:
            self.degraded = True
            self.events.append("circuit open: using local keyword scorer for the rest of the run")
        return self.local.score(text, item)

class Intake:
    name = "intake"
    def handle(self, m, st):
        case = st["case"]
        if case["format"] == "voice" and "text" in case:      # transcript supplied inline
            text, extra = case["text"], {}
            import re
            extra["asks_free"] = bool(re.search(r"same price|free|bina paise|मुफ्त", text.lower()))
        else:
            text, extra = A.extract(case)
        st["text"], st["extra"] = text, extra
        return [Msg("intake", "matcher", "request", {"chars": len(text), "asks_free": extra["asks_free"]})]

class Matcher:
    name = "matcher"
    def handle(self, m, st):
        emb = st["emb"]
        cands = A.match(st["text"], emb)
        note = ""
        if (not cands or cands[0][0] < A.RULES["min_match_confidence"]) and not st.get("retried"):
            st["retried"] = True      # ask again sentence by sentence before giving up
            import re
            best = {}
            for p in [p.strip() for p in re.split(r"[.!?\n]|\u0964", st["text"]) if len(p.strip()) > 8]:
                for s, k in A.match(p, emb):
                    best[k] = max(best.get(k, 0), s)
            merged = sorted(((s, k) for k, s in best.items()), reverse=True)[:3]
            if merged and (not cands or merged[0][0] > cands[0][0]):
                cands, note = merged, "sentence-level retry improved the match"
        # paraphrase with no keyword overlap: accept the top semantic match only when it is clearly
        # ahead of the runner-up. Thresholds were set on case set E21-E28 and checked on H01-H08.
        if (not cands or cands[0][0] < A.RULES["min_match_confidence"]) and hasattr(emb, "semantic"):
            sem = emb.semantic(st["text"], A.ITEMS)
            if sem:
                order = sorted(zip(sem, [i["sku"] for i in A.ITEMS]), reverse=True)
                (s1, k1), (s2, _) = order[0], order[1]
                if s1 >= SEM_FLOOR and s1 - s2 >= SEM_MARGIN:
                    cands = [(round(0.6 + min(0.3, s1 - s2), 2), k1)]
                    note = f"semantic-only match: cosine {s1:.2f}, margin {s1 - s2:.2f}"
        st["cands"] = cands
        return [Msg("matcher", "policy", "candidates", {"top": cands[:3], "note": note})]

class Policy:
    name = "policy"
    def handle(self, m, st):
        d = A.apply_rules(st["case"], st["text"], st["extra"], st["cands"])
        st["decision"] = d
        return [Msg("policy", "reply", "decision", {"action": d["action"], "reason": d["reason"]})]

class Reply:
    name = "reply"
    def handle(self, m, st):
        # the reply text is produced by the policy step in the client's language; this agent
        # checks it exists and tags the language
        d = st["decision"]
        d.setdefault("draft_reply", ""); d["reply_language"] = A.reply_lang(st["case"])
        return [Msg("reply", "guard", "draft", {"language": d["reply_language"]})]

class Guard:
    name = "guard"
    def handle(self, m, st):
        d = st["decision"]
        g = A.guard(d["draft_reply"])
        st["guard"] = g
        if not g["ok"]:
            d.update(action="hold", needs_human_approval=True, reason="guard blocked the draft: " + g["reason"])
            return [Msg("guard", "human", "blocked", {"why": g["reason"]})]
        if d["action"] == "hold" or d.get("needs_human_approval"):
            return [Msg("guard", "human", "needs_approval", {"why": d["reason"]})]
        return [Msg("guard", "followup", "cleared", {})]

class Human:
    name = "human"
    def handle(self, m, st):
        st["approval_queue"] = {"for": "freelancer", "item": st["case"]["id"], "draft": st["decision"].get("draft_reply", ""), "why": m.payload.get("why", "")}
        return [Msg("human", "followup", "queued", {})]

class Followup:
    name = "followup"
    def handle(self, m, st):
        a = st["decision"]["action"]
        hours, why = {"ask": (24, "client has not answered the question"),
                      "hold": (4, "freelancer has not decided on the held item"),
                      "quote": (48, "client has not replied to the quote")}[a]
        st["followups"] = [{"case": st["case"]["id"], "due_in_hours": hours, "reminder_for": "freelancer", "text": f"Check {st['case']['id']}: {why}."}]
        return []

AGENTS = {a.name: a for a in (Intake(), Matcher(), Policy(), Reply(), Guard(), Human(), Followup())}

def run_case(case, emb):
    """Orchestrator: routes messages between agents, one hop at a time. A failing agent sends the
    case to the human queue instead of crashing the run."""
    st = {"case": case, "emb": emb}
    bus, queue, hops = [], [Msg("orchestrator", "intake", "start", {})], 0
    while queue and hops < MAX_HOPS:
        m = queue.pop(0); hops += 1
        bus.append(m.log())
        try:
            queue.extend(AGENTS[m.to].handle(m, st))
        except Exception as ex:
            bus.append({"from": m.to, "to": "orchestrator", "kind": "error", "detail": type(ex).__name__})
            st["decision"] = {"action": "hold", "reason": f"agent '{m.to}' failed ({type(ex).__name__}); sent to the freelancer", "needs_human_approval": True, "draft_reply": ""}
            st["approval_queue"] = {"for": "freelancer", "item": case["id"], "draft": "", "why": st["decision"]["reason"]}
            st.setdefault("followups", [{"case": case["id"], "due_in_hours": 4, "reminder_for": "freelancer", "text": f"Check {case['id']}: an agent failed."}])
            st.setdefault("cands", []); st.setdefault("text", ""); st.setdefault("guard", {"ok": False, "reason": "not run"})
            break
    d = st["decision"]
    out = {"case": case["id"], "format": case["format"], "language": case["language"], "extracted_text": st.get("text", ""),
           "candidates": [{"sku": k, "confidence": s} for s, k in st.get("cands", [])]}
    out.update(d)
    out.update(guard=st.get("guard"), sent=False, bus=bus, followups=st.get("followups", []),
               degraded=getattr(emb, "degraded", False))
    if "approval_queue" in st: out["approval_queue"] = st["approval_queue"]
    return out

def evaluate(cases, emb):
    ok, rows = 0, []
    for c in cases:
        r = run_case(c, emb)
        e = c["expect"]
        good = r["action"] == e["action"]
        if good and "sku" in e: good = e["sku"] in r.get("matched", [])
        if good and e.get("reason"): good = e["reason"] in r["reason"].lower()
        if good and e.get("approval") is not None: good = bool(r.get("needs_human_approval")) == e["approval"]
        ok += good
        rows.append({"id": c["id"], "expected": e, "got": {"action": r["action"], "matched": r.get("matched"), "reason": r["reason"]}, "pass": good})
    return {"embedder": getattr(emb, "name", "?"), "passed": ok, "total": len(cases), "rows": rows}

if __name__ == "__main__":
    cases = json.load(open("data/eval.json", encoding="utf-8"))
    res = evaluate(cases, ResilientEmbedder(get_embedder()))
    print(res["embedder"], f'{res["passed"]}/{res["total"]}')
    for r in res["rows"]:
        if not r["pass"]: print("FAIL", r["id"], r["expected"], r["got"])
