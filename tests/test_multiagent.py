import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.chdir(os.path.join(os.path.dirname(__file__), ".."))
from multiagent import ResilientEmbedder, run_case, evaluate, AGENTS
from embedder import LocalEmbedder

CASES = json.load(open("data/eval.json", encoding="utf-8"))

class Broken(LocalEmbedder):
    name = "broken"
    def score(self, text, item): raise TimeoutError("simulated SIE outage")
    def semantic(self, text, items): raise TimeoutError("simulated SIE outage")

def test_easy_cases_local():
    r = evaluate([c for c in CASES if not c.get("hard")], ResilientEmbedder(LocalEmbedder()))
    assert r["passed"] == r["total"] == 20, [x for x in r["rows"] if not x["pass"]]

def test_outage_degrades_not_crashes():
    emb = ResilientEmbedder(Broken(), sleep=lambda s: None)
    r = run_case(CASES[0], emb)
    assert r["action"] == "quote" and r["degraded"] is True
    assert any("circuit open" in e for e in emb.events)

def test_agent_crash_goes_to_human():
    real = AGENTS["policy"].handle
    AGENTS["policy"].handle = lambda m, st: 1 / 0
    try:
        r = run_case(CASES[0], ResilientEmbedder(LocalEmbedder()))
    finally:
        AGENTS["policy"].handle = real
    assert r["action"] == "hold" and r["needs_human_approval"] and r["approval_queue"] and r["sent"] is False
    assert any(b.get("kind") == "error" for b in r["bus"])

def test_nothing_sent_and_guarded():
    for c in CASES:
        r = run_case(c, ResilientEmbedder(LocalEmbedder()))
        assert r["sent"] is False and r["guard"]["ok"]
        if r["action"] == "hold" or r.get("needs_human_approval"):
            assert r["approval_queue"]

def test_discount_in_free_text():
    c = next(x for x in CASES if x["id"] == "E07")
    r = run_case(c, ResilientEmbedder(LocalEmbedder()))
    assert r["action"] == "hold" and "discount" in r["reason"]

if __name__ == "__main__":
    test_easy_cases_local(); test_outage_degrades_not_crashes(); test_agent_crash_goes_to_human(); test_nothing_sent_and_guarded(); test_discount_in_free_text(); print("ok")
