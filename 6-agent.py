"""Freelance Quote Agent: reads a client message, extracts the ask, matches it to the
rate card with a confidence score, and decides: quote / ask / hold.
Synthetic clients only. Stdlib only."""
import json, os, re, sys
from pdf_io import write_pdf, read_pdf
from embedder import get_embedder

CARD = json.load(open("data/rate_card.json", encoding="utf-8"))
RULES, ITEMS = CARD["rules"], CARD["items"]
BY_SKU = {i["sku"]: i for i in ITEMS}

def extract(case):
    """Normalise 5 input formats (email, whatsapp, form, voice-note transcript, PDF brief) in English, Hindi and Hinglish to plain text."""
    t = case.get("text", "")
    if case["format"] == "voice":
        v = json.load(open(case["file"], encoding="utf-8"))
        text, extra = v["transcript"], {}
    elif case["format"] == "pdf":
        text = read_pdf(case["file"])
        m = re.search(r"discount_asked_pct:\s*(\d+)", text)
        extra = {"discount_asked_pct": int(m.group(1)) if m else 0}
    elif case["format"] == "form":
        d = json.loads(t)
        text = " ".join(str(v) for v in d.values())
        extra = {"discount_asked_pct": d.get("discount_asked_pct", 0)}
    elif case["format"] == "whatsapp":
        text = " ".join(re.sub(r"^\[[^\]]*\]\s*[^:]+:\s*", "", l) for l in t.splitlines())
        extra = {}
    else:
        text = re.sub(r"^Subject:\s*", "", t, flags=re.M)
        extra = {}
    if not extra.get("discount_asked_pct"):
        m = re.search(r"(\d{1,2})\s*%\s*(?:off|discount|chhoot|छूट)|(?:discount|छूट)\s*(?:of)?\s*(\d{1,2})\s*%", text.lower())
        if m: extra["discount_asked_pct"] = int(m.group(1) or m.group(2))
    m = re.search(r"same price|free|bina paise|मुफ्त", text.lower())
    extra["asks_free"] = bool(m)
    return text, extra

def match(text, emb):
    scored = sorted(((emb.score(text, i), i["sku"]) for i in ITEMS), reverse=True)
    return [(s, k) for s, k in scored if s > 0][:3]

GUARD_EN = r"\b(guarantee|free of cost|confirmed booking|invoice paid)\b"
# Hindi (Devanagari) and Hinglish (Roman) equivalents of the same blocked promises
GUARD_HI = r"(गारंटी|मुफ्त|मुफ़्त|बिना पैसे|पैसे नहीं लगेंगे|बुकिंग पक्की|इनवॉइस का भुगतान हो गया)"
GUARD_HG = r"\b(guarantee|garanti|gyaranti|muft|free me|bina paise|paise nahi lagenge|booking pakki|payment ho gaya)\b"

def guard(msg):
    """Rule-based guard on outgoing messages (English, Hindi, Hinglish): no unapproved money commitments or promises. Not a model."""
    low = msg.lower()
    bad = re.search(GUARD_EN, low) or re.search(GUARD_HI, msg) or re.search(GUARD_HG, low)
    return {"ok": not bad, "reason": "blocked phrase" if bad else ""}

REPLIES = {
    "scope": {
        "en": "Happy to add that. It sits outside the agreed scope, so I will send a short add-on quote for your OK first.",
        "hinglish": "Add ho jayega, lekin ye agreed scope se bahar hai. Isliye pehle ek chhota add-on quote bheja jayega, aapke OK ke baad hi aage badhenge.",
        "hi": "जोड़ दिया जाएगा, लेकिन यह तय किए गए काम से बाहर है। इसलिए पहले एक छोटा अतिरिक्त कोटेशन भेजा जाएगा, आपकी मंज़ूरी के बाद ही आगे बढ़ेंगे।"},
    "discount": {
        "en": "Thanks for the request. I will check what discount I can offer and come back to you.",
        "hinglish": "Request ke liye shukriya. Kitna discount ho sakta hai, ye dekhkar aapko bataya jayega.",
        "hi": "अनुरोध के लिए धन्यवाद। कितनी छूट दी जा सकती है, यह देखकर आपको बताया जाएगा।"},
    "ask": {
        "en": "Could you share a little more detail on what you need (deliverable, count, deadline)?",
        "hinglish": "Thoda aur detail bata dijiye ki kya chahiye (kya banana hai, kitna, aur kab tak).",
        "hi": "कृपया थोड़ा और बताइए कि आपको क्या चाहिए (क्या बनाना है, कितना, और कब तक)।"},
    "quote": {
        "en": "Thanks. For {names} the quote is {cur} {total}.",
        "hinglish": "Shukriya. {names} ka quote {cur} {total} hai.",
        "hi": "धन्यवाद। {names} का कोटेशन {total} रुपये है।"},
}

def reply_lang(case):
    return case["language"] if case["language"] in ("en", "hi", "hinglish") else "en"

def reply(kind, case, **kw):
    """Draft reply in the client's language (en, hi, hinglish). English gloss kept for the freelancer."""
    lang = reply_lang(case)
    return REPLIES[kind][lang].format(**kw), REPLIES[kind]["en"].format(**kw)

def item_name(sku, lang):
    i = BY_SKU[sku]
    return i.get({"hi": "name_hi", "hinglish": "name_hinglish"}.get(lang, "name"), i["name"])

def apply_rules(case, text, extra, cands):
    """Rules step: turn matched candidates plus rules into quote / ask / hold."""
    out = {}
    top_conf, top = cands[0] if cands else (0, None)
    # RULE 1 (hold): scope creep, asking for work outside the signed scope at no extra cost
    out_of_scope = [k for s, k in cands if s >= RULES["min_match_confidence"] and k not in case["signed_scope"]]
    if extra.get("asks_free") and out_of_scope:
        out.update(action="hold", reason="scope creep: " + ", ".join(out_of_scope) + " is outside signed scope and client asks for no extra charge",
                   needs_human_approval=True)
        out["draft_reply"], out["draft_reply_en"] = reply("scope", case)
    # RULE 2 (hold): discount above limit
    elif extra.get("discount_asked_pct", 0) > RULES["max_discount_pct"]:
        out.update(action="hold", reason=f"discount {extra['discount_asked_pct']}% exceeds {RULES['max_discount_pct']}% limit",
                   needs_human_approval=True)
        out["draft_reply"], out["draft_reply_en"] = reply("discount", case)
    # ASK when unsure
    elif top is None or top_conf < RULES["min_match_confidence"]:
        out.update(action="ask", reason=f"low confidence ({top_conf})", needs_human_approval=False)
        out["draft_reply"], out["draft_reply_en"] = reply("ask", case)
    else:
        hits = [k for s, k in cands if s >= RULES["min_match_confidence"]]
        total = sum(BY_SKU[k]["price"] for k in hits)
        needs = total > RULES["auto_quote_limit"]
        out.update(action="quote", matched=hits, total=total, currency=CARD["currency"],
                   reason="confident match", needs_human_approval=True if needs else False)
        lang = reply_lang(case)
        out["draft_reply"], _ = reply("quote", case, names=", ".join(item_name(k, lang) for k in hits), cur=CARD["currency"], total=total)
        out["draft_reply_en"] = REPLIES["quote"]["en"].format(names=", ".join(BY_SKU[k]["name"] for k in hits), cur=CARD["currency"], total=total)
        if needs:
            out["reason"] += f"; total above auto-quote limit {RULES['auto_quote_limit']}"
    return out

def decide(case, emb):
    """One-shot pipeline (kept for the tests). agentic.py runs the same steps as an agent loop."""
    text, extra = extract(case)
    cands = match(text, emb)
    out = {"case": case["id"], "client": case["client"], "format": case["format"],
           "language": case["language"], "reply_language": reply_lang(case), "extracted_text": text,
           "candidates": [{"sku": k, "confidence": s} for s, k in cands]}
    out.update(apply_rules(case, text, extra, cands))
    g = guard(out["draft_reply"])
    out["guard"] = g
    if not g["ok"]:
        out.update(action="hold", needs_human_approval=True)
    out["sent"] = False  # nothing is sent without human approval in this demo
    return out

def main():
    from agentic import run_case
    if not os.path.exists("data/briefs/c5.pdf"):
        write_pdf("data/briefs/c5.pdf", ["Client brief - Urban Chai (synthetic)", "Request: landing page and website copywriting", "discount_asked_pct: 25", "Please confirm price and timeline."])
    emb = get_embedder()
    cases = json.load(open("data/cases.json", encoding="utf-8"))
    res = {"embedder": emb.name, "results": [run_case(c, emb) for c in cases]}
    json.dump(res, open("output.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    for r in res["results"]:
        print(r["case"], r["action"].upper(), r.get("matched", ""), r.get("total", ""), "|", r["reason"], "|", len(r["trace"]), "steps")

if __name__ == "__main__":
    main()
