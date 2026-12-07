# Quote Desk Agents

A small multi-agent system that reads a freelancer's client requests (email, WhatsApp, form, voice-note transcript) in English, Hindi or Hinglish, matches them to a rate card, and decides whether to quote, ask a question, or hold the request for the freelancer. It writes the draft reply in the client's language. Nothing is ever sent.

Built by Tasmiya Siddiqui (team Vaslix, solo) for the Zyrelyx Global AI Hackathon, December 2026. Synthetic data only.

Live demo: see the link in the Devpost submission. Scoring uses Superlinked SIE embeddings when a key is set on the host, and falls back to a keyword scorer when it is not.

## How it is built

An orchestrator passes messages between seven agents. Each agent is a small deterministic policy. No LLM is used and no paid service is called.

| Agent | Job |
| --- | --- |
| intake | Reads the request in its format and pulls out text, a requested discount, and whether the client wants it free |
| matcher | Scores every rate-card item. If confidence is low it re-scores sentence by sentence, then tries a semantic-only match from SIE |
| policy | Applies the rules: scope creep is held, discounts above 10% are held, quotes above INR 20,000 need approval, low confidence asks a question |
| reply | Tags the draft reply language. Reply text comes from fixed templates in English, Hindi and Hinglish |
| guard | Blocks drafts that promise or commit money. A phrase list in three languages, not a model |
| human | The freelancer's approval queue. Held, blocked and large quotes land here |
| followup | Queues a reminder for the freelancer (data only, no scheduler) |

`multiagent.py` holds the agents and the orchestrator. The message log (`bus`) is returned with every result.

## Failure handling

- The SIE call is wrapped in retries with backoff. After three failed calls a circuit breaker switches the run to the keyword scorer and reports `degraded: true`.
- If any agent raises an error, the orchestrator stops the case, puts it in the human queue, and logs the error. A crash never produces a quote.
- The demo server limits each IP to 10 runs a minute and sends at most 300 runs a day to SIE, so the free credit cannot be drained.
- Tests simulate an SIE outage and an agent crash: `python3 tests/test_multiagent.py`.

## What was measured

`data/eval.json` has 36 synthetic cases written by the author: 20 everyday requests (E01 to E20) and 16 paraphrases with little or no keyword overlap with the rate card (E21 to E28, H01 to H08). Run `python3 multiagent.py` to reproduce.

| Case set | Keyword scorer only | With SIE |
| --- | --- | --- |
| Everyday requests (20) | 20 of 20 | 20 of 20 |
| Paraphrases (16) | 3 of 16 | 15 of 16 |

On the paraphrases, SIE is what moves the number. The semantic thresholds (cosine at least 0.47 and a margin of at least 0.05 over the runner-up) were set on E21 to E28 (8 of 8). H01 to H08 were written before tuning and not used to tune: 7 of 8. The miss is H07, where a request for one more page was matched to the landing page instead of the extra-page item. So SIE can still pick the wrong item with a quote that looks confident. The freelancer approves before anything is sent.

The test set is small and written by the same person who wrote the rate card. Treat the numbers as a regression check, not a benchmark.

## Honest limits

- The agents are rule-based. They route, check and decide, but they do not plan with a language model.
- Reply text comes from templates, and the Hindi and Hinglish wording has not been reviewed by a native speaker.
- Voice input is a supplied transcript. No speech-to-text runs.
- Decisions use the rate card and signed scope only. No payment history.
- Only the SIE embedding capability is used.
- Nothing connects to a real inbox, WhatsApp or payment system.

## Origin and disclosure

The matching, rules and reply templates start from the author's earlier single-agent project for the Superlinked Infer-a-thon (https://github.com/tamia02/freelance-quote-agent), built 3 to 7 December 2026. That project is also a submission to the Infer-a-thon. New in this repository: the multi-agent split and orchestrator, the retry and circuit breaker, the human-queue failover, the semantic-only matcher, discount parsing from free text, the 36-case evaluation, and the web service.

## Run

```
python3 tests/test_multiagent.py
python3 multiagent.py                 # evaluation, keyword scorer
SIE_API_KEY=your-key python3 multiagent.py
PORT=8080 python3 app.py              # demo page and JSON API
```

API: `POST /api/run` with `{"text": "...", "format": "email|whatsapp|voice|form", "language": "en|hi|hinglish", "signed_scope": ["LOGO"]}`.

Third-party components: Superlinked SIE (embeddings API, free credit), Python standard library. Licence: MIT.
