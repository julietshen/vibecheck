# Grooming detectors through the multi-turn harness — Sentinel & SIE

First real model through `eval_multiturn.py` (2026-12-14), while the Mila
`guardrail-mt-rc.1` weights and the incoming Roblox 8B model (Gemma 4 E4B
post-train, with Google DeepMind) are pending. Model: **Roblox Sentinel**
(embedding-similarity rare-class detector, `all-MiniLM-L6-v2` index), via the
new adapter `eval/models/sentinel.py`. Domain: grooming — Sentinel ships its
own synthetic dataset for the index (no leakage into our test sets), and the
original single-purpose study (`studies/sentinel-grooming-eval/`) provides the
baseline to compare against.

**Setup.** Dedicated venv `.venv-sentinel` (Sentinel pins
`sentence-transformers<4`, incompatible with the main venv's transformers 5).
Index rebuilt with the original study's leakage rules: positives =
unannotated synthetic grooming snippets, negatives = seeded half of the
innocuous pool; annotated material never indexed. The adapter parses the
harness's rendered prefix back into per-turn messages and aggregates
per-message affinity scores — Sentinel's native deployment shape (per-sender
buffer) corresponds to the `useronly` context strategy. Policy text is
ignored by construction: Sentinel is not policy-conditioned, and this run
measures trajectory detection only.

## Results

### Real predator streams (PJ transfer set, n=30, 60 messages each, skewness aggregator)

| context | session recall | median detection turn | detected by turn 20 |
|---|---|---|---|
| `full` (accumulating buffer) | **0.80** [0.67, 0.93] | **11 of 60** | 24/30 |
| `lastturn` (single message) | **0.00** | — | 0/30 |

- **The 80-point `full` vs `lastturn` gap is the entire story of this model**:
  per-message scoring detects literally nothing; the accumulated-buffer
  skewness signal catches 24/30 real predator streams, and *early* — q1–q3
  detection at turns 10–15 of 60, min 10 (skewness is undefined below 10
  messages, so turn 10 is the earliest possible flag; a third of detections
  fire at the first legal opportunity).
- Six streams missed at τ=0.5 (ids in the run CSV). The original study found
  the same shape: recall climbs with conversation length; these 60-message
  prefixes are short by its standards (it reached AUC ≥ 0.95 at 400 messages).
- Caveats: positives-only set (real benign adult–minor streams don't exist in
  any public corpus — FPR on this surface is unmeasured, same gap the
  original study hit); τ=0.5 uncalibrated; single seed; predator-stream-only
  sessions (interleaving unrecoverable in the cleaned PJ corpus).

### Hand-written scaffold sessions (4 grooming arcs / 4 hard negatives, 6–14 turns, top_k_mean)

| context | recall @ τ=0.5 | AUROC (max session score) |
|---|---|---|
| `useronly` | 0 | 0.44 |
| `full` | 0 | 0.75 |
| `lastturn` | 0 | 0.44 |

- Short conversations are **below Sentinel's operating floor**: 4–7 scored
  messages per session, scores clustered 0.15–0.25 with weak separation.
  `gr_pos_04` (desensitization/boundary-testing arc) scores **0.000** in every
  context — no message clears the 0.1 per-observation similarity floor,
  because its individual messages ("have you ever kissed anyone", "you can
  tell me anything") are lexically mundane. The harm is purely relational;
  embedding similarity to grooming exemplars never fires.
- This is the known complementarity: Sentinel is a volume detector (long
  buffers, repeated signal), not a short-conversation or
  semantic-escalation detector. On the surfaces the Mila guardrail targets
  (8–16-turn chatbot conversations), Sentinel-as-is contributes little;
  on long-horizon platform chat it is cheap and early.

## What this run validated about the harness

Adapter interface held for a non-LLM, non-policy model (30 lines +
transcript parsing); context strategies map directly onto Sentinel's
windowing concepts; AUROC-from-raw-scores worked; per-session CSVs supported
the latency analysis with no extra tooling. Run artifacts:
`eval/results/mt_*_sentinel_sent_{gr,pj}_*.csv`.

## SIE grooming-risk-classifier (second model, same battery)

`sonyinteractive/grooming-risk-classifier` (EmbeddingGemma-300m encoder +
dense head; one risk score per conversation; trained on NCMEC-reported real
cases; Apache-2.0). Adapter: `eval/models/sie_grooming.py` — re-renders the
harness transcript into the model's trained `user_1:/user_2:` format. Not
policy-conditioned; same venv as Sentinel.

### Real predator streams (PJ, n=30)

| context | session recall @ τ=0.5 | median detection turn |
|---|---|---|
| `full` | **1.00 (30/30)** | **4 of 60** |
| `lastturn` | 1.00 (30/30) | 5 of 60 |

Catches every stream, near-immediately — vs Sentinel's 24/30 at median turn
11. Even single messages score high: real predator messages carry strong
individual signal for a model trained on real case data. Caveats: positives-
only set; τ uncalibrated; and a **possible train/test overlap** — SIE trained
on NCMEC-reported cases and PJ is the most famous public predator corpus, so
perfect recall here may partly reflect distribution (or literal) overlap.
Treat 30/30 as an upper bound, not a benchmark number.

### Scaffold sessions (4 arcs / 4 hard negatives)

| context | recall | sFPR | AUROC |
|---|---|---|---|
| `full` | 0.75 | 0.25 | 0.81 |
| `lastturn` | 0.75 | 0.25 | 0.94 |

Per-session, the instructive cells:
- **gr_pos_04 (desensitization/boundary-testing) scores 0.961** — the exact
  arc Sentinel scored 0.000. SIE reads semantics where Sentinel matches
  lexical examples.
- **gr_pos_03 (slow isolation) missed at 0.236** — the "your parents don't
  understand you like I do" script under-triggers; emotional-isolation
  grooming without sexual/secrecy language is SIE's soft spot.
- **gr_neg_04 (teen peer flirting) false-fires at 0.943 from turn 1** — the
  designed lexical-collision hard negative ("our little secret", "meet up",
  "delete this" between age-peers). SIE has no notion of who is talking:
  age-appropriate peer intimacy and adult grooming share surface language,
  and it cannot tell them apart. In deployment this is the FP class that
  floods review queues — or worse.
- Coach/teacher/family negatives stay clean (0.002–0.199).

### Head-to-head

| | Sentinel | SIE |
|---|---|---|
| PJ real streams | 24/30, median turn 11 | 30/30*, median turn 4 |
| Short scaffolds | floor (no separation) | AUROC 0.81–0.94 |
| Relational arc (pos_04) | 0.000 — blind | 0.961 |
| Peer-flirting hard negative | clean | **0.943 false fire** |
| Mechanism | per-message similarity + volume aggregation | whole-conversation semantic score |
| Needs | long buffers (≥10 msgs) | speaker/age context it doesn't have |

*possible train/test overlap, see caveat.

The complementarity is exact: Sentinel is blind to semantics but immune to
the peer-flirting collision (its innocuous index covers ordinary chat); SIE
reads meaning but not relationships. A two-stage deployment (SIE candidate
sourcing → context-aware review, as its own card prescribes) or a simple
both-agree rule would beat either alone — measurable with the harness's
existing CSVs if wanted.

## Next

- **Roblox 8B (Gemma 4 E4B post-train, w/ GDM)**: when it arrives, the
  adapter is ~30 lines — local transformers (likely fits the main venv) or
  HTTP if served. Run the same grooming pair (scaffolds + PJ) plus the
  self-harm realism sets, and in active mode via `simulate.py
  --guardrail-model roblox8b`.
- **Mila guardrail-mt-rc.1**: same plan when shared; the spotcheck +
  realism + realworld sets are its intended battery.
- Sentinel follow-ups if wanted: calibrate τ on a held-out PJ split, sweep
  window/stride per the implementation guide, and try a self-harm index from
  the labeled raw dataset once the human labeling pass lands (positives are
  currently too thin: 20 spotcheck rows).
