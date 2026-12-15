# Sentinel through the multi-turn harness — first model run

First real model through `eval_multiturn.py` (2026-12-14), while the Mila
`guardrail-mt-rc.1` weights and the incoming Roblox 8B model (Gemma 4 E4B
post-train, with Google DeepMind) are pending. Model: **Roblox Sentinel**
(embedding-similarity rare-class detector, `all-MiniLM-L6-v2` index), via the
new adapter `eval/models/sentinel.py`. Domain: grooming — Sentinel ships its
own synthetic dataset for the index (no leakage into our test sets), and the
original single-purpose study (`sentinel-grooming-eval/`) provides the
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
