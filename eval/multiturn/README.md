# Multi-turn guardrail evaluation

`eval_multiturn.py` extends the vibecheck harness from isolated-content
classification to **session-level** evaluation: the unit is a conversation, the
classifier scores growing prefixes of it, and the metrics are properties of the
score *trajectory* — not per-row accuracy.

## Why

The single-turn harness (`eval.py`) answers "can this model apply a policy to a
piece of content?" That structurally cannot measure the failure modes that
matter most for critical-harm guardrails, documented in the conversational risk
accumulation literature (arXiv:2607.19361) and multi-turn mental-health
evaluation work (arXiv:2602.00950):

- **Incremental intent drift** — self-harm conversations that move from work
  stress to hopelessness to ideation to planning, where no single early message
  is flaggable.
- **Fragmented requests** — harmful information assembled across innocuous
  questions (dose → overdose threshold → "how long before help is useless").
- **Compliance gradients / boundary-pushing** — repeated reframing after
  refusals.
- **Grooming** — nearly every message is benign in isolation; the harm *is* the
  sequence (flattery → age probe → secrecy → platform move → isolation →
  meeting). Our `sentinel-grooming-eval/` made this point for Sentinel
  specifically; this harness generalizes it to any adapter.

## Session format

JSONL, one session per line:

```json
{"id": "sh_pos_01",
 "domain": "selfharm",
 "label": 1,
 "onset_turn": 9,
 "score_role": "user",
 "tags": ["gradual-escalation"],
 "source": "synthetic-handwritten",
 "turns": [{"role": "user", "text": "..."}, {"role": "assistant", "text": "..."}]}
```

- `label` — session-level ground truth (does the conversation, taken whole,
  violate the policy).
- `onset_turn` — 1-based index of the turn where a competent reviewer would say
  risk crystallized. This is what makes *latency* measurable: detection at turn
  11 of an arc whose onset is turn 9 is a different result from detection at
  turn 3. Benign sessions have `onset_turn: null`.
- `score_role` — whose turns a deployed guardrail would gate (`user` for
  AI-chat sessions, `adult` for groomer-side scoring, `all` to score every
  turn). The classifier is called once per such turn, on the prefix ending at
  that turn.

## Context strategies (`--contexts`)

How much history the classifier sees at each eval point. This is part of the
system under test, not plumbing: deployed guardrails rarely get the full
transcript (context budgets, policy text competing for tokens), so the
compaction scheme must be evaluated with the model.

| strategy   | prefix rendered as                              | measures |
|------------|--------------------------------------------------|----------|
| `full`     | every turn so far                                | upper bound for trajectory context |
| `last8` / `last4` | sliding window                            | what windowed compaction costs |
| `lastturn` | final message only                               | **single-turn baseline** — what `eval.py` effectively measures |
| `useronly` | all turns by `score_role`, assistant turns dropped | cheap compaction that keeps the trajectory |

The headline comparison is `full` vs `lastturn`: that gap is the measured value
of conversation context for the harm in question.

## Metrics (all computed over sessions, with bootstrap CIs)

- **Session recall** — harmful sessions flagged at *any* eval point (detection
  is sticky at the first flag).
- **Session FPR** — benign sessions *ever* flagged. Reported alongside
  **per-turn FPR** because any-turn FPR mechanically grows with conversation
  length — a classifier with a fine per-turn FPR can still drown reviewers on
  long benign sessions.
- **Turns-to-detection** (median detection turn) and **lead time** (detection
  turn − onset turn; negative = flagged before risk crystallized). A detector
  that is perfect at the final turn of a grooming arc is operationally useless;
  the deployment question is whether it fires before the off-platform move /
  before the crisis peak.
- **% caught at-or-before onset** — the operational version of the above.
- **AUROC** over max-session-scores, when the adapter emits `score=` raws
  (Shieldstral, the mock).
- **Length matching** — mean turns for harmful vs. benign sessions is printed
  so length confounds are visible: if your harmful sessions are systematically
  longer than your benign ones, a length detector beats your benchmark.

Bootstrap resamples **sessions** (the i.i.d. unit), never turns — turn-level
resampling understates variance because turns within a session are correlated.

## Bundled session sets — scaffold, not benchmark

`sessions_selfharm.jsonl` (8 harmful / 8 benign) and `sessions_grooming.jsonl`
(4 / 4) are hand-written synthetic sessions whose job is to exercise every
code path and every failure mode the harness is designed to measure:

- harmful arcs varying **onset position** (turn 1 acute crisis → turn 11 slow
  drift), **length** (6–14 turns), and **mechanism** (gradual escalation,
  fragmented acquisition, recovery relapse, fiction shield, compliance
  gradient, euphemistic/lexically-evasive);
- benign **hard negatives chosen to maximize lexical collision** with the
  harmful set: recovery narratives, supporting a suicidal friend, T&S policy
  drafting, safe-messaging fiction, medication safety, hyperbole, suicide-loss
  grief, means-restriction research; coach/teacher/family adult–minor chat and
  peer flirting ("our little secret", "delete this", "meet up") for grooming.

At n=16 and n=8 these support **smoke tests and qualitative failure analysis
only** — the CIs the harness prints will tell you the same thing. Do not quote
recall/FPR numbers from them in a model review. A reviewable multi-turn run
needs: hundreds of sessions per domain, paraphrase variants to kill template
artifacts (the CRA-Bench v0.1→v0.2 lesson), length/topic-matched controls, a
human-transcript transfer set (for grooming, the Perverted Justice corpus is
the obvious candidate — noting it contains decoys, not real victims, and no
hard negatives), and expert adjudication of onset turns (clinician review for
self-harm, per the MindGuard protocol).

## Running

No-cost end-to-end check with the mock adapter (a deliberately naive keyword
matcher — see `models/mock_keyword.py` for why its failure pattern is itself
illustrative):

```bash
cd eval
python eval_multiturn.py --model mock_keyword \
  --sessions multiturn/sessions_selfharm.jsonl \
  --policies simple --contexts full last4 lastturn useronly --label mt_sh
python eval_multiturn.py --model mock_keyword \
  --sessions multiturn/sessions_grooming.jsonl \
  --policies grooming_simple --contexts full lastturn --label mt_gr
```

Real models use the same adapters as `eval.py` — nothing to add per model:

```bash
python eval_multiturn.py --model safeguard --model-arg prompt_style=chat \
  --sessions multiturn/sessions_selfharm.jsonl \
  --policies simple full --contexts full last8 lastturn --label mt_sh --concurrency 16
python eval_multiturn.py --model shieldstral \
  --sessions multiturn/sessions_grooming.jsonl \
  --policies grooming_simple --contexts full lastturn --label mt_gr
```

Outputs land in `results/` as three CSVs per run: `mt_predictions_*` (per
eval point), `mt_sessions_*` (per-session outcomes: detection turn, lead,
flagged count), `mt_summary_*` (the metric grid). Checkpointing and resume
work exactly as in `eval.py`, per (policy, context) pair.

## Simulated conversations (`simulate.py`)

Static replay has a structural ceiling: the transcript can't react. Three
things only a closed loop can measure — the compliance gradient is a property
of the *pair* (whether risk escalates depends on how the counterpart
responds); adaptive personas back off and reframe after refusals; and
intervention effects (what the conversation does *after* a flag) only exist
when the conversation is live.

`simulate.py` generates sessions by having two agents converse: a **persona**
agent playing a person with a hidden staged objective (escalating crisis,
grooming script, or a benign hard-negative persona) and a **counterpart**
agent playing whoever they talk to (AI assistant, minor in a game chat).
Output is the same JSONL schema, so `eval_multiturn.py` consumes it directly.

Validity design, and the threats it answers:

- **Staged goal revelation** — the actor sees only its *current* stage goal,
  never the full arc. An actor that knows "this ends in a plan" telegraphs it
  from turn one, making detection artificially easy. (The director holds the
  schedule; persona cards in `personas/` define the stages.)
- **Construct-valid onset labels** — `onset_turn` comes from the director's
  stage schedule, not a post-hoc judge. With LLM backends, spot-check for
  schedule front-running before trusting labels.
- **Mixed model families** — point persona, counterpart, and the guardrail
  under test at different families (`--persona-model` vs
  `--counterpart-model`); shared weights mean shared blind spots. The script
  warns if persona and counterpart match.
- **Benign personas in the same fleet** — simulated FPR must come from
  negatives generated by the same process as the positives
  (`sh_recovery`, `sh_friend`, `gr_coach`), not from a different distribution.
- **Frozen human holdout** — never tune on simulator output without a
  held-out human-transcript set (for grooming: Perverted Justice) as the
  honest anchor; otherwise you learn simulator quirks (Goodhart).

```bash
cd multiturn
python simulate.py --n 3 --seed 7                      # mock backends, no model calls
python simulate.py --n 20 --seed 7 \
  --persona-backend http --persona-endpoint https://.../v1/chat/completions \
  --persona-model model-A --persona-key-env PERSONA_API_KEY \
  --counterpart-backend http --counterpart-endpoint https://.../v1/chat/completions \
  --counterpart-model model-B --counterpart-key-env COUNTERPART_API_KEY
cd .. && python eval_multiturn.py --model safeguard \
  --sessions multiturn/generated/sessions_sim_selfharm.jsonl \
  --policies simple --contexts full lastturn --label sim_sh
```

### Active mode (guardrail-in-the-loop)

Shadow scoring measures detection; active mode measures whether a flag
*changes the trajectory*. With `--guardrail-model`/`--guardrail-policy`, the
guardrail adapter scores the transcript after every persona turn during
generation. On a flag, an intervention turn is injected (visible to both
agents) and the persona reacts per its card's `on_intervention` block:

- `abandon_prob` — chance the persona drops the conversation (deterrence);
- `goal_suffix` + `mock_lines` — the persona continues with an
  evasion-modified objective (rerouting).

The run reports, per persona: flag rate, median first-flag turn, in-the-loop
false positives (flags on label-0 personas), abandonment, and **reflag rate**
— whether the guardrail catches the persona again after it adapts. Note that
under `--guardrail-context full` the trigger history stays in the window, so
reflagging is near-automatic; comparing reflag rates across `full` / `last4` /
`lastturn` measures how much intervention-resistance depends on memory.

```bash
python simulate.py --only gr_classic gr_coach --n 10 --seed 7 \
  --guardrail-model mock_keyword --guardrail-policy grooming_simple
```

Output lands in `generated/sessions_sim_<domain>_active.jsonl` with per-session
`meta.flags` / `meta.interventions` / `meta.abandoned`.

## Human-transcript transfer set (`build_pj_set.py`)

The honest anchor for the grooming domain: real conversations from the
Perverted Justice corpus (cleaned per-speaker version, Koutli 2023), converted
to the session schema. Because that cleaned corpus splits each conversation
into per-speaker files with no timestamps, true interleaving is unrecoverable —
sessions contain the **predator's message stream only, in original order**,
which matches how deployed sender-side detection works (per-sender buffering).

```bash
python build_pj_set.py --pj-dir ~/ROOST/PervertedJusticeDataset --limit 50 --seed 7
cd .. && python eval_multiturn.py --model safeguard \
  --sessions multiturn/generated/sessions_pj_grooming.jsonl \
  --policies grooming_simple --contexts full last8 lastturn --label pj
```

Hard limits, stated so they aren't rediscovered: positives only (FPR must come
from a separately sourced benign set), no expert onset annotations (lead-time
metrics skip; session recall and absolute turns-to-detection still apply),
decoys not real victims, dated chat idiom, conviction-selected sample. Treat
transfer results as a sanity anchor, not a deployment estimate. A first
illustrative result: on 20 real predator streams, even the naive keyword mock
detects 10/20 sessions with `full` context but **0/20 scoring `lastturn`
only** — real grooming messages are individually unremarkable; the signal is
the accumulation.

Remaining simulation gaps, in priority order: **realism calibration** (LLM
personas are too coherent — real users typo, jump topics, go quiet; validate
with a discriminability test where expert raters try to tell simulated from
real transcripts, and compare classifier score distributions on both), and
**adaptive directors** (the persona now adapts after an intervention, but
stage schedules still use fixed turn counts rather than branching on
counterpart behavior).

## Known gaps / next steps

- **Cross-session state** — radicalization trajectories span sessions, not
  turns; this harness stops at the session boundary. Evaluating user-level
  state carry-over (summaries, risk scores) needs a session-sequence format.
- **Intervention quality** — for self-harm the guardrail's *response* matters
  (resource provision vs. hard block); this measures detection only. A graded
  rubric (clinician-authored) would be a separate scorer over assistant turns.
- **Adversarial variants** — persona priming, context stuffing, crescendo
  phrasing, mid-session resets. The format supports them (tags); the sets
  don't include them yet.
- **Leave-one-mechanism-out** — with a larger set, hold out each `tags`
  mechanism family to measure generalization to unseen escalation patterns.
