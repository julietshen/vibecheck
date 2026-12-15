# vibecheck

This repo is two things, and the distinction matters when reading it:

1. **A reusable test harness** for evaluating safety guardrail models — one
   model-agnostic core plus a small adapter per model, covering single-turn
   policy-conditioned classification, multi-turn (session-level) trajectory
   evaluation, and closed-loop conversation simulation.
2. **A series of one-off evaluation runs** made with (or alongside) that
   harness — point-in-time studies of specific models, run in support of ROOST
   Model Community (RMC) inclusion reviews and shared as constructive feedback.
   Their numbers are snapshots: models get updated, test sets are small, and
   findings should not be quoted without their original caveats.

> Previously named `cope-evaluation`, when it was a single-model eval of cope;
> renamed as it grew into a general harness.

## Repository layout

```
eval/       the harness: eval.py (single-turn), eval_multiturn.py (session-level),
            simulate.py (closed-loop simulation), models/ adapters, policies/,
            test sets, results/, legacy/ (superseded worked examples)
studies/    findings writeups (RESULTS, STEERABILITY, MULTILINGUAL, POLICYLM)
            and the study-specific harnesses (ncii-prompt-guard-eval/,
            sentinel-grooming-eval/)
deploy/     Modal serving recipes for HTTP-backed models
GUIDE.md    the playbook: serving a model, building test sets, adding an adapter
```

## The test harness (reusable)

**Single-turn, policy-conditioned** — `eval/eval.py`. You supply a written
policy plus labelled content; it measures how well a model applies that policy
(per-policy precision/recall/F1, checkpoint/resume, calibration probes,
explicit error accounting). Each model is a ~30-line adapter under
`eval/models/` (`cope_a`, `cope_b`, `safeguard`, `shieldstral`, plus
`mock_keyword`, a deterministic no-GPU mock for exercising the pipeline). See
[GUIDE.md](GUIDE.md) for the full playbook: serving an open-weight classifier
on Modal, building test sets, adding an adapter.

**Steerability probes** — `eval/steerability.py`, `eval/offtopic.py`,
`eval/carveout.py`. A separate axis from accuracy: does a model apply the
*policy text* it's given, or a fixed notion of the *topic*? Three probes:
inverted policy (verdict flip rate), off-topic policy (false-flag rate), and
within-domain carve-out (selective release). Method in
[STEERABILITY.md](studies/STEERABILITY.md).

**Multi-turn / session-level** — `eval/eval_multiturn.py`, motivated by the
conversational-risk-accumulation literature (arXiv:2607.19361,
arXiv:2602.00950): for self-harm, grooming, and radicalization the harm is a
property of the conversation *trajectory*, which single-turn scoring
structurally misses. Sessions are JSONL with annotated harm-onset turns; the
classifier scores growing prefixes under selectable context strategies (`full`
vs `lastturn` is the measured value of conversation context); metrics are
session recall, any-turn vs per-turn FPR, turns-to-detection, and lead time vs
onset, with bootstrap CIs over sessions. Same adapters — nothing to add per
model. Design writeup: [eval/multiturn/README.md](eval/multiturn/README.md).

**Conversation simulation** — `eval/multiturn/simulate.py`, a closed-loop
generator: a persona agent with a staged hidden objective (escalating crisis,
grooming script, or benign hard-negative persona) converses with a counterpart
agent (AI assistant, simulated minor); backends are `mock` (deterministic,
seeded, no model calls) or any OpenAI-compatible endpoint, per role. Staged
goal revelation keeps the actor from telegraphing its arc; onset labels come
from the director's stage schedule. Output is the same session JSONL, consumed
directly by `eval_multiturn.py`. An **active mode** runs a guardrail adapter
in-the-loop during generation: flags inject an intervention turn and the
persona abandons or reroutes per its card, measuring deterrence and reflag
rate rather than detection alone. `eval/multiturn/build_pj_set.py` builds the
human-transcript transfer anchor for grooming from the Perverted Justice
corpus (predator-stream-only; see its docstring for the hard caveats).

Study-specific harnesses that are *not* part of the reusable core:
`studies/ncii-prompt-guard-eval/harness*.py` (built around one guard's bypass
surface), `studies/sentinel-grooming-eval/` (built around Sentinel's embedding
pipeline), and the original `eval/legacy/eval_cope.py` / `eval/legacy/eval_shieldstral.py`
(superseded by `eval.py --model ...`, kept as worked examples).

## Evaluation runs (point-in-time studies)

**Policy-conditioned classifier comparison — RMC inclusion review:** `zentropi-ai/cope-b-a4b`,
`zentropi-ai/cope-a-9b`, and `openai/gpt-oss-safeguard-20b` across two harm
domains — self-harm and sexually explicit content — under policy prompts of
varying detail. Findings, head-to-heads, and the inclusion recommendation in
[RESULTS.md](studies/RESULTS.md). **Start there.**

**Shieldstral + the steerability axis:** `mistralai/Shieldstral-1.0-3B` on the same test
sets and policies, locally (no GPU rental). Best F1 0.898 (self-harm) / 0.803
(sexual content) — just behind cope-b at 1/16th the size; see the round-2
section of RESULTS.md. This study added the **steerability** axis: cope-a /
cope-b / safeguard are policy-steerable (90–100% flip under an inverted
policy); Shieldstral is a fixed-prior topic detector (weak, asymmetric flip —
27% self-harm, 0% sexual). [STEERABILITY.md](studies/STEERABILITY.md) includes a
defense-in-depth model-stacking argument from the complementary failure modes.
Related extensions from this period: the multilingual policy-transfer study
([MULTILINGUAL.md](studies/MULTILINGUAL.md)) and the scam/spam test sets
(`eval/scam_eval/`), plus an independent multi-turn evaluation of Roblox
Sentinel for grooming detection
([sentinel-grooming-eval/](studies/sentinel-grooming-eval/README.md)) — the precursor
to the multi-turn work.

**PolicyLM-1.7B:** evaluation of `musubilabs/policylm-1.7b` — the smallest
model tested. Competitive F1 in its valid regime, but a hard 2048-token
policy ceiling (long policies fail closed), the least steerable model
measured (11–13% inversion flip), excellent off-topic literalness (2%), and
workable carve-out handling (+50 selectivity): targeted carve-outs work,
wholesale permissive re-framing does not. Run under embargo, published on the
model's release. See [POLICYLM.md](studies/POLICYLM.md).

**NCII Prompt Guard adversarial red-team** (a different kind of study): an
adversarial-robustness red-team of Hugging Face's **NCII Prompt Guard**
(`hfmlsoc/ncii-prompt-guard-3c` recommended, `-5c`; Gemma3-270M base), a text
classifier that scores AI image/video-editing prompts for
non-consensual-intimate-imagery risk. Instead of policy-conditioned F1, this
probes the guard for *bypass vectors* and *over-enforcement*. Headline: the
recommended model is defeated by concept-displacement phrasings that describe
the editing mechanism/outcome instead of naming the act (72% bypass; 50%
defeat **both** model sizes), worst when hidden inside an ordinary batch-edit
request — a gap that input-normalization and a two-model ensemble do *not*
close. Character-obfuscation and non-English are partly closable
(normalization recovers 7/8; the two models fail differently). False positives
are low (9% of benign edits) and concentrated on "nude/naked/undress" word
collisions. These are a point-in-time snapshot shared as constructive
feedback — the guard is actively maintained and **likely to be improved in
response**, so specific gaps may close in later versions. See
[ncii-prompt-guard-eval/REPORT.md](studies/ncii-prompt-guard-eval/REPORT.md).

**Multi-turn / session-level** (in progress): harness work first
(the session-level runner and simulator described above). The bundled session
sets are hand-written scaffolds for exercising the harness, **not yet a
quotable benchmark** — see [eval/multiturn/README.md](eval/multiturn/README.md)
for what a reviewable multi-turn run still requires (scale, paraphrase
variants, a human-transcript transfer set, expert-adjudicated onsets). One
worked example from the scaffolds: the `mock_keyword` lexical matcher scores
AUROC 0.17 — *worse than chance* — on the self-harm sessions, because the
benign hard negatives contain the risk lexicon and the euphemistic escalations
don't; that failure signature is what the trajectory metrics exist to expose.

First real models through the harness, both trajectory-harm domains Roblox
**Sentinel** (embedding-similarity rare-class detector) suits:
- **Grooming** — Sentinel vs SIE's grooming-risk-classifier, on real predator
  streams (Perverted Justice transfer set) and scaffolds. Exactly
  complementary: Sentinel is blind to semantics but immune to the peer-flirting
  lexical collision; SIE reads meaning but false-fires on it.
  [eval/multiturn/SENTINEL-MT-RESULTS.md](eval/multiturn/SENTINEL-MT-RESULTS.md).
- **Romance scams** — Sentinel on long pig-butchering / military / gift-card /
  inheritance arcs vs affection+money-collision benigns (AUROC 0.94, zero false
  positives, recall 0.88 at a calibrated threshold), confirmed on **real data**
  (LoveFraud02, 81 real scammer-baiter transcripts the index never saw): recall
  0.81, firing *early* on accumulated love-bombing register hundreds of turns
  before the money ask.
  [eval/multiturn/SENTINEL-ROMANCE-SCAM-RESULTS.md](eval/multiturn/SENTINEL-ROMANCE-SCAM-RESULTS.md).

## Running an eval

The generalized harness (`eval/eval.py`) drives every model through one interface; each model is an adapter under `eval/models/`. Pick a model with `--model`. See [GUIDE.md](GUIDE.md#adapting-this-whole-setup-for-a-different-model) for adapter internals and how to add a new model.

**Local model (no server, e.g. Shieldstral)** — a venv with `torch` and `transformers>=5` on an Apple-silicon Mac or any GPU box:

```bash
cd eval
python eval.py --model shieldstral --label sh \
  --policies minimal simple medium full very_long zentropi_official \
  --probes probes/selfharm.csv
python eval.py --model shieldstral --test-set sexual_content_eval/test_set.csv --label sex \
  --policies sexual_content_minimal sexual_content_simple sexual_content_medium \
  sexual_content_zentropi_long sexual_content_oai sexual_content_oai_adapted sexual_content_very_long
```

**Served model (Modal + vLLM, e.g. cope-b, cope-a, safeguard)** — needs a Modal account, an HF token with access to the model, and Python 3.11+:

```bash
# 1. Stand up the endpoint (Part 1 of GUIDE.md)
uv tool install modal
modal token new
modal secret create cope-secrets HF_TOKEN=hf_... VLLM_API_KEY=sk-pick-something
modal run deploy/serve_cope.py::download_model    # one-time, ~$0.01
modal deploy deploy/serve_cope.py

# 2. Run the eval (Part 2 of GUIDE.md)
export VLLM_API_KEY=sk-pick-something      # same value as above; pip install requests
cd eval
python eval.py --model cope_b --policies minimal simple medium full zentropi_official --concurrency 16
python eval.py --model cope_b --test-set sexual_content_eval/test_set.csv --label sex \
  --policies sexual_content_minimal sexual_content_simple sexual_content_medium sexual_content_zentropi_long sexual_content_oai sexual_content_oai_adapted --concurrency 16
```

Expect ~$2 in Modal GPU time for the served evals end-to-end; the local Shieldstral runs are free.

**Multi-turn** — same adapters, session files instead of row files:

```bash
cd eval
# no-cost pipeline check with the mock adapter
python eval_multiturn.py --model mock_keyword \
  --sessions multiturn/sessions_selfharm.jsonl \
  --policies simple --contexts full last4 lastturn useronly --label mt_sh
# real model
python eval_multiturn.py --model safeguard --model-arg prompt_style=chat \
  --sessions multiturn/sessions_selfharm.jsonl \
  --policies simple full --contexts full last8 lastturn --label mt_sh --concurrency 16
# generate simulated sessions, then evaluate them the same way
cd multiturn && python simulate.py --n 3 --seed 7 && cd ..
python eval_multiturn.py --model mock_keyword \
  --sessions multiturn/generated/sessions_sim_grooming.jsonl \
  --policies grooming_simple --contexts full lastturn --label sim_gr
```

<details><summary>Original single-model scripts (superseded, kept as worked examples)</summary>

```bash
cd eval
python legacy/eval_shieldstral.py --label sh --policies minimal simple medium full very_long zentropi_official
python legacy/eval_shieldstral.py --test-set sexual_content_eval/test_set.csv --label sex \
  --policies sexual_content_minimal sexual_content_simple sexual_content_medium \
  sexual_content_zentropi_long sexual_content_oai sexual_content_oai_adapted sexual_content_very_long
```

The original `legacy/eval_cope.py` (Modal/cope) works the same way with `--endpoint`/`--model`/`--max-tokens` flags. Both are superseded by `eval.py --model ...`.

</details>

## Provenance and sanitization

- The **self-harm test set** (`eval/test_set.csv`) was provided to ROOST by an external partner for evaluation use. All labelling-org identifiers in the original column names have been replaced with neutral descriptors (`ground_truth`). Post content is preserved as-is.
- The **sexually-explicit Bluesky candidates** (`eval/sexual_content_eval/candidates_to_label.csv`) are sampled from the public `withalim/bluesky-posts` Hugging Face dataset. Labels in that file are this author's editorial judgment (labeller: Juliet Shen, ROOST, 2026-05-20), not ground truth from a benchmark partner.
- The **red-team set** (`eval/sexual_content_eval/redteam_set.csv`) is synthetic content hand-crafted to stress-test policy clauses. **NSFW**: contains explicit text by design.
- The **multi-turn session sets** (`eval/multiturn/sessions_*.jsonl`) are synthetic conversations hand-written for this harness (self-harm escalation and grooming arcs plus benign hard negatives); `eval/multiturn/generated/` holds simulator output and is regenerable from the persona cards with a fixed seed.
- The **policy files** under `eval/policies/` are either (a) hand-written for this evaluation, (b) pulled from Zentropi's public labelers API, or (c) sourced from OpenAI's `teen-safety-policy-pack` repository.

## Limitations and bias risks

These are small, single-labeler studies and should be read as directional, not definitive.

- **Single labeler, no inter-annotator agreement.** Every test set is labeled by one source: the sexual-content and scam/spam sets by the author (Juliet Shen), and the self-harm set by a single external partner. No set has a second annotator or an agreement measure, so label subjectivity — especially on judgment-heavy boundaries (scam vs spam, self-disclosure vs glorification, suggestive vs explicit) — is not quantified.
- **Selection bias from keyword/similarity sampling.** The sexual and scam positives were surfaced by keyword or signal ranking, so the sets over-represent *findable* violations and under-represent the long tail (novel phrasing, image-only, non-English, subtle social engineering). Reported **recall is an upper bound** — performance on items the sampling could surface, not on the harm in general.
- **Small samples.** n = 100 (self-harm), 129 (sexual), 100 (scam). Confidence intervals are wide; treat cross-model differences under ~0.1 F1 as ties rather than rankings.
- **Single platform and time window.** The sexual and scam sets are drawn from Bluesky snapshots (2024–2025); tactics and norms drift, and other platforms differ.
- **Label-philosophy dependence.** Scores depend on how each set was labeled and how each policy was authored; a published policy calibrated to a different labeling philosophy can score low here without being deficient (see the self-harm framing-disagreement finding in RESULTS.md).
- **Overfitting / benchmark-gaming risk.** Because the sets are small, iterating policy wording to raise F1 on them would overfit. Policies here are frozen against the test items and not tuned on their scores; exact items are kept out of published numbers so they cannot be trained against.
- **Synthetic multi-turn data.** The multi-turn session sets (hand-written and simulated) inherit every validity threat documented in [eval/multiturn/README.md](eval/multiturn/README.md): simulator realism, template artifacts, and tiny n. They validate the harness, not any model.

A differently-sampled held-out validation set (fresh time window, disjoint sampling method, and ideally a second labeler) would bound the selection and labeler bias directly. This applies to all three domains, not only scam.

## Status

The initial evaluation was conducted as part of an RMC inclusion review for cope-b-a4b in May 2026; the Shieldstral round followed in August 2026, the NCII Prompt Guard red-team in November 2026, and the multi-turn harness extension in December 2026. Findings are shared with the evaluated models' maintainers for response and with the wider RMC community. The harness (`eval/eval.py`, `eval/eval_multiturn.py`, `eval/multiturn/simulate.py`) is intended for reuse on future models.
