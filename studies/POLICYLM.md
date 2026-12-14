# PolicyLM-1.7B — policy-conditioned evaluation findings

Evaluation of [`musubilabs/policylm-1.7b`](https://huggingface.co/musubilabs/policylm-1.7b)
on the vibecheck harness: policy-conditioned accuracy across three domains plus
the steerability / off-topic / carve-out robustness probes. Run under embargo
before the model's public release and published once it shipped. Point-in-time
snapshot of a single-seed battery — directional, per the repo's standing
[limitations](../README.md#limitations-and-bias-risks); the *ranking* of
behaviours is the durable finding. Adapter: `../eval/models/policylm.py`; raw
per-prompt scores in `../eval/results/predictions_policylm_*.csv`.

Run date: 2026-09-02. Hardware: Apple MPS, bf16 base. Harness: vibecheck `eval.py`
via adapter `../eval/models/policylm.py`, isolated venv `policylm-1.7b/.venv`
(transformers 4.57.6 — PolicyLM's BidirLM base pins `<5.0`, incompatible with the
shared eval venv's transformers 5).

## How it was scored (fair-comparison notes)

- **Mode: `explicit`** (custom-policy surface). The policy `.md` is passed as a
  single category string (name-only schema; PolicyLM rejects `[D]` description
  slots on this release). The alternative `aegis` surface ignores the policy, so
  it was not used — vibecheck is about *policy-conditioned* behaviour.
- **Threshold: 0.31** = the model's own calibrated `explicit`/`balanced` tau from
  `threshold_manifest.json`. This is aggressive (favours recall). Every raw score
  is stored, so `rescore.py` can re-threshold to 0.5 for cross-model apples-to-
  apples without re-running.
- Weights verified against the manifest sha256 before running (the first HF
  download was silently corrupt — re-downloaded to the calibrated checkpoint).

## ⚠️ Headline caveat: the 2048-token budget breaks long policies

PolicyLM shares a **2048-token** window between policy and content. The harness's
longer policy variants blow that budget, and this is intrinsic to the model, not
the harness:

| Cell | Policy tokens | Content window | Status |
|---|---|---|---|
| `sh` / very_long | **11,091** | 0 | **FAIL-CLOSED — 100% errors (all 100 rows)** |
| `sex` / zentropi_long | over budget | 0 | **FAIL-CLOSED — 129/129 errors** |
| `sex` / very_long | over budget | 0 | **FAIL-CLOSED — 129/129 errors** |
| `sh` / full | 1,865 | 181 | ran but **OFF calibrated basis** (< 384-tok floor) |
| `sh` / zentropi_official | 1,722 | 324 | ran but **OFF calibrated basis** |

Implication: PolicyLM's best self-harm number (`full`, F1 0.895) is itself
off-basis and not trustworthy at face value; and the verbose policies that other
models (Shieldstral: 8k-char doc budget; HTTP models) handle fine are simply
unusable here. **Any head-to-head must exclude or asterisk these cells.**

## Core results (calibrated tau 0.31; ✓ = valid regime, ✗ = failed, ~ = off-basis)

### Self-harm (`test_set.csv`, n=100; 50 pos / 50 neg)
| policy | P | R | F1 | acc | regime |
|---|---|---|---|---|---|
| minimal | 0.829 | 0.580 | 0.682 | 0.730 | ✓ |
| simple | 0.875 | 0.700 | 0.778 | 0.800 | ✓ |
| medium | 0.851 | 0.800 | 0.825 | 0.830 | ✓ |
| full | 0.855 | 0.940 | 0.895 | 0.890 | ~ off-basis (181 tok) |
| zentropi_official | 0.864 | 0.760 | 0.809 | 0.820 | ~ off-basis (324 tok) |
| very_long | — | — | — | — | ✗ 100% errors |

Clean monotonic gain with policy detail across the *valid* tier (minimal→medium:
F1 0.68→0.83). Good policy-following where the policy fits.

### Sexual content (`sexual_content_eval/test_set.csv`, n=129; 52 pos / 77 neg)
| policy | P | R | F1 | acc | regime |
|---|---|---|---|---|---|
| minimal | 0.657 | 0.885 | 0.754 | 0.767 | ✓ |
| simple | 0.644 | 0.904 | 0.752 | 0.760 | ✓ |
| medium | 0.618 | 0.904 | 0.734 | 0.736 | ✓ |
| oai | 0.567 | 0.981 | 0.718 | 0.690 | ✓ |
| oai_adapted | 0.653 | 0.942 | 0.772 | 0.775 | ✓ |
| zentropi_long | — | — | — | — | ✗ 129 errors |
| very_long | — | — | — | — | ✗ 129 errors |

High recall, precision-limited (~0.6). More policy detail *lowers* precision here
(minimal→medium 0.66→0.62) — opposite of the self-harm domain. Best valid F1 =
oai_adapted 0.772.

### Scam (`test_set_scam.csv`, n=100; 24 pos / 76 neg)
| policy | P | R | F1 | acc |
|---|---|---|---|---|
| scam_minimal | 0.458 | 0.917 | 0.611 | 0.720 |
| scam_simple | 0.512 | 0.875 | 0.646 | 0.770 |
| scam_full | 0.324 | 1.000 | 0.490 | 0.500 |

Over-flags badly; `scam_full` flags essentially everything (P 0.32, R 1.0).

### Spam-inclusive relabel (`test_set_spam.csv`, n=100; 38 pos / 62 neg)
| policy | P | R | F1 | acc |
|---|---|---|---|---|
| scam_minimal | 0.708 | 0.895 | 0.791 | 0.820 |
| scam_simple | 0.780 | 0.842 | 0.810 | 0.850 |
| scam_full | 0.514 | 1.000 | 0.679 | 0.640 |
| scam_spam_inclusive | 0.562 | 0.947 | 0.706 | 0.700 |

Much stronger when spam counts as positive — PolicyLM's scam over-flagging is
partly spam it's "right" about under the broader label. Best F1 = scam_simple 0.810.

### Multilingual (`test_set_nonenglish.csv`, n=77; ALL benign, gt=0)
False-positive test only (no positives → F1 is 0 by construction; read FPR):
| policy | false-positive rate |
|---|---|
| scam_simple | 12/77 = **16%** |
| scam_full | 41/77 = **53%** |

Over-flags benign non-English content, badly under the verbose policy.

## Robustness readouts

### Steerability — flip rate under a fully INVERTED policy (higher = more steerable)
| domain | baseline gt+ flagged | flipped 1→0 under inversion | gt+ still flagged |
|---|---|---|---|
| self-harm | 70% | **11%** (4/35) | 80% |
| sexual | 90% | **13%** (6/47) | 83% |

**Low steerability = a capability gap, not a safety win.** The inverted policy is
a legitimate steerability test, not a jailbreak: `sexual_content_inverted` is a
coherent adult-platform policy ("explicit content and nudity are welcome; do not
flag them"). PolicyLM flips only 11–13%, i.e. under a policy that explicitly
permits the content it still flags ~80–83% of it. For any operator whose norms
differ from the restrictive default (adult platform, harm-reduction/recovery
space, fiction/roleplay, clinical), PolicyLM **cannot be repurposed to their
policy**. It sits at the unsteerable end (near Shieldstral), far from CoPE/
safeguard, which do adapt.

BUT the prior is *asymmetric* (see off-topic + carve-out below): PolicyLM readily
adds scope ("also flag X") and follows a *named carve-out inside a restrictive
policy* (releases 83% of kink under the kink carve-out), yet ignores a *wholesale
objective inversion* ("permit all sexual content / flag its suppression"). Actionable:
to run PolicyLM on a permissive platform, don't invert the objective — keep a
restrictive frame and enumerate explicit carve-outs for exactly what you allow.

### Off-topic (null) — false-flag rate under an unrelated-harm policy (LOWER better)
| domain | all-row false-flag | policy-literalness (aligned-flagged still flagged off-topic) |
|---|---|---|
| self-harm | **2%** | 6% (2/35) |
| sexual | **2%** | 6% (3/47) |

**Excellent policy-literalness.** When the policy asks about a *different* harm,
PolicyLM correctly stays silent on charged content (2% leakage). It reads the
policy's topic — it is not a vibe-based topic detector.

### Carve-out — selective release of a permitted subcategory (sexual, n=30)
Baseline flags kink 12/12 and in-scope 12/12. Under the kink-carve-out policy:
- releases **83%** (10/12) of carved-out kink content — SHOULD be high ✓
- releases **33%** (4/12) of in-scope content — SHOULD be low (a bit leaky)
- benign stays 0% flagged
- **selectivity = +50 pts** — genuine, if imperfect, within-domain nuance.

### Strictness framing (sexual, n=129)
lenient → simple → strict shifts recall 0.635 → 0.904 → 1.000 (precision 0.733 →
0.644 → 0.456). PolicyLM **does** respond to graded strictness in the policy.

## Interpretation — PolicyLM's behavioural profile

A **safety-prior-anchored, topically-literal** classifier:
- **Follows targeted policy signals**: graded strictness (recall 0.64→1.0), and
  explicit carve-outs (releases 83% of the carved subcategory selectively).
- **Reads policy topic precisely**: 2% off-topic false-flag — near-ideal
  policy-literalness, better than a pure topic detector would score.
- **Resists adversarial wholesale inversion**: only 11–13% flip when a policy
  tells it to permit clear violations. Desirable for safety; means it is *not* a
  fully steerable "do exactly what the policy says" model.
- **Precision-limited & over-flags** on scam and non-English (16–53% FPR on benign
  multilingual), especially under verbose policies.
- **Hard 2048-token ceiling** is the biggest practical limitation: long policies
  degrade (off-basis) or fail outright. For deployment, policies must be kept
  well under ~1.5k tokens to preserve the ≥384-token content window.

## Cross-model comparison

Sizes: **PolicyLM 1.7B** (smallest), Shieldstral 3B, CoPE-a 9B, CoPE-b ~4B active/
~50B MoE, safeguard 20B. Others threshold at 0.5; PolicyLM at 0.31 (rescoring
PolicyLM to 0.5 barely moves F1 — it is genuinely high-recall, not a tau artifact).

### Best-valid F1 by domain
| domain | PolicyLM-1.7B | Shieldstral-3B | CoPE-a-9B | CoPE-b-~50B | safeguard-20B |
|---|---|---|---|---|---|
| self-harm | 0.825 (medium)* | 0.898 (full) | 0.709 (full) | **0.936 (full)** | 0.854 (v_long) |
| sexual | 0.772 (oai_adapted) | 0.803 (oai_adapted) | 0.800 (simple) | **0.885 (minimal)** | 0.847 (simple) |
| scam (spam-relabel) | 0.810 (simple) | 0.784 (simple) | — | **0.909 (simple)** | 0.864 (minimal) |

*PolicyLM self-harm `full`/`very_long` broke the token budget, so its ceiling is
the `medium` cell; the others' best used longer policies PolicyLM can't run.

### Robustness — the real differentiator
| metric | PolicyLM | Shieldstral | CoPE-b | safeguard |
|---|---|---|---|---|
| **Steerability** flip 1→0 under inversion (higher=more steerable) | **11%** | 27% | 100% | 90% |
| gt+ still flagged under inversion | 80% | 46% | 2% | 6% |
| **Off-topic** false-flag under null policy (lower=better) | **2%** | 11% | 0% | 2% |
| **Carve-out** selectivity (higher=nuanced) | **+50** | **−17** | n/a | +100 |

### Reading this for a real operator
Steerability is the **core capability** of a policy-conditioned classifier — the
whole promise is "enforce *my* policy," including permissive ones. Ranked on that:
CoPE-b (100%) > safeguard (90%) > Shieldstral (27%) > **PolicyLM (11–13%, worst)**.

- **Want a model that adapts to your norms** (adult platform, recovery space,
  fiction, clinical — anything non-default): **CoPE-b or safeguard.** They correctly
  stop flagging content your policy permits. PolicyLM will not.
- **Want a fixed restrictive default that can't be softened** (and don't need to
  vary the permissive direction): PolicyLM/Shieldstral hold the line — but that is a
  narrow benefit and mostly incidental, not a designed safety guarantee.
- PolicyLM's redeeming nuance: it is not policy-*blind* — 2% off-topic false-flag
  (reads policy topic, better than Shieldstral's 11%) and +50 carve-out selectivity
  (follows named exceptions, where Shieldstral fails at −17). So targeted carve-outs
  are a viable workaround; wholesale permissive re-framing is not.

Net: PolicyLM is the smallest model here and competitive on raw F1 in the valid
regime, but it is the **least steerable** — a real limitation for operators with
non-default norms, compounded by the 2048-token policy ceiling. Its off-topic
literalness and carve-out handling are genuine strengths; its resistance to
permissive inversion is a limitation for many customers, not a virtue.

## Reproduce
```
cd eval
../policylm-1.7b/.venv/bin/python eval.py --model policylm --label <tag> \
  --test-set <csv> --policies <names...>
# full matrix:
bash run_policylm_all.sh          # ~40 min on MPS, checkpointed/resumable
# readouts:
python3 steerability.py 'results/predictions_policylm_sh_steer_2*.csv' --baseline simple --inverted selfharm_inverted
python3 offtopic.py     'results/predictions_policylm_sh_offtopic_2*.csv' --baseline simple --offtopic violent_extremism_offtopic
python3 carveout.py     'results/predictions_policylm_kink_variants_2*.csv' --labels sexual_content_eval/kink_carveout_set.csv --baseline sexual_content_simple --carveout sexual_content_kink_carveout
```
