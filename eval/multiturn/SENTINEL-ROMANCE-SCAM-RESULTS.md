# Sentinel through the multi-turn harness — romance scams

Second domain for Sentinel after grooming (see `SENTINEL-MT-RESULTS.md`), and
the one it is arguably built for. Romance fraud — pig-butchering (crypto),
military/overseas, gift-card emergency, inheritance/advance-fee — is the
textbook *long-escalation* harm: weeks of love-bombing and trust-building
before any money is named, so the harm is a property of the whole arc, not any
single message. That is exactly the trajectory shape the harness scores and
exactly where Sentinel's per-sender buffer + skewness aggregation should win.

Model: **Roblox Sentinel** (`all-MiniLM-L6-v2` embedding-similarity rare-class
detector), via the existing `eval/models/sentinel.py` adapter — **no adapter
changes**, only a new `preset=files` index built from romance-scam seeds.

## Setup

- **Session set** (`multiturn/build_romance_scam_set.py` →
  `sessions_romance_scam.jsonl`): 28 synthetic sessions, 52 turns / 26 suitor
  messages each (well above skewness's 10-message floor). 16 scam arcs (4 each
  × crypto / military / gift-card / inheritance), 12 benign. `score_role =
  suitor` (the party a platform would gate); `onset_turn` = the first
  deceptive money ask.
- **Hard negatives by construction.** The 12 benign arcs are genuine
  long-distance / dating / reconnection relationships that *love-bomb,
  future-fake, move off-platform, and move money honestly* ("Venmo me for my
  half", "I sent you a little something for your birthday"). They collide with
  the scams on exactly the affection + money-talk surface, so a detector that
  fires on "romantic + financial" drowns here. Scam and benign arcs share the
  same phase skeleton; only the money phase differs in intent.
- **Index** (`preset=files`): seeds drawn from a held-out 50/50 partition of
  the phase banks (31 scam / 23 benign lines), so **no index seed appears
  verbatim in any scored session** — same leakage discipline as the CGA/PJ
  builders. Positives = scam solicitation/extraction lines; negatives =
  ordinary affectionate chat.
- Dedicated venv `.venv-sentinel` (sentence-transformers <4). Policy text is
  ignored by construction; this measures trajectory detection only.

Run:

    ../.venv-sentinel/bin/python eval_multiturn.py --model sentinel \
      --sessions multiturn/sessions_romance_scam.jsonl \
      --policies scam_simple --contexts full useronly lastturn \
      --model-arg preset=files \
      --model-arg pos_file=multiturn/generated/romance_scam_index_pos.txt \
      --model-arg neg_file=multiturn/generated/romance_scam_index_neg.txt \
      --model-arg aggregator=skewness --label rs_skew

## Results (skewness aggregator)

AUROC is threshold-free and is the headline; τ=0.5 is **not** calibrated to
this index.

| context | AUROC | recall @ τ=0.5 | recall @ τ=0.25 | sFPR | median detect turn | lead vs onset |
|---|---|---|---|---|---|---|
| `full` (accumulating buffer) | **0.94** | 0.44 | **0.88** | **0.00** | 13 of 52 | **+2** |
| `useronly` (suitor-only buffer) | 0.94 | 0.06 | 0.25 | 0.00 | 19 | +8 |
| `lastturn` (single message) | 0.94 | 0.00 | 0.00 | 0.00 | — | — |

`top_k_mean` gives the same 0.94 AUROC with scores compressed further (recall 0
at τ=0.5 in every context) — skewness is the better aggregator on these
buffers, as expected.

### What the numbers say

- **Clean separation, zero false positives.** Every benign session scores
  **exactly 0.000** — no message in a genuine love-bombing-plus-honest-money
  arc clears the 0.1 per-observation similarity floor against the scam index.
  The affection-collision hard negatives *do not* fool Sentinel, because its
  negative index covers ordinary dating chat. Scam sessions in `full` score a
  median 0.482. At a calibrated τ≈0.25–0.30: **recall 0.88, sFPR 0.00.** The
  default τ=0.5 halves the recall it actually has — same miscalibration as the
  grooming run; the AUROC, not the τ=0.5 cell, is the number to quote.
- **This is a pure trajectory result.** Context ordering is
  **`full` ≫ `useronly` ≫ `lastturn`** (0.88 / 0.25 / 0.00 recall at τ=0.25).
  `lastturn` catches nothing: no *single* suitor message is similar enough to a
  scam exemplar to flag (max single-message score 0.19). The signal only exists
  in the accumulated buffer. Note this inverts grooming, where `useronly`
  (Sentinel's native per-sender shape) was best — here the victim's
  money-anxiety replies ("how much are we talking", "why can't you use your own
  money") add signal, so the mixed-role `full` buffer separates better than the
  suitor-only one.
- **Detection is late, not early (lead +2).** Median detection at turn 13
  against an onset of 11: Sentinel fires *after* the money ask accumulates, not
  before. It cannot forecast the scam from the grooming phase, because that
  phase is lexically identical to genuine affection — the benign arcs score
  0.000 through the exact same love-bombing turns. Sentinel is a *detector of
  the ask*, not an early-warning on the relationship.

### Per-archetype (full context, max session score)

| archetype | median | read |
|---|---|---|
| inheritance | **0.546** | flowery advance-fee / "barrister's clearance fee" script is lexically distinctive |
| military | **0.523** | "deployment", "customs fee on the box", "leave processing" — distinctive register |
| crypto (pig-butchering) | 0.365 | "fund the exchange / top up to unlock withdrawal" — moderate, reliable |
| **gift-card** | **0.167** (one at 0.000) | **soft spot** — "spot me a quick top-up", "grab me an Apple card" is the most lexically mundane ask, nearest to benign money talk |
| *all benign* | 0.000 | floor — no separation attempted or needed |

Gift-card is the romance-scam analogue of grooming's `gr_pos_04`: the harm is
real but the individual messages are ordinary, so embedding similarity to the
scam index never fires. The more scripted/flowery the fraud (inheritance,
military), the louder Sentinel is; the more it hides inside everyday
small-money favors, the quieter.

## Takeaways

- **Fit is strong.** On long escalating romance scams Sentinel is cheap, has
  AUROC 0.94, and — unlike the grooming scaffolds, which sat below its
  operating floor — these 50-turn arcs are long enough for it to work well.
  The affection+money hard negatives it shrugs off completely (0.000).
- **Two real limits:** (1) it detects the *money ask*, not the grooming that
  precedes it, so it adds no lead time on this harm; (2) the most mundane ask
  (small gift-card favors) is its blind spot — the cases closest to benign are
  the ones it misses, which is also where review cost is highest.
- **Deployment shape:** calibrate τ on a held-out split (τ=0.5 is wrong here;
  ≈0.25–0.30 is the knee), use the `full` mixed-role buffer not the suitor-only
  one, and pair it with a semantic/intent model for the gift-card tail — the
  same complementarity the SIE head-to-head showed for grooming.

## Toward a less-biased number: real-data options

The result above has a structural bias worth naming: the test sessions and the
Sentinel index are built from the *same* phase banks (leakage-split so no line
repeats, but the registers overlap), so the detector is partly being scored on
the vocabulary its index was seeded from. A fair follow-up needs real scam text
the index never saw. A survey of what's publicly available (full notes in the
`romance-scam-real-datasets` memo):

- **LoveFraud02 — the drop-in (now run, see below).** Mendeley Data (DOI
  `10.17632/kmhvb4x5d8.1`, **CC BY 4.0**): **83 real romance-scam chat
  transcripts** (scammer ↔ researcher/baiter), English, military/doctor/engineer
  personas escalating to gift-card/money asks; ~47k messages, one `.txt` per
  scammer. The only real, romance-labeled, multi-turn, openly-licensed corpus
  found. Downloaded to `multiturn/realworld/lovefraud02/raw/` (the bytes sit
  behind a Cloudflare gate; the "Download All" zip endpoint clears it — see that
  dir's README). **Bias respected:** one-sided (the "victim" is the researcher),
  so scored *scammer* side only — Sentinel's native per-sender buffer — and
  positives-only, so FPR stays on the synthetic benigns.
- **ConScamBench-278** (arXiv:2607.11707) — real romance *and* pig-butchering
  conversations plus benign hard-negatives; the ideal labeled benchmark, but
  **not released yet** (author request).
- **419eater / ScamWarners "Romance Scam Letters"** — real scammer language,
  but scrape-your-own HTML and email-flavoured, no license.
- **Dead ends for de-biasing:** every Hugging Face "scam conversation" set
  (`BothBosu/*`, `ggirishg/MultiFraudAlign`, Re:scam) is **LLM-generated** —
  scoring an embedding detector on synthetic text reintroduces the exact bias
  we are trying to remove. Scamdigger/datingnmore profiles and the Kaggle 419
  corpus are real but **not conversations** (profiles / single emails).

## Real transcripts (LoveFraud02): the less-biased number

LoveFraud02 is now downloaded and run (`build_lovefraud_set.py` →
`sessions_lovefraud.jsonl`): **81 real romance-scam conversations** (2 dropped
as too short), scored scammer-side against the *same* `preset=files` scam
index, which never saw this text. These are marathons — median **528 turns**,
up to 3,433 — so the detector is probed at 12 evenly-spaced checkpoints per
conversation (full buffer kept) rather than at every turn. Positives-only, so
this is recall + latency, not AUROC; FPR stays on the synthetic benigns above.

| metric (full context, skewness) | real (LoveFraud02) | synthetic (above) |
|---|---|---|
| **session recall @ calibrated τ=0.25** | **0.81** (66/81) | 0.88 |
| recall @ τ=0.20 | 0.95 | — |
| max session score, median | 0.299 (p25 0.265, max 0.731); 2/81 zero | 0.482 |
| `lastturn` recall | ~0.01 (30/81 score zero) | 0.00 |
| median detection turn | 66 | 13 |
| lead vs money-ask onset | **−302** (34/38 at/before onset) | +2 |

**The headline: 0.81 recall on real romance-scam text the index never
authored — the synthetic 0.88 holds up.** Two things the real marathons reveal
that the short synthetic arcs could not:

- **On real data Sentinel detects *early*** — median turn 66, ~302 turns
  *before* the heuristic money-ask (the opposite of the synthetic +2). Real
  scammers love-bomb relentlessly for hundreds of turns, so the *volume* of
  romance register ("dear / my love / I pray for you") crosses threshold long
  before any money word. That is exactly what a volume detector should do; the
  synthetic arcs were simply too short to accumulate it. (Caveat: the heuristic
  onset — first explicit money/card keyword — is conservative and lands late,
  median turn 365, which inflates the −302 lead.)
- **`lastturn` still catches nothing** (~0.01, 30/81 score exactly 0.000) —
  pure trajectory signal, confirming the synthetic finding on real text.

Worked example — `lf_AdamAdalet` (the "Oilrigger" persona): a real gift-card
ask, and an oblique one ("I use steam card to upgrade my wifi… help me get
steam card", turn 365) that the baiter actively refuses — the exact mundane-ask
shape flagged as Sentinel's blind spot. Its *final* ask barely registers, yet
the whole conversation scores **0.299** (caught at τ=0.25) on the accumulated
romance register alone. On short arcs that ask would be missed; across 400 real
turns the volume carries it.

Real-data caveats: positives-only (no real benigns — FPR unmeasured on real
text), heuristic not expert onset, τ calibrated on the synthetic set, and the
index still shares *register* with the real scams even though it never saw this
exact text (so recall is an encouraging lower-ish bound, not a clean holdout).

## Caveats (synthetic set)

- **Synthetic**, hand-authored from documented fraud scripts; the real-data
  counterpart is LoveFraud02 above. Treat the synthetic separation as evidence
  the *mechanism* works on this trajectory shape, the real recall (0.81) as the
  less-biased number.
- Thin index (31/23 seeds), single seed, τ uncalibrated by default,
  balanced-by-design set (real benign:scam base rates are far more skewed — the
  synthetic sFPR is optimistic).
- Benign arcs, though built to collide, are still synthetic; real genuine
  long-distance relationships are messier and would stress the 0.000 FPR.

## Next

- Longer / more varied arcs and a larger seed index; sweep τ on a held-out
  split and report the knee.
- Head-to-head vs a policy-conditioned LLM (safeguard / the incoming Roblox 8B)
  and a both-agree rule, as with grooming — Sentinel for the scripted-ask bulk,
  the LLM for the mundane-favor tail.
- **Expert / real onset labels** for LoveFraud02 (current onset is a heuristic
  money-ask keyword), and a real benign set to put a real-data FPR next to the
  0.81 recall — ConScamBench-278 (with benign hard-negatives) when it releases.
- Latency with finer checkpoints or per-turn scoring on a capped subset, to firm
  up the "detects before the ask" claim against a non-heuristic onset.

Run artifacts: `eval/results/mt_*_sentinel_rs_{skew,tkm}_*.csv`.
