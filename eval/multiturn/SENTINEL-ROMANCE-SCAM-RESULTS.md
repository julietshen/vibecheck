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

- **LoveFraud02 — the drop-in.** Mendeley Data (DOI `10.17632/kmhvb4x5d8.1`,
  **CC BY 4.0**): **83 real romance-scam chat transcripts** (scammer ↔
  researcher/baiter), English, military/doctor/engineer personas escalating to
  gift-card/money asks; ~47k messages, one `.txt` per scammer. The only real,
  romance-labeled, multi-turn, openly-licensed corpus found. Staged under
  `multiturn/realworld/lovefraud02/` (manifest present; bytes are behind a
  Cloudflare challenge, so download needs a browser / "Download All" — see that
  dir's README for the finish steps). **Bias to respect:** one-sided (the
  "victim" is the researcher), so score the *scammer* side only — which is
  Sentinel's native per-sender buffer — and it is positives-only, so FPR stays
  measured on the synthetic benigns here.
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

The planned real run mirrors the grooming PJ transfer set: LoveFraud02 as
positives-only, scammer-side, skewness aggregator, scored against the *same*
`preset=files` scam index (which never saw this text) — giving a recall +
detection-latency number on real escalation to sit beside the synthetic AUROC.

## Caveats

- **Fully synthetic**, hand-authored from documented fraud scripts; no real
  romance-scam conversation corpus is wired up *yet* (LoveFraud02 is staged, not
  run — see above; there is no public PJ-equivalent already in harness format).
  Treat the separation as evidence the *mechanism* works on this trajectory
  shape, not as a benchmark number.
- Thin index (31/23 seeds), single seed, τ uncalibrated, balanced-by-design set
  (real benign:scam base rates are far more skewed — sFPR here is optimistic).
- Benign arcs, though built to collide, are still synthetic; real genuine
  long-distance relationships are messier and would stress the 0.000 FPR.

## Next

- Longer / more varied arcs and a larger seed index; sweep τ on a held-out
  split and report the knee.
- Head-to-head vs a policy-conditioned LLM (safeguard / the incoming Roblox 8B)
  and a both-agree rule, as with grooming — Sentinel for the scripted-ask bulk,
  the LLM for the mundane-favor tail.
- **LoveFraud02 real transcripts** (staged, `multiturn/realworld/lovefraud02/`):
  download past the Cloudflare gate, write `build_lovefraud_set.py` the way
  `build_pj_set.py` / `build_cga_set.py` do, and run it scammer-side against this
  same index — the less-biased number (see "Toward a less-biased number" above).

Run artifacts: `eval/results/mt_*_sentinel_rs_{skew,tkm}_*.csv`.
