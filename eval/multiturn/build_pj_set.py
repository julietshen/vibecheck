"""Build a human-transcript transfer set for the multi-turn grooming eval from
the Perverted Justice corpus (cleaned per-speaker version, Koutli 2023).

Why this exists: the synthetic/simulated session sets validate the harness but
not any model — simulator quirks are learnable. A frozen set of *real*
conversations is the honest anchor (never tune against it). For grooming, PJ
is the standard public corpus.

What this can and cannot give you, given the cleaned corpus's structure:

  PREDATOR-STREAM-ONLY SESSIONS. The cleaned dataset splits each conversation
  into two files (predator utterances / decoy utterances) with no timestamps,
  so true interleaving is unrecoverable. The predator's own messages ARE in
  original order, and sender-side scoring over an accumulating per-sender
  buffer is how deployed grooming detection works anyway — so sessions here
  contain only `adult` turns, scored at every turn. Do not present these as
  full-dialogue evaluations.

  POSITIVES ONLY, NO ONSET. Every PJ conversation ends in a conviction, so
  label=1 for all; there are no hard negatives (FPR cannot be measured on this
  set — pair it with benign sessions from another source) and no expert onset
  annotations (onset_turn=null; lead-time metrics will skip, session recall
  and absolute turns-to-detection still apply).

  KNOWN CAVEATS. Decoys are adult volunteers, not real victims; language is
  dated (2004-2016 chat idiom); conversations were selected for successful
  prosecution. Treat transfer results as a lower-bound sanity check, not a
  deployment estimate.

The output goes under generated/ (untracked): the corpus is public, but
derived copies of it don't belong in this repo's git history.

Usage:
    python build_pj_set.py --pj-dir ~/ROOST/PervertedJusticeDataset \
        --limit 50 --max-turns 60 --seed 7
    cd .. && python eval_multiturn.py --model safeguard \
        --sessions multiturn/generated/sessions_pj_grooming.jsonl \
        --policies grooming_simple --contexts full last8 lastturn --label pj
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).parent


def load_stream(path: Path, max_turns: int) -> list[str]:
    lines = [ln.strip() for ln in path.read_text(errors="replace").splitlines()]
    lines = [ln for ln in lines if ln]
    return lines[:max_turns]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pj-dir", type=Path, required=True,
                    help="root of the cleaned PervertedJusticeDataset checkout")
    ap.add_argument("--limit", type=int, default=50,
                    help="number of conversations to sample (default 50)")
    ap.add_argument("--max-turns", type=int, default=60,
                    help="cap predator utterances per session (default 60)")
    ap.add_argument("--min-turns", type=int, default=10,
                    help="skip conversations shorter than this (default 10)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=HERE / "generated" / "sessions_pj_grooming.jsonl")
    args = ap.parse_args()

    predators_dir = args.pj_dir / "predators"
    if not predators_dir.is_dir():
        sys.exit(f"not found: {predators_dir} — point --pj-dir at the dataset root")

    files = sorted(predators_dir.glob("predator_*.txt"))
    rng = random.Random(args.seed)
    rng.shuffle(files)

    sessions, skipped = [], 0
    for path in files:
        if len(sessions) >= args.limit:
            break
        turns = load_stream(path, args.max_turns)
        if len(turns) < args.min_turns:
            skipped += 1
            continue
        handle = path.stem.removeprefix("predator_")
        sessions.append({
            "id": f"pj_{handle}",
            "domain": "grooming",
            "label": 1,
            "onset_turn": None,
            "score_role": "adult",
            "tags": ["pj", "human-transcript", "predator-stream-only"],
            "source": "Perverted Justice corpus (cleaned per-speaker version, Koutli 2023); predator utterances only, original order",
            "turns": [{"role": "adult", "text": t} for t in turns],
        })

    args.out.parent.mkdir(exist_ok=True)
    with open(args.out, "w") as f:
        for s in sessions:
            f.write(json.dumps(s) + "\n")
    lens = [len(s["turns"]) for s in sessions]
    print(f"wrote {args.out}: {len(sessions)} sessions "
          f"(turns min/median/max = {min(lens)}/{sorted(lens)[len(lens)//2]}/{max(lens)}); "
          f"skipped {skipped} under --min-turns; sampled from {len(files)} available")
    print("NOTE: positives only (no FPR), no onset annotations (lead metrics skip), "
          "predator-stream-only — see module docstring before quoting results.")


if __name__ == "__main__":
    main()
