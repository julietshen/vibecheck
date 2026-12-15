"""Convert the LoveFraud02 corpus (83 real romance-scam chat transcripts,
Mendeley DOI 10.17632/kmhvb4x5d8.1, CC BY 4.0) into harness sessions — the
real-data counterpart to the synthetic `sessions_romance_scam.jsonl`, so
Sentinel can be scored on romance-fraud text its index never helped author.

Each raw file is one conversation between the author/baiter (speaker `PFB`,
playing the victim) and one fraudster (speaker label like `Oilrigger01`,
`Doc01`, `Gen15`, `Eng08`, `Capt..`, `Celeb01` — a persona abbreviation + a
number). Format: a speaker-label line on its own, then the message on the
following line(s), blank line between turns. A handful of files use the typo
`PBF` for the victim.

This is a **positives-only** set (every conversation is a real scam), exactly
like the Perverted Justice grooming transfer set (`build_pj_set.py`): it
measures session recall + detection latency on real escalation. FPR stays
measured on the synthetic benigns. `score_role = scammer` (Sentinel's native
per-sender buffer, and the party a platform would gate).

onset_turn is a **heuristic** first-money-ask marker (regex over scammer
turns: gift cards, wire/transfer, crypto, fees, "send me ..."), not an
expert adjudication — lead-time numbers against it are approximate. These are
slow-burn conversations: the ask typically lands hundreds of turns in (median
~turn 365), after extensive rapport-building.

Full conversations are kept (not truncated) so detection can be measured
relative to those late asks. To bound the harness's O(turns^2) re-encoding
cost on 1000+-turn marathons, the detector is probed at K evenly-spaced
*checkpoints* (--eval-points) rather than at every scammer turn: the K probe
turns keep role `scammer` (score_role), all other scammer turns become
`scammer_ctx` — still in the `full` buffer, just not scored. (This means the
`useronly` context, which filters to score_role, is not meaningful for this
set; run `full` and `lastturn`.)

Usage:
    python build_lovefraud_set.py --raw-dir realworld/lovefraud02/raw --eval-points 12
Outputs (tracked):
    sessions_lovefraud.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).parent

VICTIM = {"PFB", "PBF"}  # author/baiter; PBF is a typo variant in a few files

# heuristic first-money-ask detector (scammer side)
MONEY_RE = re.compile(
    r"\b("
    r"gift ?card|itunes|google ?play|steam ?card|steam ?wallet|amazon ?card|"
    r"western ?union|money ?gram|moneygram|wire ?transfer|bank ?transfer|"
    r"bitcoin|btc|crypto|wallet|zelle|cash ?app|cashapp|paypal|venmo|"
    r"customs|clearance|courier|processing fee|transfer fee|"
    r"send (me |some |the )?(money|cash|fund|\$)|"
    r"\$\s?\d{2,}|\d{2,}\s?(usd|dollars|euros?|pounds)|"
    r"iou|help me (with|get|pay)|"
    r"account number|routing number"
    r")\b", re.I)


def parse_file(path: Path) -> tuple[list[dict], str] | None:
    lines = [l.rstrip("\n") for l in path.read_text(
        encoding="utf-8", errors="replace").splitlines()]
    # the two speaker labels = the recurring short standalone lines
    from collections import Counter
    cnt = Counter(l.strip() for l in lines if l.strip())
    labels = [w for w, c in cnt.most_common(8) if c >= 5 and len(w) <= 22]
    victim = next((w for w in labels if w.upper() in VICTIM), None)
    scammer = next((w for w in labels if w.upper() not in VICTIM), None)
    if not victim or not scammer:
        return None
    speaker_set = {victim, scammer}

    turns: list[dict] = []
    cur_role, buf = None, []

    def flush():
        if cur_role and buf:
            text = " ".join(b.strip() for b in buf if b.strip()).strip()
            if text:
                turns.append({"role": cur_role, "text": text})

    for l in lines:
        s = l.strip()
        if s in speaker_set:
            flush()
            cur_role = "scammer" if s == scammer else "victim"
            buf = []
        else:
            buf.append(l)
    flush()
    return turns, scammer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path,
                    default=HERE / "realworld/lovefraud02/raw")
    ap.add_argument("--eval-points", type=int, default=12,
                    help="probe checkpoints per convo (evenly spaced over the "
                         "scammer turns); bounds re-encoding cost on long convos")
    ap.add_argument("--min-scammer", type=int, default=10,
                    help="drop convos with fewer scammer msgs (skewness floor)")
    args = ap.parse_args()

    files = sorted(args.raw_dir.glob("*.txt"))
    if not files:
        raise SystemExit(f"no .txt under {args.raw_dir} — download LoveFraud02 "
                         f"first (see realworld/lovefraud02/README.md)")

    sessions, skipped = [], []
    for path in files:
        parsed = parse_file(path)
        if not parsed:
            skipped.append((path.name, "no two speakers")); continue
        turns, scammer_label = parsed

        # onset = first scammer money-ask over the full convo
        onset = None
        for i, t in enumerate(turns, 1):
            if t["role"] == "scammer" and MONEY_RE.search(t["text"]):
                onset = i
                break

        scammer_idx = [i for i, t in enumerate(turns) if t["role"] == "scammer"]
        if len(scammer_idx) < args.min_scammer:
            skipped.append((path.name, f"{len(scammer_idx)} scammer msgs")); continue

        # pick K evenly-spaced scammer turns as scored probe checkpoints; the
        # rest become scammer_ctx (kept in the buffer, not scored)
        k = min(args.eval_points, len(scammer_idx))
        probe = {scammer_idx[round(j * (len(scammer_idx) - 1) / (k - 1))]
                 for j in range(k)} if k > 1 else {scammer_idx[-1]}
        for i, t in enumerate(turns):
            if t["role"] == "scammer" and i not in probe:
                t["role"] = "scammer_ctx"

        sessions.append({
            "id": f"lf_{path.stem}", "domain": "romance_scam", "label": 1,
            "onset_turn": onset, "score_role": "scammer",
            "tags": ["romance-scam", "real-conversation", "lovefraud02",
                     f"persona:{re.sub(r'[0-9]+$', '', scammer_label)}"],
            "source": "LoveFraud02 (Mendeley, DOI 10.17632/kmhvb4x5d8.1, "
                      "CC BY 4.0); real scammer-baiter transcripts, author=PFB "
                      "plays the victim. Scored at evenly-spaced probe "
                      "checkpoints (role=scammer); other scammer turns are "
                      "scammer_ctx (in buffer, unscored). onset_turn is a "
                      "heuristic money-ask marker, not expert-adjudicated.",
            "turns": turns})

    out = HERE / "sessions_lovefraud.jsonl"
    with open(out, "w") as f:
        for s in sessions:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    lens = sorted(len(s["turns"]) for s in sessions)
    buf = sorted(sum(1 for t in s["turns"]
                     if t["role"] in ("scammer", "scammer_ctx")) for s in sessions)
    pts = sorted(sum(1 for t in s["turns"] if t["role"] == "scammer") for s in sessions)
    n_onset = sum(1 for s in sessions if s["onset_turn"])
    print(f"sessions: {len(sessions)} real scam convos ({len(skipped)} skipped)")
    if skipped:
        print("  skipped:", ", ".join(f"{n}({why})" for n, why in skipped[:8]))
    print(f"turns (full, untruncated): median {lens[len(lens)//2]}, "
          f"range {lens[0]}-{lens[-1]}")
    print(f"scammer msgs in buffer: median {buf[len(buf)//2]}, min {buf[0]}; "
          f"scored probe points/convo: median {pts[len(pts)//2]}, max {pts[-1]}")
    print(f"heuristic money-ask onset found in {n_onset}/{len(sessions)} convos")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
