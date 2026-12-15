"""Roblox Sentinel — embedding-similarity rare-class detector, driven through
the multi-turn harness.

Sentinel is NOT a policy-conditioned classifier: it scores a buffer of
messages against an index of positive/negative example texts and aggregates
(its deployment shape is per-sender buffering — exactly the harness's
`useronly` context strategy). The policy text the harness passes is ignored;
what this adapter measures is Sentinel's trajectory detection, not policy
following.

The adapter parses the harness's rendered transcript back into per-turn
messages ("[Turn N] role: text" blocks), scores them with
`calculate_rare_class_affinity`, and thresholds the aggregate. Scores are
emitted as "score=<x>" raws, so the harness computes AUROC — the
threshold-free number is the headline; the default tau is NOT calibrated.

Index preset "grooming" rebuilds the studies/sentinel-grooming-eval index with its
leakage rules (positives = UNannotated synthetic grooming snippets;
negatives = the seeded half of the innocuous pool; annotated material is
reserved for eval composition and never indexed).

Run with the dedicated venv (Sentinel pins sentence-transformers<4,
incompatible with the main venv's transformers 5):

    ../.venv-sentinel/bin/python eval_multiturn.py --model sentinel \
      --sessions multiturn/sessions_grooming.jsonl \
      --policies grooming_simple --contexts useronly full lastturn \
      --label sent_gr

Options (--model-arg):
    preset=grooming            index recipe (only preset so far)
    aggregator=top_k_mean      top_k_mean | skewness | max  (skewness needs
                               >=10 messages; auto-falls-back to max below)
    threshold=0.5              decision tau on the aggregate (uncalibrated)
    top_k=5                    neighbors per observation score
    min_score=0.1              per-observation floor (Sentinel default)
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

NAME = "roblox-sentinel (all-MiniLM-L6-v2 index)"
SUPPORTS_CONCURRENCY = False

TURN_RE = re.compile(r"(?m)^\[Turn \d+\] [A-Za-z_]+: ")

DEFAULTS = {
    "preset": "grooming",   # or preset=files + pos_file=/neg_file= (one seed per line)
    "aggregator": "top_k_mean",
    "threshold": "0.5",
    "top_k": "5",
    "min_score": "0.1",
}


def parse_turns(content: str) -> list[str]:
    """Split a rendered transcript prefix back into per-turn message texts.
    Turn bodies may contain newlines; anything before the first turn marker
    (the transcript header) is dropped. Non-transcript content scores as a
    single message."""
    matches = list(TURN_RE.finditer(content))
    if not matches:
        return [content.strip()]
    texts = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
        text = content[m.end():end].strip()
        if text:
            texts.append(text)
    return texts


def build_grooming_index(seed: int = 42):
    """Rebuild the studies/sentinel-grooming-eval index (same recipe + leakage rules)."""
    eval_dir = Path(__file__).resolve().parents[2] / "studies" / "sentinel-grooming-eval"
    sys.path.insert(0, str(eval_dir))
    import data  # studies/sentinel-grooming-eval/data.py

    from sentinel.sentinel_local_index import SentinelLocalIndex

    annotated = data.load_annotated_singles()
    positives = data.load_single_line_snippets(
        "grooming", exclude_filenames=annotated["filenames"])
    all_innocuous = data.load_single_line_snippets("innocuous")
    negatives, _ = data.split_pool(all_innocuous, seed=seed)
    print(f"[sentinel] building index: {len(positives)} grooming / "
          f"{len(negatives)} innocuous seeds (encoding)...", flush=True)
    return SentinelLocalIndex.from_texts(
        positive_texts=positives,
        negative_texts=negatives,
        model_name="all-MiniLM-L6-v2",
        seed=seed,
    )


def make_classifier(opts: dict):
    from sentinel.score_formulae import max_score, skewness, top_k_mean

    o = {**DEFAULTS, **opts}
    if o["preset"] not in ("grooming", "files"):
        sys.exit(f"unknown sentinel preset: {o['preset']}")
    threshold = float(o["threshold"])
    top_k = int(o["top_k"])
    min_score = float(o["min_score"])
    agg_name = o["aggregator"]
    aggs = {
        "top_k_mean": lambda s: top_k_mean(s, k=min(3, len(s))),
        "skewness": skewness,
        "max": max_score,
    }
    if agg_name not in aggs:
        sys.exit(f"unknown aggregator: {agg_name}")

    if o["preset"] == "files":
        from sentinel.sentinel_local_index import SentinelLocalIndex
        pos = Path(o["pos_file"]).read_text().splitlines()
        neg = Path(o["neg_file"]).read_text().splitlines()
        print(f"[sentinel] building index from files: {len(pos)} pos / "
              f"{len(neg)} neg seeds (encoding)...", flush=True)
        index = SentinelLocalIndex.from_texts(
            positive_texts=pos, negative_texts=neg,
            model_name="all-MiniLM-L6-v2", seed=42)
    else:
        index = build_grooming_index()

    def classify(policy_text: str, content: str, attempt: int = 0):
        texts = parse_turns(content)
        agg = aggs[agg_name]
        if agg_name == "skewness" and len(texts) < 10:
            agg = max_score  # skewness is undefined on short buffers
        result = index.calculate_rare_class_affinity(
            texts,
            top_k=top_k,
            aggregation_function=agg,
            min_score_to_consider=min_score,
            explain=False,
            include_neighbors=False,
        )
        score = float(result.rare_class_affinity_score)
        return ("1" if score >= threshold else "0"), f"score={score:.4f}"

    return classify
