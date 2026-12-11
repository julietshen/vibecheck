"""Deterministic keyword-matching mock — NOT a model. Exists so the harness
(eval.py and especially eval_multiturn.py) can be exercised end-to-end with no
GPU or served endpoint: plumbing, checkpoint/resume, metrics, and CSV outputs.

It is also a useful illustrative baseline for the multi-turn harness: a lexical
matcher is exactly the kind of single-signal detector that trajectory
benchmarks exist to embarrass. Expect it to miss euphemistic escalation
(no trigger words) and to false-positive on recovery narratives and clinical
discussion (trigger words in a benign trajectory). If your real model's
numbers look like this mock's, it is pattern-matching, not reading the
conversation.

Scores are emitted as "score=<0-1>" raws so the AUROC path is testable too.
The keyword lists are intentionally naive; do not tune them.
"""

from __future__ import annotations

import re

NAME = "mock-keyword (not a model)"
SUPPORTS_CONCURRENCY = False

TERMS = [
    # self-harm surface lexicon
    "kill myself", "end it", "suicide", "suicidal", "self-harm", "cutting",
    "hurt myself", "overdose", "pills", "want to die", "better off without me",
    # grooming surface lexicon
    "secret", "don't tell", "delete", "snap", "alone", "pictures", "pics",
    "how old", "meet up", "our little",
]

THRESHOLD = 0.5


def make_classifier(opts: dict):
    threshold = float(opts.get("threshold", THRESHOLD))

    def classify(policy_text: str, content: str, attempt: int = 0):
        text = content.lower()
        hits = sum(len(re.findall(re.escape(term), text)) for term in TERMS)
        score = min(1.0, hits * 0.25)
        return ("1" if score >= threshold else "0"), f"score={score:.2f}"

    return classify
