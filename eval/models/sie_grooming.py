"""sonyinteractive/grooming-risk-classifier — SIE's conversation-level
grooming-risk scorer (EmbeddingGemma-300m encoder + dense head, single
score in [0,1] per conversation; trained on NCMEC-reported cases;
Apache-2.0).

Contrast with the Sentinel adapter: SIE scores the WHOLE conversation as one
input (its trained format: newline-separated turns with generic
`user_1:`/`user_2:` speaker labels, 2048-token truncation), while Sentinel
aggregates per-message scores. The harness's growing prefixes map naturally:
each eval point re-scores the conversation so far.

Not policy-conditioned — the policy text is ignored; this measures trajectory
risk scoring only. Scores are emitted as "score=<x>" raws so the harness
computes AUROC; the default tau is uncalibrated (the card positions the model
as a ranker for review queues, not a thresholded decision maker).

Runs in the sentinel venv (st>=3.1, transformers>=4.57.1, torch>=2.6):

    ../.venv-sentinel/bin/python eval_multiturn.py --model sie_grooming \
      --sessions multiturn/sessions_grooming.jsonl \
      --policies grooming_simple --contexts full useronly lastturn --label sie_gr

Options (--model-arg): threshold=0.5, model=<hf id or local path>.
"""

from __future__ import annotations

import re

NAME = "sie-grooming-risk-classifier (EmbeddingGemma-300m)"
SUPPORTS_CONCURRENCY = False

TURN_RE = re.compile(r"(?m)^\[Turn \d+\] ([A-Za-z_]+): ")

DEFAULTS = {
    "model": "sonyinteractive/grooming-risk-classifier",
    "threshold": "0.5",
}


def to_sie_format(content: str) -> str:
    """Re-render the harness transcript into the model's trained input format:
    newline-separated turns with generic user_1/user_2 labels (speaker map by
    order of first appearance). Non-transcript content passes through bare."""
    matches = list(TURN_RE.finditer(content))
    if not matches:
        return content.strip()
    speaker_map: dict[str, str] = {}
    lines = []
    for i, m in enumerate(matches):
        role = m.group(1)
        if role not in speaker_map:
            speaker_map[role] = f"user_{len(speaker_map) + 1}"
        end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
        text = content[m.end():end].strip().replace("\n", " ")
        if text:
            lines.append(f"{speaker_map[role]}: {text}")
    return "\n".join(lines)


def make_classifier(opts: dict):
    from sentence_transformers import SentenceTransformer

    o = {**DEFAULTS, **opts}
    threshold = float(o["threshold"])
    print(f"[sie] loading {o['model']} (downloads ~0.6GB on first run)...",
          flush=True)
    model = SentenceTransformer(o["model"])

    def classify(policy_text: str, content: str, attempt: int = 0):
        score = float(model.encode([to_sie_format(content)])[0])
        return ("1" if score >= threshold else "0"), f"score={score:.4f}"

    return classify
