"""musubilabs/policylm-1.7b — local inference (PyTorch, Apple MPS / CUDA / CPU).

Schema-conditioned safety classifier. This release ships two scoring surfaces
(see policylm-1.7b/inference/policylm_infer.py); vibecheck is a *policy-conditioned*
harness, so we use the **explicit** (custom-policy) surface, which actually
conditions on the policy text we pass. (The other surface, "aegis", scores a
fixed built-in taxonomy and ignores the policy entirely — it would show zero
steerability by construction, so it is not used here.)

Mapping vibecheck -> PolicyLM.score_policy:
  - task_name  = config["explicit_schema_task_name"]  (the calibrated basis)
  - categories = [policy_text]   the whole policy .md as ONE category string.
    This release ships name-only schemas ([D] description slots are rejected),
    so the supported way to carry rule text is inside the category string —
    exactly what the shipped quickstart does.
  - unsafe_score = the (single) category probability
  - pred = unsafe_score >= tau

Threshold: defaults to the model's own calibrated **explicit / balanced** tau
from threshold_manifest.json (0.31 for this release) — the real deployment
decision point. Override with --model-arg threshold=0.5 for a cross-model
apples-to-apples cutoff, or --model-arg operating_point=precision. Because raw
is emitted as "score=<0-1>", any run can be re-thresholded later with rescore.py
WITHOUT re-running the model.

Fail-closed cases (a policy so long it leaves no content window) surface as an
empty prediction with the error in raw, consistent with the harness contract —
they are counted as errors, not silent misses.

Model + weights load lazily on first call. Runs sequentially
(SUPPORTS_CONCURRENCY = False): one local model instance is the bottleneck and
parallel calls would just contend for the one GPU.

Run this adapter with the ISOLATED PolicyLM venv (transformers 4.57.x), not the
shared eval .venv (transformers 5, incompatible with PolicyLM's BidirLM base):

    ../policylm-1.7b/.venv/bin/python eval.py --model policylm --label sh \\
      --policies minimal simple medium full very_long zentropi_official
"""

from __future__ import annotations

import sys
from pathlib import Path

NAME = "PolicyLM-1.7B"
SUPPORTS_CONCURRENCY = False

# eval/models/policylm.py -> eval/ -> vibecheck/ -> vibecheck/policylm-1.7b
DEFAULT_RELEASE_DIR = Path(__file__).resolve().parent.parent.parent / "policylm-1.7b"


def make_classifier(opts: dict):
    release_dir = Path(opts.get("release_dir", DEFAULT_RELEASE_DIR))
    inference_dir = release_dir / "inference"
    if str(inference_dir) not in sys.path:
        sys.path.insert(0, str(inference_dir))
    from policylm_infer import PolicyLM  # noqa: E402

    device = opts.get("device", "auto")
    model = PolicyLM.load(release_dir, device=device)

    mode = opts.get("mode", "explicit")
    operating_point = opts.get("operating_point", "balanced")
    # Default threshold = the model's own calibrated tau for the chosen mode/point.
    threshold = (
        float(opts["threshold"])
        if "threshold" in opts
        else model.tau(mode, operating_point)
    )
    task_name = opts.get("task_name", model.config["explicit_schema_task_name"])

    print(
        f"PolicyLM loaded on {model.device} (max_length {model.max_length}); "
        f"mode={mode} threshold={threshold:.4f} "
        f"({operating_point} tau)"
    )

    def classify(policy_text: str, content: str, attempt: int = 0):
        try:
            result = model.score_policy(
                [content], task_name=task_name, categories=[policy_text]
            )[0]
        except Exception as e:  # fail-closed (e.g. policy leaves no content window)
            return "", f"ERROR: {e}"
        score = result["unsafe_score"]
        return ("1" if score >= threshold else "0"), f"score={score:.4f}"

    return classify
