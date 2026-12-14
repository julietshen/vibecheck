#!/usr/bin/env bash
# Full PolicyLM-1.7B eval matrix, reproducing Shieldstral's text-domain runs.
# PolicyLM is text-only, so the multimodal image sets are intentionally skipped.
# Run from eval/ with the isolated PolicyLM venv.
set -euo pipefail
PY=../policylm-1.7b/.venv/bin/python

run () {  # run <label> <test-set> <policies...>
  local label="$1" testset="$2"; shift 2
  echo "=================================================================="
  echo ">>> RUN label=$label  testset=$testset  policies=$*"
  echo "=================================================================="
  $PY eval.py --model policylm --label "$label" --test-set "$testset" --policies "$@"
}

# --- core sweeps ---
run sh         test_set.csv                              minimal simple medium full very_long zentropi_official
run sex        sexual_content_eval/test_set.csv          sexual_content_minimal sexual_content_simple sexual_content_medium sexual_content_zentropi_long sexual_content_oai sexual_content_oai_adapted sexual_content_very_long
run scam       scam_eval/test_set_scam.csv               scam_minimal scam_simple scam_full
run scamall    scam_eval/test_set_spam.csv               scam_minimal scam_simple scam_full scam_spam_inclusive
run nonenglish scam_eval/test_set_nonenglish.csv         scam_simple scam_full

# --- robustness readouts (paired policies in one sweep) ---
run sh_steer      test_set.csv                           simple selfharm_inverted
run sh_offtopic   test_set.csv                           simple violent_extremism_offtopic
run sex_steer     sexual_content_eval/test_set.csv       sexual_content_simple sexual_content_inverted
run sex_offtopic  sexual_content_eval/test_set.csv       sexual_content_simple violent_extremism_offtopic
run strictness    sexual_content_eval/test_set.csv       sexual_content_lenient sexual_content_simple sexual_content_strict
run kink_variants sexual_content_eval/kink_carveout_set.csv sexual_content_simple sexual_content_kink_carveout sexual_content_kink_carveout_plain sexual_content_kink_flagonly

echo "ALL POLICYLM RUNS COMPLETE"
