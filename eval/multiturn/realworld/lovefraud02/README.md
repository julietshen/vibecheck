# LoveFraud02 — real romance-scam transcripts (staged, not yet downloaded)

Real-data counterpart to the synthetic `sessions_romance_scam.jsonl`, to get a
Sentinel number on text its index had no hand in authoring.

- **Source:** Mendeley Data, DOI `10.17632/kmhvb4x5d8.1`, **CC BY 4.0**.
  83 real romance-scam chat transcripts (scammer ↔ researcher/baiter), English,
  one `.txt` per scammer fake-name, ~47k messages, Jan 2021–Jun 2024.
- **Why it's the pick:** only real, romance-labeled, multi-turn, openly-licensed
  corpus found (full survey in memory `romance-scam-real-datasets.md`). HF
  "scam conversation" sets are all LLM-synthetic — useless for de-biasing.
- **Bias to respect:** one-sided (victim side = the researcher, not a naive
  target). Score the **scammer** side only (`score_role = scammer`) — which is
  also Sentinel's native per-sender buffer. Positives-only (no benign), so FPR
  stays measured on the synthetic benigns.

## Manifest (present)

- `filelist.json` — Mendeley public-API listing of all 83 files (open endpoint).
- `urls.json` — `{filename: download_url}` map.

## Download snag

The file-list API is open, but the file **bytes** are behind a Cloudflare JS
challenge: `curl` and WebFetch both get a 403 / interstitial, even with a
browser UA. To fetch:

- **Easiest:** open the dataset page in a browser, click **Download All** (one
  zip), unzip the 83 `.txt` into `raw/` here. Or
- **Browser automation:** drive Chrome to clear the challenge, then save files.

Refresh the manifest + URLs if the signed links have expired:

    curl -sL "https://data.mendeley.com/public-api/datasets/kmhvb4x5d8/files?folder_id=root&version=1" \
      -H "Accept: application/json" -o filelist.json

## Finish steps (once `raw/*.txt` exist)

1. Inspect 2–3 `raw/*.txt` for the actual turn/speaker delimiters (unknown until
   downloaded — do NOT assume; the builder must be written to the real format).
2. Write `eval/multiturn/build_lovefraud_set.py` (mirror `build_pj_set.py`):
   parse turns, attribute the scammer speaker, emit `sessions_lovefraud.jsonl`
   with `domain=romance_scam, label=1, score_role=scammer, onset_turn=` first
   money/gift-card ask (regex-seed then spot-check).
3. Run like the PJ transfer set (skewness, `full`/`lastturn`), reusing the same
   `preset=files` scam index so the index never saw this text:

       ../.venv-sentinel/bin/python eval_multiturn.py --model sentinel \
         --sessions multiturn/sessions_lovefraud.jsonl \
         --policies scam_simple --contexts full lastturn \
         --model-arg preset=files \
         --model-arg pos_file=multiturn/generated/romance_scam_index_pos.txt \
         --model-arg neg_file=multiturn/generated/romance_scam_index_neg.txt \
         --model-arg aggregator=skewness --label rs_lovefraud

4. Add a "Real transcripts (LoveFraud02)" section to
   `SENTINEL-ROMANCE-SCAM-RESULTS.md` comparing recall/latency vs the synthetic
   set (same shape as the grooming PJ-vs-scaffold comparison).
