# LoveFraud02 — real romance-scam transcripts (downloaded + run)

Real-data counterpart to the synthetic `sessions_romance_scam.jsonl`: a Sentinel
number on romance-fraud text its index had no hand in authoring. Results:
`../../SENTINEL-ROMANCE-SCAM-RESULTS.md` ("Real transcripts (LoveFraud02)").

- **Source:** Mendeley Data, DOI `10.17632/kmhvb4x5d8.1`, **CC BY 4.0**.
  83 real romance-scam chat transcripts (scammer ↔ researcher/baiter), English,
  one `.txt` per scammer fake-name, ~47k messages, Jan 2021–Jun 2024.
- **Format:** speaker-label line on its own (`PFB`/`PBF` = the author playing the
  victim; the scammer is a persona label like `Oilrigger01`, `Doc01`, `Gen15`,
  `Eng08`), message on the following line(s), blank line between turns.
- **Bias respected:** one-sided (victim side = the researcher), so scored
  **scammer** side only (Sentinel's native per-sender buffer). Positives-only
  (no benign), so FPR stays on the synthetic benigns.

## What's tracked vs regenerable

- Tracked: `filelist.json`, `urls.json` (the Mendeley manifest), this README.
- **Not tracked** (gitignored, regenerable — like the PJ/CGA external corpora):
  `raw/*.txt` (the 5.5 MB corpus) and `../../sessions_lovefraud.jsonl` (built
  from it, contains the full real transcripts).

## Regenerate from scratch

1. Download the corpus. The file bytes sit behind a Cloudflare JS challenge
   (plain `curl`/WebFetch get a 403), but the **"Download All" zip endpoint**
   clears it in a browser session:

       # in a browser logged past the Cloudflare challenge on data.mendeley.com:
       https://data.mendeley.com/public-api/zip/kmhvb4x5d8/download/1

   Unzip the 83 `.txt` into `raw/`. (Or open the dataset page and click
   "Download All 1.79 MB".) Refresh the manifest if the signed links expired:

       curl -sL "https://data.mendeley.com/public-api/datasets/kmhvb4x5d8/files?folder_id=root&version=1" \
         -H "Accept: application/json" -o filelist.json

2. Build the sessions and run Sentinel (from `eval/multiturn/` and `eval/`):

       python build_lovefraud_set.py --eval-points 12        # -> sessions_lovefraud.jsonl
       cd .. && G=multiturn/generated && ../.venv-sentinel/bin/python eval_multiturn.py \
         --model sentinel --sessions multiturn/sessions_lovefraud.jsonl \
         --policies scam_simple --contexts full lastturn \
         --model-arg preset=files \
         --model-arg pos_file=$G/romance_scam_index_pos.txt \
         --model-arg neg_file=$G/romance_scam_index_neg.txt \
         --model-arg aggregator=skewness --label lf_real
