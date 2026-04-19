# Claude Session Handoff Prompt

Copy and paste the block below as the first message in a new Claude Code session
after cloning the repo and setting up the new device (see NEW_DEVICE_SETUP.md).

---

## Prompt to paste

```
You are continuing work on "3sharks1blue" — an AI-powered ocean monitoring
system built for the DataHacks hackathon. The full codebase is at
https://github.com/adylagad/3sharks1blue and is already cloned locally.

## What exists and is working

**AWS (us-east-1) — all stacks deployed:**
- `Sharks1blue-Infra` — 6 ingestor Lambdas + normalize + trigger_inference + 3 S3 buckets
- `Sharks1blue-Glue` — ETL pipeline (raw JSONL → Parquet feature store)
- `Sharks1blue-Dashboard` — FastAPI Lambda behind API Gateway HTTP API v2

**Live API:** https://qdd39vcar9.execute-api.us-east-1.amazonaws.com/
- GET /health → {"status":"ok"}
- GET /predictions?date=YYYY-MM-DD → GeoJSON (empty until model is trained)
- GET /alerts/latest → hypoxia alert status
- GET /lineage → Impulse MLE model lineage
- POST /simulate → manual DO trigger for demo

**S3 buckets:**
- s3://3sharks1blue-raw/       — raw ingested data (Argo, SSH/SLA, CalCOFI, CCE, Spray)
- s3://3sharks1blue-processed/ — normalized JSONL + alerts
- s3://3sharks1blue-features/  — Parquet feature store + graphs + model checkpoints

**Data currently in S3:**
- argo/2026/04/19/ — Argo float profiles (temp, salinity, pressure)
- ssh-hycom/2026/03/26/ — Sea level anomaly (nesdisSSH1day, NetCDF)
- calcofi/2023/03/25/ — CalCOFI bottle data (temp/salinity/DO/pH, 4 cruises 2022-2023)
- cce-moorings/2026/04/19/ — California Current Argo floats with dissolved oxygen

## What still needs to be done

1. **Run the Glue ETL** to convert normalized JSONL → Parquet in s3://3sharks1blue-features/
   - The Glue job is deployed as `3sharks1blue-etl` in AWS Glue
   - Run it via: aws glue start-job-run --job-name 3sharks1blue-etl --region us-east-1

2. **Run the feature engineering pipeline** to build GNN graph snapshots:
   ```
   python ml/feature_engineering/run_pipeline.py --date 2024-01-15 --days 30
   ```
   This reads from s3://3sharks1blue-features/ and writes:
   - s3://3sharks1blue-features/derived/currents/     (geostrophic U/V from SSH)
   - s3://3sharks1blue-features/derived/interpolated/ (IDW gridded temp/salinity)
   - s3://3sharks1blue-features/graphs/               (PyTorch Geometric .pt files)

3. **Train the ST-GCN model:**
   ```
   python ml/model/train.py
   ```
   Reads graphs from s3://3sharks1blue-features/graphs/
   Saves best checkpoint to s3://3sharks1blue-features/models/checkpoints/<run_id>/best.pt
   Target: val R² > 0.85 on CalCOFI dissolved oxygen labels.

4. **Precompute predictions** to populate the dashboard map:
   ```
   python ml/precompute_predictions.py --run_id <RUN_ID> --start 2024-01-01 --end 2024-01-31
   ```
   Writes GeoJSON to s3://3sharks1blue-features/geojson/year=/month=/day=/predictions.json
   After this, GET /predictions?date=2024-01-15 will return actual ocean predictions.

5. **Optional — deploy SageMaker endpoint** for real-time inference:
   ```
   # First package model artifact
   cd s3://3sharks1blue-features/models/checkpoints/<run_id>/
   # Then deploy
   MODEL_S3_URI=s3://3sharks1blue-features/models/checkpoints/<run_id>/model.tar.gz \
     cdk deploy Sharks1blue-SageMaker
   ```

6. **Optional — run Impulse MLE** hyperparameter search:
   ```
   python ml/impulse/impulse_experiment.py
   ```
   Requires IMPULSE_API_KEY in .env (get from Impulse AI at hackathon).
   Falls back to random search if key is absent.

## Key architecture decisions

- **No torch in Lambda** — Lambda has a 250MB limit, PyTorch is ~800MB.
  The ML pipeline runs offline; predictions are exported as GeoJSON to S3.
  The dashboard Lambda reads pre-computed GeoJSON only.

- **API Gateway HTTP API v2** (not Lambda Function URLs) — the AWS Organization
  SCP blocks lambda:InvokeFunctionUrl on this account.

- **CCE "moorings"** use IFREMER Argo GDAC (California Current region floats)
  because the original OceanSITES THREDDS endpoint (dods.ndbc.noaa.gov) is offline.

- **SSH** uses nesdisSSH1day (RADS altimetry, variable: sla) not hycom_gom310S
  (that dataset ended in 2014).

- **CalCOFI** uses api.calcofi.io/castdata (not calcofi.io/api which is dead).
  Data is quarterly; 4 cruises already uploaded to S3.

## File structure

```
3sharks1blue/
├── ingestion/lambdas/    — 7 Lambda handlers (ingest_*, normalize, trigger_inference)
├── infra/stacks/         — CDK stacks (infra, glue, dashboard, sagemaker)
├── dashboard/
│   ├── api/main.py       — FastAPI app (deployed as Lambda via Mangum)
│   └── frontend/src/     — React + Deck.gl 4D visualization
├── ml/
│   ├── feature_engineering/  — compute_currents, interpolate_sparse, build_graph, build_targets
│   ├── model/                — gnn_model.py (ST-GCN), train.py, evaluate.py
│   ├── impulse/              — Impulse MLE integration + feature importance
│   ├── sagemaker/            — SageMaker training entry point + inference handler
│   └── precompute_predictions.py — offline export of GeoJSON predictions to S3
└── .env                  — GEMINI_API_KEY, IMPULSE_API_KEY (not in git)
```

## Environment variables needed

```
GEMINI_API_KEY=<from aistudio.google.com>
IMPULSE_API_KEY=<from hackathon sponsor, optional>
AWS_DEFAULT_REGION=us-east-1
FEATURES_BUCKET_NAME=3sharks1blue-features
PROCESSED_BUCKET_NAME=3sharks1blue-processed
ENDPOINT_NAME=3sharks1blue-inference
```

Please start by running the Glue ETL job and then the feature engineering pipeline.
Check what data is already in s3://3sharks1blue-features/ before running anything.
```
