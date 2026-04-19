# New Device Setup — 3sharks1blue

Everything needed to get the full project running on a new machine, connected to the existing AWS deployment.

---

## What's Already Live (Don't Recreate)

| Resource | Details |
|----------|---------|
| **API** | `https://qdd39vcar9.execute-api.us-east-1.amazonaws.com/` |
| **Raw data** | `s3://3sharks1blue-raw/` (Argo, SSH, CalCOFI, CCE, Spray) |
| **Processed** | `s3://3sharks1blue-processed/normalized/` |
| **Features** | `s3://3sharks1blue-features/` |
| **CloudFormation stacks** | `Sharks1blue-Infra`, `Sharks1blue-Glue`, `Sharks1blue-Dashboard` |
| **Lambda functions** | ingest_argo, ingest_ssh, ingest_cce, ingest_calcofi, ingest_spray, normalize, trigger_inference, dashboard-api |
| **GitHub** | `https://github.com/adylagad/3sharks1blue` |

---

## Step 1 — Install Prerequisites

```bash
# macOS (Homebrew)
brew install python@3.12 node awscli git

# Python AWS CDK
pip3 install aws-cdk-lib constructs

# Node CDK CLI
npm install -g aws-cdk

# Verify
python3 --version    # 3.12+
node --version       # 18+
cdk --version        # 2.x
aws --version
```

---

## Step 2 — AWS Credentials

```bash
aws configure
# AWS Access Key ID:     <your key>
# AWS Secret Access Key: <your secret>
# Default region:        us-east-1
# Default output format: json
```

Verify access:
```bash
aws s3 ls s3://3sharks1blue-raw/ --region us-east-1
```

---

## Step 3 — Clone the Repo

```bash
git clone https://github.com/adylagad/3sharks1blue.git
cd 3sharks1blue
```

---

## Step 4 — Python Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate

# CDK infra deps
pip install aws-cdk-lib constructs

# ML pipeline deps (for feature engineering + model training)
pip install -r ml/requirements-ml.txt
```

---

## Step 5 — Environment Variables

Create `.env` in the project root:

```bash
cat > .env <<'EOF'
GEMINI_API_KEY=<your_gemini_api_key>
IMPULSE_API_KEY=<impulse_key_if_available>
AWS_DEFAULT_REGION=us-east-1
EOF
```

Get a Gemini API key at: https://aistudio.google.com/app/apikey

---

## Step 6 — Run the Dashboard Frontend Locally

```bash
cd dashboard/frontend
npm install
REACT_APP_API_URL=https://qdd39vcar9.execute-api.us-east-1.amazonaws.com npm start
# Opens at http://localhost:3000
```

Or serve the pre-built version:
```bash
npm run build
python3 -m http.server 3001 --directory build
# Opens at http://localhost:3001
```

---

## Step 7 — Run the API Locally (Optional)

```bash
cd dashboard/api
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
# API at http://localhost:8000
```

Set env vars for local run:
```bash
export FEATURES_BUCKET_NAME=3sharks1blue-features
export PROCESSED_BUCKET_NAME=3sharks1blue-processed
export ENDPOINT_NAME=3sharks1blue-inference
export GEMINI_API_KEY=<your_key>
```

---

## Step 8 — CDK (Only if Redeploying Infrastructure)

> **Skip this if the AWS stacks are already live** — the existing deployment is fully functional.

```bash
cd infra
source ../.venv/bin/activate
cdk bootstrap aws://ACCOUNT_ID/us-east-1   # only needed once per account
cdk deploy Sharks1blue-Infra
cdk deploy Sharks1blue-Glue
cdk deploy Sharks1blue-Dashboard
```

To deploy SageMaker endpoint after training a model:
```bash
MODEL_S3_URI=s3://3sharks1blue-features/models/checkpoints/RUN_ID/model.tar.gz \
  cdk deploy Sharks1blue-SageMaker
```

---

## Step 9 — Lambda Dependency Packaging (Only if Changing API Code)

The Lambda needs Linux x86_64 binaries (not macOS):

```bash
cd dashboard/api
pip install \
  --platform manylinux2014_x86_64 \
  --target . \
  --python-version 3.12 \
  --only-binary=:all: \
  -r requirements.txt
cd ../..
cd infra && cdk deploy Sharks1blue-Dashboard
```

---

## Step 10 — Run the ML Pipeline

### Feature Engineering (requires data in S3 first)

```bash
source .venv/bin/activate
python ml/feature_engineering/run_pipeline.py --date 2024-01-15 --days 30
```

### Model Training

```bash
python ml/model/train.py \
  --data_path s3://3sharks1blue-features/graphs/ \
  --output_path s3://3sharks1blue-features/models/checkpoints/
```

### Precompute Predictions (populate dashboard map)

```bash
python ml/precompute_predictions.py \
  --run_id <RUN_ID_FROM_TRAINING> \
  --start 2024-01-01 \
  --end 2024-01-31
```

After this runs, `GET /predictions?date=2024-01-15` will return GeoJSON data and the map will show predictions.

---

## Current Data in S3

```
s3://3sharks1blue-raw/
├── argo/2026/04/19/         ← Argo float profiles (JSON, hourly)
├── ssh-hycom/2026/03/26/    ← Sea level anomaly + geostrophic currents (NetCDF)
├── calcofi/2023/03/25/      ← CalCOFI bottle casts (JSON, quarterly)
├── cce-moorings/2026/04/19/ ← CCE region Argo floats with DO (JSONL, 6-hourly)
└── normalized/              ← Normalized JSONL output from normalize Lambda
```

---

## Verify Everything is Working

```bash
# API health
curl https://qdd39vcar9.execute-api.us-east-1.amazonaws.com/health

# Latest alert status
curl https://qdd39vcar9.execute-api.us-east-1.amazonaws.com/alerts/latest

# Check Lambda invocations (all 5 ingestors + normalize)
aws lambda list-functions --region us-east-1 \
  --query "Functions[?contains(FunctionName,'Sharks')].FunctionName" \
  --output table

# Check raw data
aws s3 ls s3://3sharks1blue-raw/ --recursive --human-readable
```

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `ModuleNotFoundError: aws_cdk` | Run `pip install aws-cdk-lib constructs` in venv |
| Lambda returns 403 | Check API Gateway URL — Lambda Function URLs are blocked by org SCP, use API GW |
| Lambda import error (`pydantic_core`) | Reinstall with `--platform manylinux2014_x86_64 --only-binary=:all:` |
| CalCOFI Lambda returns `stored: []` | Data only updates quarterly; existing cruise data is already in S3 |
| SSH Lambda 404 | `nesdisSSH1day` dataset lags ~3 weeks; Lambda auto-fetches latest available date |
