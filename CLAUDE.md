# 3sharks1blue: The Autonomous Ocean Oracle

Hackathon project. AI-powered ocean monitoring and prediction system.

## Architecture Overview

```
Data Sources → AWS Ingestion Layer → ML Inference → Action & Deployment
```

### Data Sources
- **Argo Floats** - subsurface ocean float network
- **CelCOPI** - satellite oceanography data
- **SSH Gulf of Mexico** - sea surface height measurements
- **Spray Gliders** - autonomous underwater gliders
- **CCE Mooring** - California Current Ecosystem moorings

### AWS Ingestion Layer
| Service | Role |
|---------|------|
| **AWS Kinesis** | Real-time data streams from ocean sensors |
| **AWS Lambda** | Triggered processing / data normalization |
| **Amazon S3** | Data archiving and feature store |
| **AWS Glue** | ETL & data validation pipelines |

### ML Layer
| Service | Role |
|---------|------|
| **Vertex AI / AWS SageMaker** | Model training and evaluation |
| **Custom Transformer/DNN** | Ocean anomaly detection model |
| **Impulse MLE Agent** | Autonomous ML orchestrator |

### Deployment Layer
| Service | Role |
|---------|------|
| **AWS SageMaker Endpoint** | Production ML inference API |
| **Gemini API** | Natural language generation for reports |
| **Command Console** | Real-time zone-based alert dashboard |

## MCP Servers Connected

| Server | Purpose | Status |
|--------|---------|--------|
| `filesystem` | Read/write project files | Ready |
| `fetch` | Call ocean data APIs, Gemini API | Ready |
| `github` | Version control | Needs PAT |
| `aws-docs` | AWS documentation lookup | Ready |
| `aws-serverless` | Lambda deploy & invoke | Needs AWS creds |
| `aws-s3` | S3 bucket operations | Needs AWS creds |
| `aws-cdk` | Infrastructure-as-code | Ready |
| `aws-cloudwatch` | Logs and monitoring | Needs AWS creds |

## Setup Required Before Building

### 1. AWS Credentials
```bash
aws configure
# Enter: Access Key, Secret Key, Region (us-east-1), output format (json)
```

### 2. GitHub PAT
Edit `.claude/settings.json` → replace `REPLACE_WITH_YOUR_GITHUB_PAT`

### 3. Initialize Git
```bash
git init
git remote add origin <your-repo-url>
```

## Key Data APIs (no auth required)
- Argo: `https://argovis.colorado.edu/`
- NOAA CoastWatch (SSH/SST data)
- ERDDAP servers for mooring/glider data

## Project Structure (to build)
```
3sharks1blue/
├── ingestion/          # Kinesis + Lambda data ingestion
├── processing/         # Glue ETL jobs
├── ml/                 # Model training (SageMaker/Vertex AI)
├── inference/          # SageMaker endpoint
├── api/                # Backend API layer
├── dashboard/          # Command console UI
├── infra/              # CDK infrastructure-as-code
└── notebooks/          # EDA and prototyping
```
