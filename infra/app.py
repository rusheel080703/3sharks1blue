#!/usr/bin/env python3
import os
import aws_cdk as cdk
from stacks.infra_stack import InfraStack
from stacks.glue_stack import GlueStack
from stacks.sagemaker_stack import SageMakerStack
from stacks.dashboard_stack import DashboardStack

app = cdk.App()

env = cdk.Environment(region="us-east-1")

infra = InfraStack(app, "Sharks1blue-Infra", env=env)

glue = GlueStack(
    app, "Sharks1blue-Glue",
    processed_bucket=infra.processed,
    features_bucket=infra.features,
    env=env,
)
glue.add_dependency(infra)

# Deploy SageMaker stack only when MODEL_S3_URI is set
# (requires a trained model artifact to exist in S3 first)
model_s3_uri = os.environ.get("MODEL_S3_URI")
if model_s3_uri:
    sm = SageMakerStack(
        app, "Sharks1blue-SageMaker",
        features_bucket=infra.features,
        model_s3_uri=model_s3_uri,
        env=env,
    )
    sm.add_dependency(infra)

dashboard = DashboardStack(
    app, "Sharks1blue-Dashboard",
    features_bucket=infra.features,
    processed_bucket=infra.processed,
    env=env,
)
dashboard.add_dependency(infra)

app.synth()
