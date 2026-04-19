#!/usr/bin/env python3
import aws_cdk as cdk
from stacks.infra_stack import InfraStack
from stacks.glue_stack import GlueStack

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

app.synth()
