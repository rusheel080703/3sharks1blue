#!/usr/bin/env python3
import aws_cdk as cdk
from stacks.storage_stack import StorageStack
from stacks.streaming_stack import StreamingStack
from stacks.lambda_stack import LambdaStack
from stacks.glue_stack import GlueStack

app = cdk.App()

env = cdk.Environment(region="us-east-1")

storage = StorageStack(app, "3sharks1blue-Storage", env=env)
streaming = StreamingStack(app, "3sharks1blue-Streaming", env=env)
lambdas = LambdaStack(
    app, "3sharks1blue-Lambdas",
    raw_bucket=storage.raw,
    processed_bucket=storage.processed,
    stream=streaming.stream,
    env=env,
)
glue = GlueStack(
    app, "3sharks1blue-Glue",
    processed_bucket=storage.processed,
    features_bucket=storage.features,
    env=env,
)

# Explicit dependency ordering
lambdas.add_dependency(storage)
lambdas.add_dependency(streaming)
glue.add_dependency(storage)

app.synth()
