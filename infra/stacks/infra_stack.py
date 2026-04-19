"""
Combined infra stack: S3 buckets + all Lambda functions.
All ingestors write directly to S3 (no Kinesis — not subscribed on this account).
"""
from pathlib import Path
from aws_cdk import (
    Stack,
    Duration,
    RemovalPolicy,
    aws_s3 as s3,
    aws_s3_notifications as s3n,
    aws_lambda as _lambda,
    aws_events as events,
    aws_events_targets as targets,
)
from constructs import Construct

LAMBDA_ROOT = Path(__file__).parents[2] / "ingestion" / "lambdas"


def _python_fn(scope, fn_id: str, handler_dir: str, env: dict, timeout=120) -> _lambda.Function:
    return _lambda.Function(
        scope,
        fn_id,
        runtime=_lambda.Runtime.PYTHON_3_12,
        code=_lambda.Code.from_asset(str(LAMBDA_ROOT / handler_dir)),
        handler="handler.handler",
        environment=env,
        timeout=Duration.seconds(timeout),
        memory_size=512,
    )


class InfraStack(Stack):
    def __init__(self, scope: Construct, construct_id: str, **kwargs):
        super().__init__(scope, construct_id, **kwargs)

        bucket_cfg = dict(
            removal_policy=RemovalPolicy.RETAIN,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            encryption=s3.BucketEncryption.S3_MANAGED,
        )

        # ── S3 Buckets ────────────────────────────────────────────────────────
        self.raw = s3.Bucket(self, "RawBucket", bucket_name="3sharks1blue-raw", **bucket_cfg)
        self.processed = s3.Bucket(self, "ProcessedBucket", bucket_name="3sharks1blue-processed", **bucket_cfg)
        self.features = s3.Bucket(self, "FeaturesBucket", bucket_name="3sharks1blue-features", **bucket_cfg)

        for bucket in (self.raw, self.processed):
            bucket.add_lifecycle_rule(transitions=[
                s3.Transition(storage_class=s3.StorageClass.INFREQUENT_ACCESS, transition_after=Duration.days(30)),
                s3.Transition(storage_class=s3.StorageClass.GLACIER, transition_after=Duration.days(90)),
            ])

        raw_env = {"RAW_BUCKET_NAME": self.raw.bucket_name}

        # ── Lambda: ingest_argo (hourly) ──────────────────────────────────────
        fn_argo = _python_fn(self, "IngestArgo", "ingest_argo", env=raw_env)
        self.raw.grant_put(fn_argo)
        events.Rule(self, "ArgoSchedule",
            schedule=events.Schedule.rate(Duration.hours(1)),
        ).add_target(targets.LambdaFunction(fn_argo))

        # ── Lambda: ingest_ssh (daily 06:00 UTC) ──────────────────────────────
        fn_ssh = _python_fn(self, "IngestSSH", "ingest_ssh", env=raw_env, timeout=180)
        self.raw.grant_put(fn_ssh)
        events.Rule(self, "SSHSchedule",
            schedule=events.Schedule.cron(hour="6", minute="0"),
        ).add_target(targets.LambdaFunction(fn_ssh))

        # ── Lambda: ingest_spray (every 6h) ──────────────────────────────────
        fn_spray = _python_fn(self, "IngestSpray", "ingest_spray", env=raw_env, timeout=180)
        self.raw.grant_put(fn_spray)
        events.Rule(self, "SpraySchedule",
            schedule=events.Schedule.rate(Duration.hours(6)),
        ).add_target(targets.LambdaFunction(fn_spray))

        # ── Lambda: ingest_calcofi (daily) ────────────────────────────────────
        fn_calcofi = _python_fn(self, "IngestCalCOFI", "ingest_calcofi", env=raw_env)
        self.raw.grant_put(fn_calcofi)
        events.Rule(self, "CalCOFISchedule",
            schedule=events.Schedule.rate(Duration.days(1)),
        ).add_target(targets.LambdaFunction(fn_calcofi))

        # ── Lambda: ingest_cce (every 6h) ────────────────────────────────────
        fn_cce = _python_fn(self, "IngestCCE", "ingest_cce", env=raw_env, timeout=180)
        self.raw.grant_put(fn_cce)
        events.Rule(self, "CCESchedule",
            schedule=events.Schedule.rate(Duration.hours(6)),
        ).add_target(targets.LambdaFunction(fn_cce))

        # ── Lambda: trigger_inference (invoked by normalize, not S3 directly) ──
        # S3 can't have two overlapping OBJECT_CREATED rules on the same bucket,
        # so normalize invokes trigger_inference via Lambda.invoke() for CCE files.
        from aws_cdk import aws_iam as iam
        fn_trigger = _python_fn(self, "TriggerInference", "trigger_inference",
            env={
                "ENDPOINT_NAME": "3sharks1blue-inference",
                "FEATURES_BUCKET_NAME": self.features.bucket_name,
                "PROCESSED_BUCKET_NAME": self.processed.bucket_name,
            },
            timeout=120,
        )
        self.raw.grant_read(fn_trigger)
        self.features.grant_read(fn_trigger)
        self.processed.grant_put(fn_trigger)
        fn_trigger.add_to_role_policy(
            iam.PolicyStatement(
                actions=["sagemaker:InvokeEndpoint"],
                resources=["*"],
            )
        )

        # ── Lambda: normalize (S3-triggered, invokes trigger for CCE files) ───
        fn_normalize = _python_fn(self, "Normalize", "normalize",
            env={
                "PROCESSED_BUCKET_NAME": self.processed.bucket_name,
                "TRIGGER_INFERENCE_FUNCTION_NAME": fn_trigger.function_name,
            },
            timeout=300,
        )
        self.raw.grant_read(fn_normalize)
        self.processed.grant_put(fn_normalize)
        # Allow normalize to invoke trigger_inference
        fn_trigger.grant_invoke(fn_normalize)
        self.raw.add_event_notification(
            s3.EventType.OBJECT_CREATED,
            s3n.LambdaDestination(fn_normalize),
        )
