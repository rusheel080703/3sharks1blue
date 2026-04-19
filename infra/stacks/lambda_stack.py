from pathlib import Path
from aws_cdk import (
    Stack,
    Duration,
    aws_lambda as _lambda,
    aws_events as events,
    aws_events_targets as targets,
    aws_s3_notifications as s3n,
    aws_iam as iam,
)
from constructs import Construct

LAMBDA_ROOT = Path(__file__).parents[2] / "ingestion" / "lambdas"


def _python_fn(scope, fn_id: str, handler_dir: str, handler: str, env: dict, timeout=60) -> _lambda.Function:
    return _lambda.Function(
        scope,
        fn_id,
        runtime=_lambda.Runtime.PYTHON_3_12,
        code=_lambda.Code.from_asset(
            str(LAMBDA_ROOT / handler_dir),
            bundling={
                "image": _lambda.Runtime.PYTHON_3_12.bundling_image,
                "command": [
                    "bash", "-c",
                    "pip install -r requirements.txt -t /asset-output && cp -r . /asset-output",
                ],
            },
        ),
        handler=f"handler.handler",
        environment=env,
        timeout=Duration.seconds(timeout),
        memory_size=512,
    )


class LambdaStack(Stack):
    def __init__(self, scope, construct_id: str, raw_bucket, processed_bucket, stream, **kwargs):
        super().__init__(scope, construct_id, **kwargs)

        # ── ingest_argo ───────────────────────────────────────────────────────
        fn_argo = _python_fn(self, "IngestArgo", "ingest_argo", "handler.handler",
            env={"KINESIS_STREAM_NAME": stream.stream_name}, timeout=120)
        stream.grant_write(fn_argo)
        events.Rule(self, "ArgoSchedule",
            schedule=events.Schedule.rate(Duration.hours(1)),
        ).add_target(targets.LambdaFunction(fn_argo))

        # ── ingest_ssh ────────────────────────────────────────────────────────
        fn_ssh = _python_fn(self, "IngestSSH", "ingest_ssh", "handler.handler",
            env={"RAW_BUCKET_NAME": raw_bucket.bucket_name}, timeout=180)
        raw_bucket.grant_put(fn_ssh)
        events.Rule(self, "SSHSchedule",
            schedule=events.Schedule.cron(hour="6", minute="0"),
        ).add_target(targets.LambdaFunction(fn_ssh))

        # ── ingest_spray ──────────────────────────────────────────────────────
        fn_spray = _python_fn(self, "IngestSpray", "ingest_spray", "handler.handler",
            env={"KINESIS_STREAM_NAME": stream.stream_name}, timeout=180)
        stream.grant_write(fn_spray)
        events.Rule(self, "SpraySchedule",
            schedule=events.Schedule.rate(Duration.hours(6)),
        ).add_target(targets.LambdaFunction(fn_spray))

        # ── ingest_calcofi ────────────────────────────────────────────────────
        fn_calcofi = _python_fn(self, "IngestCalCOFI", "ingest_calcofi", "handler.handler",
            env={"RAW_BUCKET_NAME": raw_bucket.bucket_name}, timeout=120)
        raw_bucket.grant_put(fn_calcofi)
        events.Rule(self, "CalCOFISchedule",
            schedule=events.Schedule.rate(Duration.days(1)),
        ).add_target(targets.LambdaFunction(fn_calcofi))

        # ── ingest_cce ────────────────────────────────────────────────────────
        fn_cce = _python_fn(self, "IngestCCE", "ingest_cce", "handler.handler",
            env={"RAW_BUCKET_NAME": raw_bucket.bucket_name}, timeout=180)
        raw_bucket.grant_put(fn_cce)
        events.Rule(self, "CCESchedule",
            schedule=events.Schedule.rate(Duration.hours(6)),
        ).add_target(targets.LambdaFunction(fn_cce))

        # ── normalize (S3-triggered) ──────────────────────────────────────────
        fn_normalize = _python_fn(self, "Normalize", "normalize", "handler.handler",
            env={"PROCESSED_BUCKET_NAME": processed_bucket.bucket_name}, timeout=300)
        raw_bucket.grant_read(fn_normalize)
        processed_bucket.grant_put(fn_normalize)
        raw_bucket.add_event_notification(
            _lambda.EventType.OBJECT_CREATED,
            s3n.LambdaDestination(fn_normalize),
        )
