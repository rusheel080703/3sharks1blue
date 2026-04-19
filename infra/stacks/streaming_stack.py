from aws_cdk import (
    Stack,
    Duration,
    aws_kinesis as kinesis,
)
from constructs import Construct


class StreamingStack(Stack):
    def __init__(self, scope: Construct, construct_id: str, **kwargs):
        super().__init__(scope, construct_id, **kwargs)

        # Single stream for all real-time sources (Argo + Spray)
        # 2 shards → up to 2 MB/s ingest, sufficient for hackathon
        self.stream = kinesis.Stream(
            self,
            "OceanRealtimeStream",
            stream_name="ocean-realtime",
            shard_count=2,
            retention_period=Duration.hours(24),
        )
