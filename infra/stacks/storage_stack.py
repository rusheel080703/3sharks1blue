from aws_cdk import (
    Stack,
    RemovalPolicy,
    Duration,
    aws_s3 as s3,
)
from constructs import Construct


class StorageStack(Stack):
    def __init__(self, scope: Construct, construct_id: str, **kwargs):
        super().__init__(scope, construct_id, **kwargs)

        common = dict(
            removal_policy=RemovalPolicy.RETAIN,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            encryption=s3.BucketEncryption.S3_MANAGED,
            versioned=False,
        )

        # Raw ingested files — one prefix per source, partitioned by date
        self.raw = s3.Bucket(self, "RawBucket", bucket_name="3sharks1blue-raw", **common)

        # Normalized JSON records — partitioned by source=<name>/YYYY/MM/DD/
        self.processed = s3.Bucket(self, "ProcessedBucket", bucket_name="3sharks1blue-processed", **common)

        # Model-ready Parquet — written by Glue ETL, consumed by SageMaker
        self.features = s3.Bucket(self, "FeaturesBucket", bucket_name="3sharks1blue-features", **common)

        # Move raw files to Infrequent Access after 30 days, Glacier after 90
        for bucket in (self.raw, self.processed):
            bucket.add_lifecycle_rule(
                transitions=[
                    s3.Transition(storage_class=s3.StorageClass.INFREQUENT_ACCESS, transition_after=Duration.days(30)),
                    s3.Transition(storage_class=s3.StorageClass.GLACIER, transition_after=Duration.days(90)),
                ]
            )
