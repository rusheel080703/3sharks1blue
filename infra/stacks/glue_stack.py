from pathlib import Path
from aws_cdk import (
    Stack,
    aws_glue as glue,
    aws_iam as iam,
    aws_s3_assets as s3_assets,
)
from constructs import Construct

GLUE_SCRIPT = Path(__file__).parents[2] / "ingestion" / "glue" / "etl_job.py"


class GlueStack(Stack):
    def __init__(self, scope, construct_id: str, processed_bucket, features_bucket, **kwargs):
        super().__init__(scope, construct_id, **kwargs)

        # IAM role for Glue
        role = iam.Role(self, "GlueRole",
            assumed_by=iam.ServicePrincipal("glue.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name("service-role/AWSGlueServiceRole"),
            ],
        )
        processed_bucket.grant_read(role)
        features_bucket.grant_read_write(role)

        # Upload ETL script to S3
        script_asset = s3_assets.Asset(self, "GlueScript", path=str(GLUE_SCRIPT))
        script_asset.grant_read(role)

        # Glue database
        db = glue.CfnDatabase(self, "OceanDB",
            catalog_id=self.account,
            database_input=glue.CfnDatabase.DatabaseInputProperty(name="ocean_db"),
        )

        # Crawler over the processed bucket
        glue.CfnCrawler(self, "ProcessedCrawler",
            name="ocean-processed-crawler",
            role=role.role_arn,
            database_name="ocean_db",
            targets=glue.CfnCrawler.TargetsProperty(
                s3_targets=[glue.CfnCrawler.S3TargetProperty(
                    path=f"s3://{processed_bucket.bucket_name}/normalized/",
                )],
            ),
            schedule=glue.CfnCrawler.ScheduleProperty(schedule_expression="cron(0 7 * * ? *)"),
        )

        # ETL job
        glue.CfnJob(self, "OceanETLJob",
            name="ocean-etl",
            role=role.role_arn,
            command=glue.CfnJob.JobCommandProperty(
                name="glueetl",
                python_version="3",
                script_location=script_asset.s3_object_url,
            ),
            default_arguments={
                "--processed_bucket": processed_bucket.bucket_name,
                "--features_bucket": features_bucket.bucket_name,
                "--job-language": "python",
                "--enable-metrics": "true",
            },
            glue_version="4.0",
            number_of_workers=2,
            worker_type="G.1X",
        )
