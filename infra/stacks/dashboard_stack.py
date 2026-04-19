"""
Dashboard API CDK Stack.

Deploys the FastAPI backend as an AWS Lambda Function with a
public Function URL (no API Gateway needed — cheaper, lower latency).

Frontend is served statically from S3 + CloudFront (or locally via npm start).
"""
from pathlib import Path
from aws_cdk import (
    Stack,
    Duration,
    CfnOutput,
    aws_lambda as _lambda,
    aws_iam as iam,
)
from constructs import Construct

API_DIR = Path(__file__).parents[2] / "dashboard" / "api"


class DashboardStack(Stack):
    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        features_bucket,
        processed_bucket,
        endpoint_name: str = "3sharks1blue-inference",
        **kwargs,
    ):
        super().__init__(scope, construct_id, **kwargs)

        fn = _lambda.Function(
            self, "DashboardAPI",
            function_name="3sharks1blue-dashboard-api",
            runtime=_lambda.Runtime.PYTHON_3_12,
            code=_lambda.Code.from_asset(str(API_DIR)),
            handler="main.handler",
            timeout=Duration.seconds(60),
            memory_size=512,
            environment={
                "FEATURES_BUCKET_NAME": features_bucket.bucket_name,
                "PROCESSED_BUCKET_NAME": processed_bucket.bucket_name,
                "ENDPOINT_NAME": endpoint_name,
            },
        )

        # S3 access
        features_bucket.grant_read(fn)
        processed_bucket.grant_read(fn)

        # SageMaker invoke
        fn.add_to_role_policy(
            iam.PolicyStatement(
                actions=["sagemaker:InvokeEndpoint"],
                resources=["*"],
            )
        )

        # Public Function URL (CORS open for hackathon)
        fn_url = fn.add_function_url(
            auth_type=_lambda.FunctionUrlAuthType.NONE,
            cors=_lambda.FunctionUrlCorsOptions(
                allowed_origins=["*"],
                allowed_methods=[_lambda.HttpMethod.ALL],
                allowed_headers=["*"],
            ),
        )

        CfnOutput(self, "APIUrl", value=fn_url.url, description="Dashboard API URL")
        self.api_url = fn_url.url
        self.fn = fn
