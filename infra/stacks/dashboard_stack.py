"""
Dashboard API CDK Stack.

Deploys the FastAPI backend as AWS Lambda + API Gateway HTTP API (v2).
API Gateway uses a Lambda proxy integration — all routes go to the FastAPI app.
"""
from pathlib import Path
from aws_cdk import (
    Stack,
    Duration,
    CfnOutput,
    aws_lambda as _lambda,
    aws_iam as iam,
    aws_apigatewayv2 as apigwv2,
    aws_apigatewayv2_integrations as integrations,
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

        features_bucket.grant_read(fn)
        processed_bucket.grant_read(fn)
        fn.add_to_role_policy(
            iam.PolicyStatement(
                actions=["sagemaker:InvokeEndpoint"],
                resources=["*"],
            )
        )

        # ── API Gateway HTTP API (v2) with Lambda proxy ───────────────────────
        http_api = apigwv2.HttpApi(
            self, "HttpApi",
            api_name="3sharks1blue-api",
            cors_preflight=apigwv2.CorsPreflightOptions(
                allow_origins=["*"],
                allow_methods=[apigwv2.CorsHttpMethod.ANY],
                allow_headers=["*"],
            ),
        )

        lambda_integration = integrations.HttpLambdaIntegration(
            "LambdaIntegration", fn
        )

        # Catch-all route: forward every path+method to FastAPI
        http_api.add_routes(
            path="/{proxy+}",
            methods=[apigwv2.HttpMethod.ANY],
            integration=lambda_integration,
        )
        # Also handle root path
        http_api.add_routes(
            path="/",
            methods=[apigwv2.HttpMethod.ANY],
            integration=lambda_integration,
        )

        CfnOutput(self, "APIUrl", value=http_api.url, description="Dashboard API URL")
        self.api_url = http_api.url
        self.fn = fn
