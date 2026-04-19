"""
Phase 6c — SageMaker CDK Stack.

Deploys:
    - IAM execution role for SageMaker (S3 read on features bucket)
    - SageMaker Model (points to trained artifact in S3)
    - Endpoint Configuration (ml.m5.large, 1 instance — hackathon budget)
    - Endpoint named '3sharks1blue-inference'

Prerequisites:
    - A trained model artifact must exist at:
        s3://3sharks1blue-features/models/sagemaker/<training-job-name>/output/model.tar.gz
    - Set MODEL_S3_URI env var or pass model_s3_uri to InfraStack constructor.

Usage:
    export MODEL_S3_URI=s3://3sharks1blue-features/models/sagemaker/.../model.tar.gz
    cdk deploy Sharks1blue-SageMaker
"""
import os

from aws_cdk import (
    Stack,
    aws_iam as iam,
    aws_sagemaker as sagemaker,
)
from constructs import Construct

ENDPOINT_NAME = "3sharks1blue-inference"
INSTANCE_TYPE = "ml.m5.large"

# PyTorch 2.1 inference container (CPU, us-east-1)
INFERENCE_IMAGE = (
    "763104351884.dkr.ecr.us-east-1.amazonaws.com/"
    "pytorch-inference:2.1.0-cpu-py310-ubuntu20.04-sagemaker"
)


class SageMakerStack(Stack):
    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        features_bucket,
        model_s3_uri: str = None,
        **kwargs,
    ):
        super().__init__(scope, construct_id, **kwargs)

        # Fall back to env var if not passed directly
        model_uri = model_s3_uri or os.environ.get("MODEL_S3_URI", "")
        if not model_uri:
            raise ValueError(
                "model_s3_uri is required. "
                "Set MODEL_S3_URI env var or pass model_s3_uri to SageMakerStack."
            )

        # ── IAM Role for SageMaker ────────────────────────────────────────────
        role = iam.Role(
            self, "SageMakerExecutionRole",
            role_name="SageMakerExecutionRole-3sharks1blue",
            assumed_by=iam.ServicePrincipal("sagemaker.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name(
                    "AmazonSageMakerFullAccess"
                ),
            ],
        )
        features_bucket.grant_read(role)

        # ── SageMaker Model ───────────────────────────────────────────────────
        # Points to inference.py (source_dir handled via model.tar.gz)
        sm_model = sagemaker.CfnModel(
            self, "STGCNModel",
            model_name="3sharks1blue-stgcn",
            execution_role_arn=role.role_arn,
            primary_container=sagemaker.CfnModel.ContainerDefinitionProperty(
                image=INFERENCE_IMAGE,
                model_data_url=model_uri,
                environment={
                    "SAGEMAKER_PROGRAM": "inference.py",
                    "SAGEMAKER_SUBMIT_DIRECTORY": model_uri,
                    "SAGEMAKER_CONTAINER_LOG_LEVEL": "20",
                    "SAGEMAKER_REGION": self.region,
                    "MMS_DEFAULT_RESPONSE_TIMEOUT": "120",
                },
            ),
        )

        # ── Endpoint Config ───────────────────────────────────────────────────
        endpoint_config = sagemaker.CfnEndpointConfig(
            self, "EndpointConfig",
            endpoint_config_name="3sharks1blue-config",
            production_variants=[
                sagemaker.CfnEndpointConfig.ProductionVariantProperty(
                    variant_name="AllTraffic",
                    model_name=sm_model.model_name,
                    instance_type=INSTANCE_TYPE,
                    initial_instance_count=1,
                    initial_variant_weight=1.0,
                )
            ],
        )
        endpoint_config.add_dependency(sm_model)

        # ── Endpoint ──────────────────────────────────────────────────────────
        endpoint = sagemaker.CfnEndpoint(
            self, "InferenceEndpoint",
            endpoint_name=ENDPOINT_NAME,
            endpoint_config_name=endpoint_config.endpoint_config_name,
        )
        endpoint.add_dependency(endpoint_config)

        self.endpoint_name = ENDPOINT_NAME
        self.role_arn = role.role_arn
