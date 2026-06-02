"""
AWS Lambda + S3 Deployment for NFL Match Predictor
===================================================
Deploys the prediction pipeline to AWS for scalable, serverless inference.

Architecture:
  S3 bucket      ← stores raw game data, processed features, trained model
  Lambda function ← handles prediction requests (no server to manage)
  API Gateway    ← exposes a REST endpoint for predictions

Usage:
    python aws/deploy.py --bucket my-nfl-predictor --region us-east-1
"""

import boto3
import json
import zipfile
import shutil
import os
import argparse
import logging
from pathlib import Path

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


# ── S3 Utilities ──────────────────────────────────────────────────────────────

def upload_to_s3(local_path: str, bucket: str, s3_key: str, region: str = "us-east-1"):
    """Upload a file to S3."""
    s3 = boto3.client("s3", region_name=region)
    logger.info(f"Uploading {local_path} → s3://{bucket}/{s3_key}")
    s3.upload_file(local_path, bucket, s3_key)
    logger.info("Upload complete.")


def download_from_s3(bucket: str, s3_key: str, local_path: str, region: str = "us-east-1"):
    """Download a file from S3."""
    s3 = boto3.client("s3", region_name=region)
    logger.info(f"Downloading s3://{bucket}/{s3_key} → {local_path}")
    Path(local_path).parent.mkdir(parents=True, exist_ok=True)
    s3.download_file(bucket, s3_key, local_path)


def create_s3_bucket(bucket: str, region: str = "us-east-1"):
    """Create S3 bucket if it doesn't exist."""
    s3 = boto3.client("s3", region_name=region)
    try:
        if region == "us-east-1":
            s3.create_bucket(Bucket=bucket)
        else:
            s3.create_bucket(
                Bucket=bucket,
                CreateBucketConfiguration={"LocationConstraint": region}
            )
        logger.info(f"Created bucket: s3://{bucket}")
    except s3.exceptions.BucketAlreadyOwnedByYou:
        logger.info(f"Bucket already exists: s3://{bucket}")


def upload_model_artifacts(bucket: str, region: str = "us-east-1"):
    """Upload trained model and feature definitions to S3."""
    artifacts = [
        ("models/logistic_regression.pkl", "artifacts/logistic_regression.pkl"),
        ("models/feature_cols.pkl",        "artifacts/feature_cols.pkl"),
        ("data/processed/nfl_features.csv","data/nfl_features.csv"),
    ]
    for local, s3_key in artifacts:
        if Path(local).exists():
            upload_to_s3(local, bucket, s3_key, region)
        else:
            logger.warning(f"Artifact not found, skipping: {local}")


# ── Lambda Function ───────────────────────────────────────────────────────────

LAMBDA_HANDLER_CODE = '''
"""
AWS Lambda handler for NFL prediction endpoint.
Model artifacts loaded from S3 on cold start, cached in /tmp for warm starts.
"""
import json
import boto3
import joblib
import numpy as np
import os
from pathlib import Path

BUCKET   = os.environ["MODEL_BUCKET"]
TMP_DIR  = Path("/tmp/model")
TMP_DIR.mkdir(exist_ok=True)

_model     = None
_feat_cols = None


def _load_model():
    global _model, _feat_cols
    if _model is None:
        s3 = boto3.client("s3")
        for s3_key, local_name in [
            ("artifacts/logistic_regression.pkl", "model.pkl"),
            ("artifacts/feature_cols.pkl", "feature_cols.pkl"),
        ]:
            dest = TMP_DIR / local_name
            if not dest.exists():
                s3.download_file(BUCKET, s3_key, str(dest))
        _model     = joblib.load(TMP_DIR / "model.pkl")
        _feat_cols = joblib.load(TMP_DIR / "feature_cols.pkl")
    return _model, _feat_cols


def handler(event, context):
    """
    Lambda handler — accepts POST with JSON body:
    {
        "home_team": "Kansas City Chiefs",
        "away_team": "Buffalo Bills",
        "rest_home": 7,
        "rest_away": 7
    }
    """
    try:
        body = json.loads(event.get("body", "{}"))
        home = body.get("home_team", "")
        away = body.get("away_team", "")
        rest_home = float(body.get("rest_home", 7))
        rest_away = float(body.get("rest_away", 7))

        if not home or not away:
            return _error(400, "home_team and away_team are required")

        model, _ = _load_model()

        # Build feature vector (simplified — uses league averages)
        features = np.array([
            0.5, 0.5, 0.0,    # roll_win_rate: home, away, diff
            24.0, 24.0, 0.0,  # roll_pts_for
            24.0, 24.0, 0.0,  # roll_pts_against
            0.0, 0.0, 0.0,    # roll_pt_diff
            0.5, 0.5, 0.0,    # season_win_rate
            rest_home, rest_away, rest_home - rest_away,
            0.5,               # h2h_home_win_rate
        ]).reshape(1, -1)

        prob_home = float(model.predict_proba(features)[0][1])

        return {
            "statusCode": 200,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps({
                "home_team": home,
                "away_team": away,
                "predicted_winner": home if prob_home >= 0.5 else away,
                "home_win_prob": round(prob_home, 3),
                "away_win_prob": round(1 - prob_home, 3),
                "confidence": round(max(prob_home, 1 - prob_home), 3),
            })
        }
    except Exception as e:
        return _error(500, str(e))


def _error(status: int, message: str) -> dict:
    return {
        "statusCode": status,
        "body": json.dumps({"error": message})
    }
'''


def package_lambda(output_zip: str = "lambda_package.zip"):
    """Package Lambda handler and dependencies into a deployment zip."""
    tmp_dir = Path("lambda_tmp")
    tmp_dir.mkdir(exist_ok=True)

    # Write handler
    (tmp_dir / "lambda_handler.py").write_text(LAMBDA_HANDLER_CODE)

    # Create zip
    with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(tmp_dir / "lambda_handler.py", "lambda_handler.py")

    shutil.rmtree(tmp_dir)
    logger.info(f"Lambda package created: {output_zip}")
    return output_zip


def deploy_lambda(zip_path: str, function_name: str, bucket: str,
                  role_arn: str, region: str = "us-east-1"):
    """Deploy or update Lambda function."""
    lambda_client = boto3.client("lambda", region_name=region)

    # Upload zip to S3 first (Lambda deployment limit: 50MB direct, 250MB via S3)
    s3_key = f"lambda/{function_name}.zip"
    upload_to_s3(zip_path, bucket, s3_key, region)

    try:
        lambda_client.update_function_code(
            FunctionName=function_name,
            S3Bucket=bucket,
            S3Key=s3_key,
        )
        logger.info(f"Updated Lambda function: {function_name}")
    except lambda_client.exceptions.ResourceNotFoundException:
        lambda_client.create_function(
            FunctionName=function_name,
            Runtime="python3.11",
            Role=role_arn,
            Handler="lambda_handler.handler",
            Code={"S3Bucket": bucket, "S3Key": s3_key},
            Timeout=30,
            MemorySize=512,
            Environment={"Variables": {"MODEL_BUCKET": bucket}},
            Description="NFL match winner predictor",
        )
        logger.info(f"Created Lambda function: {function_name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Deploy NFL predictor to AWS")
    parser.add_argument("--bucket",   required=True, help="S3 bucket name")
    parser.add_argument("--region",   default="us-east-1")
    parser.add_argument("--role-arn", default="", help="IAM role ARN for Lambda")
    parser.add_argument("--function", default="nfl-predictor", help="Lambda function name")
    args = parser.parse_args()

    create_s3_bucket(args.bucket, args.region)
    upload_model_artifacts(args.bucket, args.region)
    zip_path = package_lambda()

    if args.role_arn:
        deploy_lambda(zip_path, args.function, args.bucket, args.role_arn, args.region)
    else:
        logger.info("No --role-arn provided; skipping Lambda deployment.")
        logger.info(f"Model artifacts uploaded to s3://{args.bucket}")
        logger.info("To deploy Lambda, rerun with --role-arn <your-iam-role-arn>")
