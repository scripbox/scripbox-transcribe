"""
S3 handler module for managing file uploads and downloads between S3 buckets.
Handles audio file uploads to input bucket and retrieval of transcription results from output bucket.
"""

import logging
import boto3
from pathlib import Path
from typing import Optional, Dict, Any
from botocore.exceptions import ClientError, NoCredentialsError
from config import config


class S3Handler:
    """Handler class for S3 operations including file uploads and downloads."""
    
    def __init__(self):
        """Initialize S3 client with AWS credentials."""
        self.logger = logging.getLogger(__name__)
        
        try:
            # Initialize S3 client
            if config.aws_access_key_id and config.aws_secret_access_key:
                kwargs = {
                    'aws_access_key_id': config.aws_access_key_id,
                    'aws_secret_access_key': config.aws_secret_access_key,
                    'region_name': config.aws_region,
                }
                if config.aws_session_token:
                    kwargs['aws_session_token'] = config.aws_session_token
                self.s3_client = boto3.client('s3', **kwargs)
            else:
                # Use default credentials (IAM roles, instance profiles, etc.)
                self.s3_client = boto3.client('s3', region_name=config.aws_region)
            
            self.input_bucket = config.s3_input_bucket
            self.output_bucket = config.s3_output_bucket
            
            self.logger.info("S3 client initialized successfully")
            self.logger.info(f"Input bucket: {self.input_bucket}")
            self.logger.info(f"Output bucket: {self.output_bucket}")
            
        except NoCredentialsError:
            self.logger.error("AWS credentials not found")
            raise
        except Exception as e:
            self.logger.error(f"Failed to initialize S3 client: {str(e)}")
            raise
    
    def upload_audio_file(self, local_file_path: Path, s3_key: Optional[str] = None) -> str:
        """
        Upload an audio file to the S3 input bucket.
        
        Args:
            local_file_path: Path to the local audio file
            s3_key: S3 object key (defaults to filename if not provided)
        
        Returns:
            S3 URI of the uploaded file
        """
        if not local_file_path.exists():
            raise FileNotFoundError(f"Audio file not found: {local_file_path}")
        
        if not s3_key:
            s3_key = local_file_path.name
        
        try:
            self.logger.info(f"Uploading {local_file_path} to s3://{self.input_bucket}/{s3_key}")
            
            self.s3_client.upload_file(
                str(local_file_path),
                self.input_bucket,
                s3_key
            )
            
            s3_uri = f"s3://{self.input_bucket}/{s3_key}"
            self.logger.info(f"Successfully uploaded file to {s3_uri}")
            return s3_uri
            
        except ClientError as e:
            self.logger.error(f"Failed to upload file to S3: {e}")
            raise
        except Exception as e:
            self.logger.error(f"Unexpected error during file upload: {e}")
            raise
    
    def download_transcription_result(self, s3_key: str, local_file_path: Path) -> bool:
        """
        Download transcription result from S3 output bucket.
        
        Args:
            s3_key: S3 object key for the transcription result
            local_file_path: Local path to save the downloaded file
        
        Returns:
            True if download was successful, False otherwise
        """
        try:
            self.logger.info(f"Downloading s3://{self.output_bucket}/{s3_key} to {local_file_path}")
            
            # Ensure local directory exists
            local_file_path.parent.mkdir(parents=True, exist_ok=True)
            
            self.s3_client.download_file(
                self.output_bucket,
                s3_key,
                str(local_file_path)
            )
            
            self.logger.info(f"Successfully downloaded transcription result to {local_file_path}")
            return True
            
        except ClientError as e:
            if e.response['Error']['Code'] == 'NoSuchKey':
                self.logger.warning(f"Transcription result not found: s3://{self.output_bucket}/{s3_key}")
            else:
                self.logger.error(f"Failed to download transcription result: {e}")
            return False
        except Exception as e:
            self.logger.error(f"Unexpected error during file download: {e}")
            return False
    
    def list_input_files(self, prefix: str = "") -> list:
        """
        List all files in the input bucket with optional prefix filter.
        
        Args:
            prefix: Optional prefix to filter files
        
        Returns:
            List of S3 object keys
        """
        try:
            response = self.s3_client.list_objects_v2(
                Bucket=self.input_bucket,
                Prefix=prefix
            )
            
            if 'Contents' in response:
                return [obj['Key'] for obj in response['Contents']]
            else:
                return []
                
        except ClientError as e:
            self.logger.error(f"Failed to list input files: {e}")
            return []

    def list_output_files(self, prefix: str = "") -> list:
        """
        List all files in the output bucket with optional prefix filter.
        
        Args:
            prefix: Optional prefix to filter files (e.g., 'transcriptions/')
        
        Returns:
            List of S3 object keys
        """
        try:
            response = self.s3_client.list_objects_v2(
                Bucket=self.output_bucket,
                Prefix=prefix
            )
            if 'Contents' in response:
                return [obj['Key'] for obj in response['Contents']]
            return []
        except ClientError as e:
            self.logger.error(f"Failed to list output files: {e}")
            return []
        except Exception as e:
            self.logger.error(f"Unexpected error listing output files: {e}")
            return []
        except Exception as e:
            self.logger.error(f"Unexpected error listing input files: {e}")
            return []
    
    def create_buckets_if_not_exist(self) -> bool:
        """
        Create input and output buckets if they don't exist.
        
        Returns:
            True if buckets exist or were created successfully, False otherwise
        """
        try:
            # Check/create input bucket
            if not self._bucket_exists(self.input_bucket):
                self._create_bucket(self.input_bucket)
                self.logger.info(f"Created input bucket: {self.input_bucket}")
            
            # Check/create output bucket
            if not self._bucket_exists(self.output_bucket):
                self._create_bucket(self.output_bucket)
                self.logger.info(f"Created output bucket: {self.output_bucket}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to create buckets: {e}")
            return False
    
    def _bucket_exists(self, bucket_name: str) -> bool:
        """Check if a bucket exists."""
        try:
            self.s3_client.head_bucket(Bucket=bucket_name)
            return True
        except ClientError as e:
            if e.response['Error']['Code'] == '404':
                return False
            else:
                raise
    
    def _create_bucket(self, bucket_name: str) -> None:
        """Create a new S3 bucket."""
        if config.aws_region == 'us-east-1':
            # us-east-1 doesn't require LocationConstraint
            self.s3_client.create_bucket(Bucket=bucket_name)
        else:
            self.s3_client.create_bucket(
                Bucket=bucket_name,
                CreateBucketConfiguration={'LocationConstraint': config.aws_region}
            )