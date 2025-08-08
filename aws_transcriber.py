"""
AWS Transcribe service module for handling audio transcription using Amazon Transcribe.
Processes audio files from S3 input bucket and outputs JSON transcription results to S3 output bucket.
"""

import logging
import boto3
import json
import time
from pathlib import Path
from typing import Dict, Any, Optional
from botocore.exceptions import ClientError, NoCredentialsError
from config import config
from s3_handler import S3Handler


class AWSTranscriber:
    """AWS Transcribe service handler for audio transcription."""
    
    def __init__(self):
        """Initialize AWS Transcribe client."""
        self.logger = logging.getLogger(__name__)
        
        try:
            # Initialize Transcribe client
            if config.aws_access_key_id and config.aws_secret_access_key:
                kwargs = {
                    'aws_access_key_id': config.aws_access_key_id,
                    'aws_secret_access_key': config.aws_secret_access_key,
                    'region_name': config.aws_region,
                }
                if config.aws_session_token:
                    kwargs['aws_session_token'] = config.aws_session_token
                self.transcribe_client = boto3.client('transcribe', **kwargs)
            else:
                # Use default credentials (IAM roles, instance profiles, etc.)
                self.transcribe_client = boto3.client('transcribe', region_name=config.aws_region)
            
            self.s3_handler = S3Handler()
            
            self.logger.info("AWS Transcribe client initialized successfully")
            
        except NoCredentialsError:
            self.logger.error("AWS credentials not found")
            raise
        except Exception as e:
            self.logger.error(f"Failed to initialize AWS Transcribe client: {str(e)}")
            raise
    
    def transcribe_audio_file(self, local_file_path: Path, job_name: Optional[str] = None) -> Dict[str, Any]:
        """
        Transcribe an audio file using AWS Transcribe.
        
        Args:
            local_file_path: Path to the local audio file
            job_name: Optional custom job name (defaults to filename-timestamp)
        
        Returns:
            Dictionary containing transcription results and metadata
        """
        if not local_file_path.exists():
            raise FileNotFoundError(f"Audio file not found: {local_file_path}")
        
        # Generate job name if not provided
        if not job_name:
            import re
            # Sanitize filename to match AWS Transcribe requirements
            sanitized_name = re.sub(r'[^0-9a-zA-Z._-]', '_', local_file_path.stem)
            timestamp = int(time.time())
            job_name = f"{sanitized_name}-{timestamp}"
        
        try:
            # Step 1: Upload audio file to S3 input bucket
            s3_key = f"audio/{local_file_path.name}"
            s3_uri = self.s3_handler.upload_audio_file(local_file_path, s3_key)
            
            # Step 2: Start transcription job
            transcription_result = self._start_transcription_job(job_name, s3_uri)
            
            # Step 3: Save transcription result to S3 output bucket
            output_key = f"transcriptions/{job_name}.json"
            self._save_transcription_to_s3(transcription_result, output_key)
            
            return {
                'job_name': job_name,
                'input_s3_uri': s3_uri,
                'output_s3_key': output_key,
                'transcription': transcription_result,
                'status': 'completed'
            }
            
        except Exception as e:
            self.logger.error(f"Transcription failed for {local_file_path}: {str(e)}")
            raise
    
    def _start_transcription_job(self, job_name: str, s3_uri: str) -> Dict[str, Any]:
        """
        Start AWS Transcribe job and wait for completion.
        
        Args:
            job_name: Unique job name for the transcription
            s3_uri: S3 URI of the audio file
        
        Returns:
            Transcription results dictionary
        """
        try:
            # Start transcription job
            self.logger.info(f"Starting transcription job: {job_name}")
            
            response = self.transcribe_client.start_transcription_job(
                TranscriptionJobName=job_name,
                Media={'MediaFileUri': s3_uri},
                MediaFormat=config.transcribe_media_format,
                LanguageCode=config.transcribe_language_code,
                OutputBucketName=config.s3_output_bucket,
                OutputKey=f"raw-transcriptions/{job_name}.json",
                Settings={
                    'ShowSpeakerLabels': True,
                    'MaxSpeakerLabels': 10,
                    'ChannelIdentification': False
                }
            )
            
            # Wait for job completion
            self.logger.info(f"Waiting for transcription job to complete: {job_name}")
            self._wait_for_job_completion(job_name)
            
            # Get transcription results
            transcription_result = self._get_transcription_results(job_name)
            
            # Clean up transcription job
            self._cleanup_transcription_job(job_name)
            
            return transcription_result
            
        except ClientError as e:
            self.logger.error(f"AWS Transcribe API error: {e}")
            raise
        except Exception as e:
            self.logger.error(f"Unexpected error during transcription: {e}")
            raise
    
    def _wait_for_job_completion(self, job_name: str, max_wait_time: int = 3600) -> None:
        """
        Wait for transcription job to complete.
        
        Args:
            job_name: Transcription job name
            max_wait_time: Maximum time to wait in seconds (default: 1 hour)
        """
        start_time = time.time()
        
        while time.time() - start_time < max_wait_time:
            try:
                response = self.transcribe_client.get_transcription_job(
                    TranscriptionJobName=job_name
                )
                
                status = response['TranscriptionJob']['TranscriptionJobStatus']
                
                if status == 'COMPLETED':
                    self.logger.info(f"Transcription job completed: {job_name}")
                    return
                elif status == 'FAILED':
                    failure_reason = response['TranscriptionJob'].get('FailureReason', 'Unknown error')
                    raise Exception(f"Transcription job failed: {failure_reason}")
                elif status in ['IN_PROGRESS', 'QUEUED']:
                    self.logger.info(f"Transcription job status: {status}, waiting...")
                    time.sleep(30)  # Wait 30 seconds before checking again
                else:
                    raise Exception(f"Unexpected job status: {status}")
                    
            except ClientError as e:
                self.logger.error(f"Error checking job status: {e}")
                raise
        
        raise TimeoutError(f"Transcription job timed out after {max_wait_time} seconds")
    
    def _get_transcription_results(self, job_name: str) -> Dict[str, Any]:
        """
        Retrieve and process transcription results.
        
        Args:
            job_name: Transcription job name
        
        Returns:
            Processed transcription results
        """
        try:
            # Get job details
            response = self.transcribe_client.get_transcription_job(
                TranscriptionJobName=job_name
            )
            
            transcript_file_uri = response['TranscriptionJob']['Transcript']['TranscriptFileUri']
            self.logger.info(f"Transcript file URI: {transcript_file_uri}")
            
            # Extract S3 key from the URI
            # URI format: https://s3.region.amazonaws.com/bucket/key
            from urllib.parse import urlparse
            parsed_uri = urlparse(transcript_file_uri)
            # Remove leading slash from path
            s3_key = parsed_uri.path.lstrip('/')
            
            # Download transcript directly from S3 using boto3
            try:
                response_obj = self.s3_handler.s3_client.get_object(
                    Bucket=config.s3_output_bucket,
                    Key=s3_key
                )
                transcript_content = response_obj['Body'].read().decode('utf-8')
                transcript_data = json.loads(transcript_content)
                self.logger.info(f"Successfully downloaded transcript from S3: {s3_key}")
            except Exception as e:
                self.logger.error(f"Failed to download transcript from S3: {e}")
                self.logger.error(f"Bucket: {config.s3_output_bucket}, Key: {s3_key}")
                raise
            
            # Extract text and metadata
            full_transcript = transcript_data['results']['transcripts'][0]['transcript']
            
            # Process speaker segments if available
            items = transcript_data['results']['items']
            speaker_segments = self._process_speaker_segments(items)
            
            return {
                'transcript': full_transcript,
                'speaker_segments': speaker_segments,
                'confidence_scores': self._extract_confidence_scores(items),
                'language_code': config.transcribe_language_code,
                'job_name': job_name,
                'aws_metadata': {
                    'media_format': config.transcribe_media_format,
                    'sample_rate': transcript_data['results'].get('sample_rate'),
                    'channel_count': transcript_data['results'].get('channel_count'),
                }
            }
            
        except Exception as e:
            self.logger.error(f"Failed to retrieve transcription results: {e}")
            raise
    
    def _save_transcription_to_s3(self, transcription_result: Dict[str, Any], output_key: str) -> None:
        """
        Save transcription results to S3 output bucket.
        
        Args:
            transcription_result: Transcription results dictionary
            output_key: S3 key for the output file
        """
        try:
            # Create formatted JSON output
            output_data = {
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                'service': 'AWS Transcribe',
                'transcription': transcription_result,
                'metadata': {
                    'region': config.aws_region,
                    'language_code': config.transcribe_language_code,
                    'media_format': config.transcribe_media_format
                }
            }
            
            # Upload to S3
            import tempfile
            with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as tmp_file:
                json.dump(output_data, tmp_file, indent=2)
                tmp_path = Path(tmp_file.name)
            
            try:
                self.s3_handler.s3_client.upload_file(
                    str(tmp_path),
                    config.s3_output_bucket,
                    output_key,
                    ExtraArgs={'ContentType': 'application/json'}
                )
                
                self.logger.info(f"Transcription results saved to s3://{config.s3_output_bucket}/{output_key}")
                
            finally:
                # Clean up temp file
                tmp_path.unlink()
                
        except Exception as e:
            self.logger.error(f"Failed to save transcription to S3: {e}")
            raise
    
    def _cleanup_transcription_job(self, job_name: str) -> None:
        """
        Clean up completed transcription job.
        
        Args:
            job_name: Transcription job name to delete
        """
        try:
            self.transcribe_client.delete_transcription_job(
                TranscriptionJobName=job_name
            )
            self.logger.info(f"Cleaned up transcription job: {job_name}")
        except Exception as e:
            self.logger.warning(f"Failed to cleanup transcription job {job_name}: {e}")
    
    def _process_speaker_segments(self, items: list) -> list:
        """Process speaker-labeled segments from transcription results."""
        segments = []
        current_segment = None
        
        for item in items:
            if item['type'] == 'pronunciation':
                speaker_label = item.get('speaker_label')
                content = item['alternatives'][0]['content']
                start_time = float(item['start_time'])
                end_time = float(item['end_time'])
                
                if current_segment is None or current_segment['speaker'] != speaker_label:
                    if current_segment:
                        segments.append(current_segment)
                    
                    current_segment = {
                        'speaker': speaker_label,
                        'content': content,
                        'start_time': start_time,
                        'end_time': end_time
                    }
                else:
                    current_segment['content'] += f" {content}"
                    current_segment['end_time'] = end_time
        
        if current_segment:
            segments.append(current_segment)
        
        return segments
    
    def _extract_confidence_scores(self, items: list) -> Dict[str, float]:
        """Extract confidence scores from transcription items."""
        confidences = []
        
        for item in items:
            if item['type'] == 'pronunciation' and 'alternatives' in item:
                confidence = float(item['alternatives'][0].get('confidence', 0.0))
                confidences.append(confidence)
        
        if confidences:
            return {
                'average_confidence': sum(confidences) / len(confidences),
                'min_confidence': min(confidences),
                'max_confidence': max(confidences),
                'total_words': len(confidences)
            }
        else:
            return {
                'average_confidence': 0.0,
                'min_confidence': 0.0,
                'max_confidence': 0.0,
                'total_words': 0
            }