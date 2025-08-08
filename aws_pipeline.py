"""
AWS-based transcription and summarization pipeline.
Separates transcription (AWS Transcribe) and summarization (Ollama) into distinct processes.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime

from config import config
from s3_handler import S3Handler
from aws_transcriber import AWSTranscriber
from ollama_summarizer import OllamaSummarizer


class AWSTranscriptionPipeline:
    """AWS-based pipeline that separates transcription and summarization processes."""
    
    def __init__(self):
        """Initialize the AWS pipeline with all required services."""
        self.logger = self._setup_logging()
        
        try:
            # Initialize AWS services
            self.s3_handler = S3Handler()
            self.transcriber = AWSTranscriber()
            self.summarizer = OllamaSummarizer()
            
            # Ensure S3 buckets exist
            self.s3_handler.create_buckets_if_not_exist()
            
            self.logger.info("AWS Pipeline initialized successfully")
            self.logger.info(f"Input bucket: {config.s3_input_bucket}")
            self.logger.info(f"Output bucket: {config.s3_output_bucket}")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize AWS pipeline: {str(e)}")
            raise
    
    def _setup_logging(self) -> logging.Logger:
        """Set up logging configuration."""
        logging.basicConfig(
            level=getattr(logging, config.log_level.upper()),
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('aws_transcription_pipeline.log'),
                logging.StreamHandler(sys.stdout)
            ]
        )
        return logging.getLogger(__name__)
    
    def transcribe_only(self, input_path: Optional[Path] = None, s3_key: Optional[str] = None) -> Dict[str, Any]:
        """
        Transcribe audio using AWS Transcribe only (no summarization).
        
        Args:
            input_path: Local path to audio file (if uploading new file)
            s3_key: S3 key of existing audio file in input bucket
        
        Returns:
            Transcription results
        """
        try:
            if input_path:
                # Upload local file and transcribe
                if not input_path.exists():
                    raise FileNotFoundError(f"Audio file not found: {input_path}")
                
                self.logger.info(f"Starting transcription for local file: {input_path}")
                result = self.transcriber.transcribe_audio_file(input_path)
                
            elif s3_key:
                # Transcribe existing S3 file
                self.logger.info(f"Starting transcription for S3 file: {s3_key}")
                
                # Generate job name from S3 key
                file_name = Path(s3_key).stem
                # Sanitize filename to match AWS Transcribe requirements: only alphanumeric, dots, underscores, hyphens
                import re
                sanitized_name = re.sub(r'[^0-9a-zA-Z._-]', '_', file_name)
                timestamp = int(datetime.now().timestamp())
                job_name = f"{sanitized_name}-{timestamp}"
                
                # Start transcription job
                s3_uri = f"s3://{config.s3_input_bucket}/{s3_key}"
                transcription_result = self.transcriber._start_transcription_job(job_name, s3_uri)
                
                # Save results
                output_key = f"transcriptions/{job_name}.json"
                self.transcriber._save_transcription_to_s3(transcription_result, output_key)
                
                result = {
                    'job_name': job_name,
                    'input_s3_uri': s3_uri,
                    'output_s3_key': output_key,
                    'transcription': transcription_result,
                    'status': 'completed'
                }
            else:
                raise ValueError("Either input_path or s3_key must be provided")
            
            self.logger.info(f"Transcription completed: {result['output_s3_key']}")
            return result
            
        except Exception as e:
            self.logger.error(f"Transcription failed: {str(e)}")
            raise
    
    def summarize_only(self, transcription_s3_key: str) -> Dict[str, Any]:
        """
        Summarize existing transcription using Ollama only.
        
        Args:
            transcription_s3_key: S3 key of transcription JSON file
        
        Returns:
            Summarization results
        """
        try:
            self.logger.info(f"Starting summarization for: {transcription_s3_key}")
            
            result = self.summarizer.analyze_transcription_from_s3(transcription_s3_key)
            
            self.logger.info(f"Summarization completed: {result['output_s3_key']}")
            return result
            
        except Exception as e:
            self.logger.error(f"Summarization failed: {str(e)}")
            raise
    
    def process_complete_pipeline(self, input_path: Path) -> Dict[str, Any]:
        """
        Process complete pipeline: transcribe + summarize.
        
        Args:
            input_path: Local path to audio file
        
        Returns:
            Complete pipeline results
        """
        try:
            self.logger.info(f"Starting complete pipeline for: {input_path}")
            
            # Step 1: Transcribe
            transcription_result = self.transcribe_only(input_path=input_path)
            
            # Step 2: Summarize
            summarization_result = self.summarize_only(transcription_result['output_s3_key'])
            
            # Combine results
            complete_result = {
                'input_file': str(input_path),
                'transcription': transcription_result,
                'summarization': summarization_result,
                'pipeline_status': 'completed',
                'processing_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }
            
            self.logger.info("Complete pipeline processing finished")
            return complete_result
            
        except Exception as e:
            self.logger.error(f"Complete pipeline failed: {str(e)}")
            raise

    def batch_transcribe(self, prefix: str = "audio/") -> Dict[str, Any]:
        """Start transcription jobs for all audio files under the given S3 input prefix."""
        try:
            self.logger.info(f"Listing input files under prefix: {prefix}")
            keys = self.s3_handler.list_input_files(prefix=prefix)
            if not keys:
                return {"processed": [], "skipped": [], "errors": [], "message": "No files found"}

            processed: List[Dict[str, Any]] = []
            skipped: List[str] = []
            errors: List[Dict[str, str]] = []

            for key in keys:
                # Skip folder markers and non-audio files
                if key.endswith("/"):
                    continue
                if Path(key).suffix.lower() not in config.supported_audio_formats:
                    skipped.append(key)
                    continue

                try:
                    self.logger.info(f"Starting transcription for S3 object: {key}")
                    result = self.transcribe_only(s3_key=key)
                    processed.append({
                        "s3_key": key,
                        "output_s3_key": result.get("output_s3_key"),
                        "status": result.get("status"),
                    })
                except Exception as e:
                    self.logger.error(f"Failed to transcribe {key}: {e}")
                    errors.append({"s3_key": key, "error": str(e)})

            return {"processed": processed, "skipped": skipped, "errors": errors}

        except Exception as e:
            self.logger.error(f"Batch transcription failed: {e}")
            raise

    def batch_summarize(self, prefix: str = "transcriptions/") -> Dict[str, Any]:
        """Summarize all transcription JSON files under the given output prefix."""
        try:
            self.logger.info(f"Listing transcription files under prefix: {prefix}")
            keys = self.s3_handler.list_output_files(prefix=prefix)
            if not keys:
                return {"processed": [], "skipped": [], "errors": [], "message": "No files found"}

            processed: List[Dict[str, Any]] = []
            skipped: List[str] = []
            errors: List[Dict[str, str]] = []

            for key in keys:
                if key.endswith("/") or not key.lower().endswith('.json'):
                    continue
                try:
                    self.logger.info(f"Summarizing transcription: {key}")
                    result = self.summarize_only(transcription_s3_key=key)
                    processed.append({
                        "transcription_s3_key": key,
                        "summary_s3_key": result.get("output_s3_key"),
                        "status": result.get("status"),
                    })
                except Exception as e:
                    self.logger.error(f"Failed to summarize {key}: {e}")
                    errors.append({"s3_key": key, "error": str(e)})

            return {"processed": processed, "skipped": skipped, "errors": errors}

        except Exception as e:
            self.logger.error(f"Batch summarization failed: {e}")
            raise


def main():
    """Main CLI interface for the AWS pipeline."""
    parser = argparse.ArgumentParser(description='AWS Transcription and Summarization Pipeline')
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Transcribe command
    transcribe_parser = subparsers.add_parser('transcribe', help='Transcribe audio file')
    transcribe_group = transcribe_parser.add_mutually_exclusive_group(required=True)
    transcribe_group.add_argument('--file', type=Path, help='Local audio file to transcribe')
    transcribe_group.add_argument('--s3-key', type=str, help='S3 key of audio file to transcribe')
    
    # Summarize command
    summarize_parser = subparsers.add_parser('summarize', help='Summarize transcription')
    summarize_parser.add_argument('--transcription-key', type=str, required=True,
                                help='S3 key of transcription JSON file')
    
    # Complete pipeline command
    pipeline_parser = subparsers.add_parser('pipeline', help='Run complete pipeline')
    pipeline_parser.add_argument('--file', type=Path, required=True,
                               help='Local audio file to process')

    # Batch transcribe all audio under a prefix in the input bucket
    batch_transcribe_parser = subparsers.add_parser('batch-transcribe', help='Transcribe all audio under an S3 prefix')
    batch_transcribe_parser.add_argument('--prefix', type=str, default='audio/', help='S3 prefix in input bucket (default: audio/)')

    # Batch summarize all transcription JSON files under the output prefix
    batch_summarize_parser = subparsers.add_parser('batch-summarize', help='Summarize all transcriptions under an S3 prefix')
    batch_summarize_parser.add_argument('--prefix', type=str, default='transcriptions/', help='S3 prefix in output bucket (default: transcriptions/)')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    try:
        pipeline = AWSTranscriptionPipeline()
        
        if args.command == 'transcribe':
            if args.file:
                result = pipeline.transcribe_only(input_path=args.file)
            else:
                result = pipeline.transcribe_only(s3_key=args.s3_key)
            print(json.dumps(result, indent=2))
            
        elif args.command == 'summarize':
            result = pipeline.summarize_only(args.transcription_key)
            print(json.dumps(result, indent=2))
            
        elif args.command == 'pipeline':
            result = pipeline.process_complete_pipeline(args.file)
            print(json.dumps(result, indent=2))
        elif args.command == 'batch-transcribe':
            result = pipeline.batch_transcribe(prefix=args.prefix)
            print(json.dumps(result, indent=2))
        elif args.command == 'batch-summarize':
            result = pipeline.batch_summarize(prefix=args.prefix)
            print(json.dumps(result, indent=2))
            
    except Exception as e:
        print(f"Error: {str(e)}", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()