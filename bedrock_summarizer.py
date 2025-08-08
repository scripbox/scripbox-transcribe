"""
Amazon Bedrock summarizer module for intent analysis and summarization.
Processes transcription JSON from S3 and generates summaries with user intent analysis using Claude via Bedrock.
"""
#bedrock membership is required to use this module
#membership inactive, hence this file isnt being used, its simply here incase of trasition
import logging
import boto3
import json
from pathlib import Path
from typing import Dict, Any, Optional
from botocore.exceptions import ClientError, NoCredentialsError
from config import config
from s3_handler import S3Handler


class BedrockSummarizer:
    """Amazon Bedrock summarizer for intent analysis and text summarization."""
    
    def __init__(self):
        """Initialize Bedrock client."""
        self.logger = logging.getLogger(__name__)
        
        try:
            # Initialize Bedrock Runtime client
            if config.aws_access_key_id and config.aws_secret_access_key:
                self.bedrock_client = boto3.client(
                    'bedrock-runtime',
                    aws_access_key_id=config.aws_access_key_id,
                    aws_secret_access_key=config.aws_secret_access_key,
                    region_name=config.aws_region
                )
            else:
                # Use default credentials (IAM roles, instance profiles, etc.)
                self.bedrock_client = boto3.client('bedrock-runtime', region_name=config.aws_region)
            
            self.s3_handler = S3Handler()
            self.model_id = config.bedrock_model_id
            
            self.logger.info("Amazon Bedrock client initialized successfully")
            self.logger.info(f"Using model: {self.model_id}")
            
        except NoCredentialsError:
            self.logger.error("AWS credentials not found")
            raise
        except Exception as e:
            self.logger.error(f"Failed to initialize Bedrock client: {str(e)}")
            raise
    
    def analyze_transcription_from_s3(self, transcription_s3_key: str) -> Dict[str, Any]:
        """
        Analyze transcription from S3 and generate summary with intent analysis.
        
        Args:
            transcription_s3_key: S3 key for the transcription JSON file
        
        Returns:
            Dictionary containing summary and intent analysis
        """
        try:
            # Download transcription from S3
            import tempfile
            with tempfile.NamedTemporaryFile(mode='w+', suffix='.json', delete=False) as tmp_file:
                tmp_path = Path(tmp_file.name)
            
            try:
                success = self.s3_handler.download_transcription_result(transcription_s3_key, tmp_path)
                if not success:
                    raise FileNotFoundError(f"Transcription not found: {transcription_s3_key}")
                
                # Load transcription data
                with open(tmp_path, 'r') as f:
                    transcription_data = json.load(f)
                
                # Extract transcript text
                transcript_text = self._extract_transcript_text(transcription_data)
                
                # Generate summary and intent analysis
                analysis_result = self._analyze_with_bedrock(transcript_text)
                
                # Save analysis results to S3
                output_key = f"summaries/{Path(transcription_s3_key).stem}_summary.json"
                self._save_analysis_to_s3(analysis_result, transcription_data, output_key)
                
                return {
                    'input_s3_key': transcription_s3_key,
                    'output_s3_key': output_key,
                    'analysis': analysis_result,
                    'status': 'completed'
                }
                
            finally:
                # Clean up temp file
                if tmp_path.exists():
                    tmp_path.unlink()
            
        except Exception as e:
            self.logger.error(f"Failed to analyze transcription {transcription_s3_key}: {str(e)}")
            raise
    
    def _extract_transcript_text(self, transcription_data: Dict[str, Any]) -> str:
        """
        Extract transcript text from AWS Transcribe JSON output.
        
        Args:
            transcription_data: Transcription data from AWS Transcribe
        
        Returns:
            Plain text transcript
        """
        try:
            # Handle different possible structures
            if 'transcription' in transcription_data:
                # Our custom format
                transcription = transcription_data['transcription']
                if 'transcript' in transcription:
                    return transcription['transcript']
                elif 'speaker_segments' in transcription:
                    # Combine speaker segments
                    segments = transcription['speaker_segments']
                    return ' '.join([segment['content'] for segment in segments])
            
            # Handle direct AWS Transcribe format
            if 'results' in transcription_data:
                transcripts = transcription_data['results']['transcripts']
                if transcripts:
                    return transcripts[0]['transcript']
            
            # Fallback: look for any text field
            for key in ['transcript', 'text', 'content']:
                if key in transcription_data:
                    return transcription_data[key]
            
            raise ValueError("No transcript text found in transcription data")
            
        except Exception as e:
            self.logger.error(f"Failed to extract transcript text: {e}")
            raise
    
    def _analyze_with_bedrock(self, transcript_text: str) -> Dict[str, Any]:
        """
        Use Amazon Bedrock (Claude) to analyze transcript and extract intent.
        
        Args:
            transcript_text: Transcript text to analyze
        
        Returns:
            Analysis results including summary and intent
        """
        try:
            # Prepare the prompt for Claude
            system_prompt = config.summary_system_prompt
            
            user_prompt = f"""
            Please analyze the following conversation transcript and provide the requested analysis:

            TRANSCRIPT:
            {transcript_text}

            Please provide your analysis in the following structured format:

            **USER INTENT:** [Clear statement of what the user wants to achieve]

            **KEY DETAILS:** 
            - [Critical information relevant to the intent]
            - [Include amounts, dates, product names, reference numbers, etc.]

            **BRIEF SUMMARY:** 
            [2-3 sentence overview focusing on essential context]

            **CONFIDENCE LEVEL:** [High/Medium/Low based on clarity of intent]

            **RECOMMENDED ACTIONS:** 
            - [Specific next steps based on the identified intent]
            """
            
            # Prepare request body for Claude
            request_body = {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 1000,
                "system": system_prompt,
                "messages": [
                    {
                        "role": "user",
                        "content": user_prompt
                    }
                ],
                "temperature": 0.3,
                "top_p": 0.9
            }
            
            # Call Bedrock
            self.logger.info("Calling Amazon Bedrock for intent analysis...")
            
            response = self.bedrock_client.invoke_model(
                modelId=self.model_id,
                body=json.dumps(request_body),
                contentType='application/json',
                accept='application/json'
            )
            
            # Parse response
            response_body = json.loads(response['body'].read())
            analysis_text = response_body['content'][0]['text']
            
            # Parse structured analysis
            parsed_analysis = self._parse_analysis_response(analysis_text)
            
            return {
                'raw_analysis': analysis_text,
                'parsed_analysis': parsed_analysis,
                'model_used': self.model_id,
                'input_tokens': response_body.get('usage', {}).get('input_tokens', 0),
                'output_tokens': response_body.get('usage', {}).get('output_tokens', 0)
            }
            
        except ClientError as e:
            self.logger.error(f"Bedrock API error: {e}")
            raise
        except Exception as e:
            self.logger.error(f"Unexpected error during Bedrock analysis: {e}")
            raise
    
    def _parse_analysis_response(self, analysis_text: str) -> Dict[str, Any]:
        """
        Parse the structured analysis response from Claude.
        
        Args:
            analysis_text: Raw analysis text from Claude
        
        Returns:
            Parsed analysis dictionary
        """
        try:
            parsed = {
                'user_intent': '',
                'key_details': [],
                'brief_summary': '',
                'confidence_level': 'Medium',
                'recommended_actions': []
            }
            
            lines = analysis_text.split('\n')
            current_section = None
            
            for line in lines:
                line = line.strip()
                
                if line.startswith('**USER INTENT:**'):
                    current_section = 'user_intent'
                    parsed['user_intent'] = line.replace('**USER INTENT:**', '').strip()
                elif line.startswith('**KEY DETAILS:**'):
                    current_section = 'key_details'
                elif line.startswith('**BRIEF SUMMARY:**'):
                    current_section = 'brief_summary'
                    parsed['brief_summary'] = line.replace('**BRIEF SUMMARY:**', '').strip()
                elif line.startswith('**CONFIDENCE LEVEL:**'):
                    current_section = 'confidence_level'
                    parsed['confidence_level'] = line.replace('**CONFIDENCE LEVEL:**', '').strip()
                elif line.startswith('**RECOMMENDED ACTIONS:**'):
                    current_section = 'recommended_actions'
                elif line and current_section:
                    if current_section == 'key_details' and line.startswith('-'):
                        parsed['key_details'].append(line[1:].strip())
                    elif current_section == 'recommended_actions' and line.startswith('-'):
                        parsed['recommended_actions'].append(line[1:].strip())
                    elif current_section == 'brief_summary' and not parsed['brief_summary']:
                        parsed['brief_summary'] = line
                    elif current_section == 'user_intent' and not parsed['user_intent']:
                        parsed['user_intent'] = line
            
            return parsed
            
        except Exception as e:
            self.logger.warning(f"Failed to parse analysis response: {e}")
            # Return raw text if parsing fails
            return {
                'user_intent': 'Analysis parsing failed',
                'key_details': [analysis_text],
                'brief_summary': 'See raw analysis',
                'confidence_level': 'Low',
                'recommended_actions': ['Review raw analysis']
            }
    
    def _save_analysis_to_s3(self, analysis_result: Dict[str, Any], 
                           original_transcription: Dict[str, Any], 
                           output_key: str) -> None:
        """
        Save analysis results to S3 output bucket.
        
        Args:
            analysis_result: Analysis results from Bedrock
            original_transcription: Original transcription data
            output_key: S3 key for the output file
        """
        try:
            # Create comprehensive output
            output_data = {
                'timestamp': original_transcription.get('timestamp'),
                'service': 'Amazon Bedrock',
                'original_transcription': original_transcription,
                'analysis': analysis_result,
                'metadata': {
                    'region': config.aws_region,
                    'bedrock_model': self.model_id,
                    'analysis_version': '1.0'
                }
            }
            
            # Upload to S3
            import tempfile
            with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as tmp_file:
                json.dump(output_data, tmp_file, indent=2, ensure_ascii=False)
                tmp_path = Path(tmp_file.name)
            
            try:
                self.s3_handler.s3_client.upload_file(
                    str(tmp_path),
                    config.s3_output_bucket,
                    output_key,
                    ExtraArgs={'ContentType': 'application/json'}
                )
                
                self.logger.info(f"Analysis results saved to s3://{config.s3_output_bucket}/{output_key}")
                
            finally:
                # Clean up temp file
                tmp_path.unlink()
                
        except Exception as e:
            self.logger.error(f"Failed to save analysis to S3: {e}")
            raise