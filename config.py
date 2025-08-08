"""
Configuration module for the audio transcription pipeline.
Handles environment variables, API settings, and application configuration.
"""

import os
from pathlib import Path
from typing import Optional, List
from dotenv import load_dotenv


class Config:
    """Configuration class for managing application settings and environment variables."""
    
    def __init__(self):
        """Initialize configuration by loading environment variables."""
        # Load environment variables from .env file
        load_dotenv()
        
        # AWS Configuration
        self.aws_access_key_id: Optional[str] = os.getenv('AWS_ACCESS_KEY_ID')
        self.aws_secret_access_key: Optional[str] = os.getenv('AWS_SECRET_ACCESS_KEY')
        self.aws_region: str = os.getenv('AWS_REGION', 'us-east-1')
        self.aws_session_token: Optional[str] = os.getenv('AWS_SESSION_TOKEN')
        
        # S3 Configuration
        self.s3_input_bucket: str = os.getenv('S3_INPUT_BUCKET', 'transcribe-input-bucket')
        self.s3_output_bucket: str = os.getenv('S3_OUTPUT_BUCKET', 'transcribe-output-bucket')
        
        # AWS Transcribe Configuration
        self.transcribe_language_code: str = os.getenv('TRANSCRIBE_LANGUAGE_CODE', 'en-US')
        self.transcribe_media_format: str = os.getenv('TRANSCRIBE_MEDIA_FORMAT', 'mp3')
        
        # Amazon Bedrock Configuration (legacy; not used when Ollama is enabled)
        self.bedrock_model_id: str = os.getenv('BEDROCK_MODEL_ID', 'anthropic.claude-3-sonnet-20240229-v1:0')

        # Ollama Configuration (preferred for summarization)
        self.ollama_base_url: str = os.getenv('OLLAMA_BASE_URL', 'https://ai.scripbox.io')
        self.ollama_model: str = os.getenv('OLLAMA_MODEL', 'llama3.1:8b')
        self.ollama_api_key: Optional[str] = os.getenv('OLLAMA_API_KEY')
        # Timeout in seconds for Ollama requests
        self.ollama_timeout: int = int(os.getenv('OLLAMA_TIMEOUT', '120'))
        # SSL verification for remote Ollama (set to 'false' to disable)
        self.ollama_verify_ssl: bool = os.getenv('OLLAMA_VERIFY_SSL', 'true').lower() in ['1', 'true', 'yes']
        
        # OpenAI API configuration (optional; not used when Ollama is enabled)
        self.openai_api_key: Optional[str] = os.getenv('OPENAI_API_KEY')
        self.default_gpt_model: str = os.getenv('DEFAULT_GPT_MODEL', 'gpt-3.5-turbo')
        
        # Whisper configuration (fallback)
        self.whisper_model: str = os.getenv('WHISPER_MODEL', 'base')
        self.supported_languages: List[str] = ['en', 'hi', 'kn']  # English, Hindi, Kannada
        
        # Local file IO (optional; for local testing only)
        self.enable_local_io: bool = os.getenv('ENABLE_LOCAL_IO', 'false').lower() in ['1', 'true', 'yes']
        self.input_dir: Path = Path(os.getenv('INPUT_DIR', 'input_mp3s'))
        self.output_dir: Path = Path(os.getenv('OUTPUT_DIR', 'output'))
        # Separate output directories for local transcriptions and summaries
        self.transcriptions_dir: Path = self.output_dir / 'transcriptions'
        self.summaries_dir: Path = self.output_dir / 'summaries'
        
        # Audio processing settings
        self.supported_audio_formats: List[str] = ['.mp3', '.wav', '.m4a', '.flac']
        
        # Summarization settings
        self.summary_system_prompt: str = (
            "You are a corporate AI assistant that analyzes conversations to identify and highlight user intent. "
            "Your primary goal is to extract the core purpose and key actionable items from conversations. "
            "\n\nFor each transcript, provide:\n"
            "1. **USER INTENT**: Clearly state what the user wants to achieve (e.g., resolve billing issue, invest in specific fund, get product support)\n"
            "2. **KEY DETAILS**: Extract critical information relevant to the intent (amounts, dates, product names, error codes, etc.)\n"
            "3. **BRIEF SUMMARY**: 2-3 sentence overview focusing only on essential context\n"
            "\nExamples:\n"
            "- Customer service: Highlight the specific problem, any reference numbers, and desired resolution\n"
            "- Investment calls: Highlight investment type, amounts, risk preferences, and timeline\n"
            "- Sales calls: Highlight product interest, budget, decision timeline\n"
            "- Support calls: Highlight technical issue, product/service affected, urgency level\n"
            "\nKeep summaries extremely brief while ensuring all critical business information is captured."
        )
        
        # Logging configuration
        self.log_level: str = os.getenv('LOG_LEVEL', 'INFO')
        
        # Validate critical configuration
        self._validate_config()
    
    def _validate_config(self) -> None:
        """Validate critical configuration parameters."""
        # AWS credentials are optional if using IAM roles or instance profiles
        if not self.aws_access_key_id and not self.aws_secret_access_key:
            print("Warning: AWS credentials not found. Ensure IAM roles are configured or set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY.")
        
        # Validate S3 bucket names
        if not self.s3_input_bucket or not self.s3_output_bucket:
            raise ValueError(
                "S3 bucket names are required. Please set S3_INPUT_BUCKET and S3_OUTPUT_BUCKET in your .env file."
            )
        
        # OpenAI API key is optional (Ollama will be used for summarization if configured)
        if not self.openai_api_key:
            print("Info: OPENAI_API_KEY not set. Summarization will use Ollama (model: "
                  f"{self.ollama_model} at {self.ollama_base_url}).")
        
        # Ensure directories exist only if local IO is enabled
        if self.enable_local_io:
            self.input_dir.mkdir(parents=True, exist_ok=True)
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self.transcriptions_dir.mkdir(parents=True, exist_ok=True)
            self.summaries_dir.mkdir(parents=True, exist_ok=True)
    
    def get_available_gpt_models(self) -> List[str]:
        """Return list of available GPT models."""
        return [
            'gpt-3.5-turbo',
            'gpt-3.5-turbo-16k',
            'gpt-4',
            'gpt-4-32k',
            'gpt-4-turbo-preview'
        ]
    
    def is_valid_gpt_model(self, model: str) -> bool:
        """Check if the provided GPT model is valid."""
        return model in self.get_available_gpt_models()
    
    def get_whisper_models(self) -> List[str]:
        """Return list of available Whisper models."""
        return ['tiny', 'base', 'small', 'medium', 'large']
    
    def is_supported_audio_format(self, file_path: Path) -> bool:
        """Check if the audio file format is supported."""
        return file_path.suffix.lower() in self.supported_audio_formats


# Global configuration instance
config = Config() 