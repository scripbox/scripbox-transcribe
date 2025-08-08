"""
Audio transcription module using OpenAI Whisper.
Handles audio file processing, language detection, and transcription.
"""

import logging
from pathlib import Path
from typing import Dict, Any, Optional
import whisper
import torch
from config import config


class AudioTranscriber:
    """Audio transcription class using OpenAI Whisper with automatic language detection."""
    
    def __init__(self, model_name: Optional[str] = None):
        """
        Initialize the transcriber with a Whisper model.
        
        Args:
            model_name: Whisper model name (tiny, base, small, medium, large)
        """
        self.model_name = model_name or config.whisper_model
        self.model = None
        self.logger = logging.getLogger(__name__)
        
        # Check if CUDA is available for GPU acceleration
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.logger.info(f"Using device: {self.device}")
        
        # Load the model
        self._load_model()
    
    def _load_model(self) -> None:
        """Load the Whisper model."""
        try:
            self.logger.info(f"Loading Whisper model: {self.model_name}")
            self.model = whisper.load_model(self.model_name, device=self.device)
            self.logger.info("Whisper model loaded successfully")
        except Exception as e:
            self.logger.error(f"Failed to load Whisper model: {str(e)}")
            raise
    
    def detect_language(self, audio_path: Path) -> str:
        """
        Detect the language of the audio file.
        
        Args:
            audio_path: Path to the audio file
            
        Returns:
            Language code (e.g., 'en', 'hi', 'kn')
        """
        try:
            self.logger.info(f"Detecting language for: {audio_path.name}")
            
            # Load audio and pad/trim it to fit 30 seconds
            audio = whisper.load_audio(str(audio_path))
            audio = whisper.pad_or_trim(audio)
            
            # Make log-Mel spectrogram and move to the same device as the model
            mel = whisper.log_mel_spectrogram(audio).to(self.model.device)
            
            # Detect the spoken language
            _, probs = self.model.detect_language(mel)
            detected_language = max(probs, key=probs.get)
            confidence = probs[detected_language]
            
            self.logger.info(f"Detected language: {detected_language} (confidence: {confidence:.2f})")
            
            # Check if detected language is in our supported languages
            if detected_language in config.supported_languages:
                return detected_language
            else:
                self.logger.warning(
                    f"Detected language '{detected_language}' not in supported languages "
                    f"{config.supported_languages}. Defaulting to English."
                )
                return 'en'
                
        except Exception as e:
            self.logger.error(f"Language detection failed: {str(e)}")
            # Default to English if detection fails
            return 'en'
    
    def transcribe_audio(self, audio_path: Path, language: Optional[str] = None) -> Dict[str, Any]:
        """
        Transcribe an audio file to text.
        
        Args:
            audio_path: Path to the audio file
            language: Optional language code to force transcription in specific language
            
        Returns:
            Dictionary containing transcription results
        """
        try:
            self.logger.info(f"Starting transcription for: {audio_path.name}")
            
            # Detect language if not provided
            if language is None:
                language = self.detect_language(audio_path)
            
            # Transcribe the audio
            transcription_options = {
                "language": language,
                "task": "transcribe",
                "verbose": False
            }
            
            result = self.model.transcribe(str(audio_path), **transcription_options)
            
            # Extract relevant information
            transcription_data = {
                "filename": audio_path.name,
                "language": language,
                "transcription": result["text"].strip(),
                "segments": result.get("segments", []),
                "language_confidence": getattr(result, "language", None)
            }
            
            self.logger.info(f"Transcription completed for: {audio_path.name}")
            self.logger.info(f"Transcribed text length: {len(transcription_data['transcription'])} characters")
            
            return transcription_data
            
        except Exception as e:
            self.logger.error(f"Transcription failed for {audio_path.name}: {str(e)}")
            raise
    
    def batch_transcribe(self, audio_files: list[Path], language: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
        """
        Transcribe multiple audio files.
        
        Args:
            audio_files: List of audio file paths
            language: Optional language code to force transcription in specific language
            
        Returns:
            Dictionary mapping filenames to transcription results
        """
        results = {}
        
        for audio_file in audio_files:
            try:
                if not config.is_supported_audio_format(audio_file):
                    self.logger.warning(f"Skipping unsupported file format: {audio_file.name}")
                    continue
                    
                result = self.transcribe_audio(audio_file, language)
                results[audio_file.name] = result
                
            except Exception as e:
                self.logger.error(f"Failed to transcribe {audio_file.name}: {str(e)}")
                # Continue with other files even if one fails
                continue
        
        return results
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded model.
        
        Returns:
            Dictionary containing model information
        """
        return {
            "model_name": self.model_name,
            "device": self.device,
            "supported_languages": config.supported_languages,
            "cuda_available": torch.cuda.is_available()
        } 