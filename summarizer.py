"""
Text summarization module using OpenAI GPT API.
Handles sending transcriptions to OpenAI and generating summaries.
"""

import logging
import time
from typing import Dict, Any, Optional
from openai import OpenAI
from config import config


class TextSummarizer:
    """Text summarization class using OpenAI GPT models."""
    
    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None):
        """
        Initialize the summarizer with OpenAI API.
        
        Args:
            model: GPT model name (e.g., 'gpt-3.5-turbo', 'gpt-4')
            api_key: OpenAI API key (uses config if not provided)
        """
        self.model = model or config.default_gpt_model
        self.api_key = api_key or config.openai_api_key
        self.logger = logging.getLogger(__name__)
        
        # Validate model
        if not config.is_valid_gpt_model(self.model):
            self.logger.warning(f"Model {self.model} may not be valid. Available models: {config.get_available_gpt_models()}")
        
        # Initialize OpenAI client
        try:
            self.client = OpenAI(api_key=self.api_key)
            self.logger.info(f"OpenAI client initialized with model: {self.model}")
        except Exception as e:
            self.logger.error(f"Failed to initialize OpenAI client: {str(e)}")
            raise
    
    def summarize_text(self, text: str, language: str = 'en', custom_prompt: Optional[str] = None) -> Dict[str, Any]:
        """
        Generate a summary of the provided text.
        
        Args:
            text: Text to summarize
            language: Language of the text (for context)
            custom_prompt: Optional custom prompt for summarization
            
        Returns:
            Dictionary containing summary and metadata
        """
        try:
            self.logger.info(f"Generating summary for text of length: {len(text)} characters")
            
            # Use custom prompt or default system prompt
            system_prompt = custom_prompt or config.summary_system_prompt
            
            # Add language context if not English
            if language != 'en':
                language_names = {'hi': 'Hindi', 'kn': 'Kannada'}
                lang_name = language_names.get(language, language)
                system_prompt += f" The text is in {lang_name}."
            
            # Prepare messages for the API call
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text}
        }
  ]
            
            # Make API call with retry logic
            summary_result = self._call_openai_with_retry(messages)
            
            return summary_result
            
            }
 Exception as e:
            self.logger.error(f"Summarization failed: {str(e)}")
            raise
    
    def _call_openai_with_retry(self, messages: list, max_retries: int = 3, delay: float = 1.0) -> Dict[str, Any]:
        """
        Call OpenAI API with retry logic for handling rate limits and temporary errors.
        
        Args:
            messages: List of messages for the API call
            max_retries: Maximum number of retry attempts
            delay: Initial delay between retries (exponential backoff)
            
        Returns:
            Dictionary containing summary and metadata
        """
        last_exception = None
        
        for attempt in range(max_retries):
            try:
                self.logger.info(f"Calling OpenAI API (attempt {attempt + 1}/{max_retries})")
                
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=500,  # Limit for concise summaries
                    temperature=0.3,  # Low temperature for consistent summaries
                    top_p=1.0,
                    frequency_penalty=0.0,
                    presence_penalty=0.0
                )
                
                # Extract the summary
                summary = response.choices[0].message.content.strip()
                
                # Prepare result with metadata
                result = {
                    "summary": summary,
                    "model_used": self.model,
                    "tokens_used": {
                        "prompt_tokens": response.usage.prompt_tokens,
                        "completion_tokens": response.usage.completion_tokens,
                        "total_tokens": response.usage.total_tokens
                    },
                    "finish_reason": response.choices[0].finish_reason
                }
                
                self.logger.info(f"Summary generated successfully. Tokens used: {result['tokens_used']['total_tokens']}")
                return result
                
            except Exception as e:
                last_exception = e
                self.logger.warning(f"API call attempt {attempt + 1} failed: {str(e)}")
                
                if attempt < max_retries - 1:
                    sleep_time = delay * (2 ** attempt)  # Exponential backoff
                    self.logger.info(f"Retrying in {sleep_time} seconds...")
                    time.sleep(sleep_time)
                else:
                    self.logger.error(f"All {max_retries} attempts failed")
        
        # If all retries failed, raise the last exception
        raise last_exception
    
    def batch_summarize(self, transcriptions: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        """
        Generate summaries for multiple transcriptions.
        
        Args:
            transcriptions: Dictionary mapping filenames to transcription data
            
        Returns:
            Dictionary mapping filenames to summary results
        """
        results = {}
        
        for filename, transcription_data in transcriptions.items():
            try:
                self.logger.info(f"Processing summary for: {filename}")
                
                text = transcription_data.get("transcription", "")
                language = transcription_data.get("language", "en")
                
                if not text.strip():
                    self.logger.warning(f"No transcription text found for {filename}, skipping summarization")
                    continue
                
                # Generate summary
                summary_result = self.summarize_text(text, language)
                
                # Combine transcription and summary data
                combined_result = {
                    **transcription_data,
                    **summary_result
                }
                
                results[filename] = combined_result
                
            except Exception as e:
                self.logger.error(f"Failed to summarize {filename}: {str(e)}")
                # Continue with other files even if one fails
                continue
        
        return results
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the summarizer configuration.
        
        Returns:
            Dictionary containing model and configuration information
        """
        return {
            "model": self.model,
            "available_models": config.get_available_gpt_models(),
            "system_prompt": config.summary_system_prompt,
            "api_key_configured": bool(self.api_key)
        }
    
    def estimate_cost(self, text: str) -> Dict[str, float]:
        """
        Estimate the cost of summarizing the given text.
        
        Args:
            text: Text to estimate cost for
            
        Returns:
            Dictionary with cost estimates
        """
        # Rough token estimation (1 token ≈ 4 characters for English)
        estimated_input_tokens = len(text) // 4
        estimated_output_tokens = 150  # Typical summary length
        
        # Pricing (as of 2024 - these may change)
        pricing = {
            "gpt-3.5-turbo": {"input": 0.0005, "output": 0.0015},  # per 1K tokens
            "gpt-4": {"input": 0.03, "output": 0.06},
            "gpt-4-turbo-preview": {"input": 0.01, "output": 0.03}
        }
        
        model_pricing = pricing.get(self.model, pricing["gpt-3.5-turbo"])
        
        input_cost = (estimated_input_tokens / 1000) * model_pricing["input"]
        output_cost = (estimated_output_tokens / 1000) * model_pricing["output"]
        total_cost = input_cost + output_cost
        
        return {
            "estimated_input_tokens": estimated_input_tokens,
            "estimated_output_tokens": estimated_output_tokens,
            "estimated_input_cost": input_cost,
            "estimated_output_cost": output_cost,
            "estimated_total_cost": total_cost,
            "currency": "USD"
        } 