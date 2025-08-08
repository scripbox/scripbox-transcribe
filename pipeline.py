"""
Main pipeline module for audio transcription and summarization.
Orchestrates the complete workflow from audio input to text/JSON output.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime

from config import config
from transcriber import AudioTranscriber
from summarizer import TextSummarizer


class TranscriptionPipeline:
    """Main pipeline class that orchestrates audio transcription and summarization."""
    
    def __init__(self, gpt_model: Optional[str] = None, whisper_model: Optional[str] = None):
        """
        Initialize the transcription pipeline.
        
        Args:
            gpt_model: GPT model to use for summarization
            whisper_model: Whisper model to use for transcription
        """
        self.logger = self._setup_logging()
        
        try:
            # Initialize components
            self.transcriber = AudioTranscriber(model_name=whisper_model)
            self.summarizer = TextSummarizer(model=gpt_model)
            
            self.logger.info("Pipeline initialized successfully")
            self.logger.info(f"Transcriber model: {self.transcriber.model_name}")
            self.logger.info(f"Summarizer model: {self.summarizer.model}")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize pipeline: {str(e)}")
            raise
    
    def _setup_logging(self) -> logging.Logger:
        """Set up logging configuration."""
        logging.basicConfig(
            level=getattr(logging, config.log_level.upper()),
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.StreamHandler(sys.stdout),
                logging.FileHandler('transcription_pipeline.log')
            ]
        )
        return logging.getLogger(__name__)
    
    def find_audio_files(self, input_dir: Path) -> List[Path]:
        """
        Find all supported audio files in the input directory.
        
        Args:
            input_dir: Directory to search for audio files
            
        Returns:
            List of audio file paths
        """
        audio_files = []
        
        if not input_dir.exists():
            self.logger.error(f"Input directory does not exist: {input_dir}")
            return audio_files
        
        for file_path in input_dir.iterdir():
            if file_path.is_file() and config.is_supported_audio_format(file_path):
                audio_files.append(file_path)
                self.logger.info(f"Found audio file: {file_path.name}")
        
        if not audio_files:
            self.logger.warning(f"No supported audio files found in {input_dir}")
        else:
            self.logger.info(f"Found {len(audio_files)} audio files")
        
        return sorted(audio_files)
    
    def save_results(self, results: Dict[str, Dict[str, Any]], output_dir: Path) -> None:
        """
        Save transcription and summarization results to separate directories.
        
        Args:
            results: Dictionary containing results for each file
            output_dir: Directory to save output files (not used - using config paths)
        """
        # Ensure separate directories exist
        config.transcriptions_dir.mkdir(parents=True, exist_ok=True)
        config.summaries_dir.mkdir(parents=True, exist_ok=True)
        
        for filename, data in results.items():
            base_name = Path(filename).stem
            
            try:
                # Save transcription files
                self._save_transcription_files(base_name, data)
                
                # Save summary files
                self._save_summary_files(base_name, data)
                
            except Exception as e:
                self.logger.error(f"Failed to save results for {filename}: {str(e)}")
    
    def _save_transcription_files(self, base_name: str, data: Dict[str, Any]) -> None:
        """Save transcription data to transcriptions directory."""
        # Save transcription JSON - ONLY transcription related data
        transcription_data = {
            'filename': data.get('filename', 'Unknown'),
            'language': data.get('language', 'Unknown'),
            'processed': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'transcription': data.get('transcription', 'No transcription available'),
            'transcription_model': f'whisper-{config.whisper_model}',  # Only transcription model info
            'type': 'transcription'
        }
        
        json_path = config.transcriptions_dir / f"{base_name}.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(transcription_data, f, indent=2, ensure_ascii=False)
        self.logger.info(f"Saved transcription JSON: {json_path}")
        
        # Save transcription text file
        txt_path = config.transcriptions_dir / f"{base_name}.txt"
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(f"Filename: {data.get('filename', 'Unknown')}\n")
            f.write(f"Language: {data.get('language', 'Unknown')}\n")
            f.write(f"Processed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 50 + "\n\n")
            
            f.write("TRANSCRIPTION:\n")
            f.write("-" * 20 + "\n")
            f.write(data.get('transcription', 'No transcription available') + "\n")
        
        self.logger.info(f"Saved transcription text: {txt_path}")
    
    def _save_summary_files(self, base_name: str, data: Dict[str, Any]) -> None:
        """Save summary data to summaries directory."""
        # Save summary JSON
        summary_data = {
            'filename': data.get('filename', 'Unknown'),
            'language': data.get('language', 'Unknown'),
            'processed': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'summary': data.get('summary', 'No summary available'),
            'model_used': data.get('model_used', 'Unknown'),
            'tokens_used': data.get('tokens_used', {}),
            'type': 'summary'
        }
        
        json_path = config.summaries_dir / f"{base_name}_summary.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(summary_data, f, indent=2, ensure_ascii=False)
        self.logger.info(f"Saved summary JSON: {json_path}")
        
        # Save summary text file
        txt_path = config.summaries_dir / f"{base_name}_summary.txt"
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(f"Filename: {data.get('filename', 'Unknown')}\n")
            f.write(f"Language: {data.get('language', 'Unknown')}\n")
            f.write(f"Processed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 50 + "\n\n")
            
            f.write("SUMMARY:\n")
            f.write("-" * 20 + "\n")
            f.write(data.get('summary', 'No summary available') + "\n")
            
            # Add metadata if available
            if 'tokens_used' in data:
                f.write("\n" + "=" * 50 + "\n")
                f.write("METADATA:\n")
                f.write(f"Model used: {data.get('model_used', 'Unknown')}\n")
                f.write(f"Tokens used: {data['tokens_used']['total_tokens']}\n")
        
        self.logger.info(f"Saved summary text: {txt_path}")
    
    def process_files(self, input_dir: Path, output_dir: Path, language: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
        """
        Process all audio files in the input directory.
        
        Args:
            input_dir: Directory containing audio files
            output_dir: Directory to save results
            language: Optional language code to force transcription
            
        Returns:
            Dictionary containing results for all processed files
        """
        self.logger.info(f"Starting pipeline processing")
        self.logger.info(f"Input directory: {input_dir}")
        self.logger.info(f"Output directory: {output_dir}")
        
        # Find audio files
        audio_files = self.find_audio_files(input_dir)
        
        if not audio_files:
            self.logger.error("No audio files found to process")
            return {}
        
        # Process transcription
        self.logger.info("=" * 50)
        self.logger.info("STARTING TRANSCRIPTION PHASE")
        self.logger.info("=" * 50)
        
        transcription_results = self.transcriber.batch_transcribe(audio_files, language)
        
        if not transcription_results:
            self.logger.error("No successful transcriptions")
            return {}
        
        # Process summarization
        self.logger.info("=" * 50)
        self.logger.info("STARTING SUMMARIZATION PHASE")
        self.logger.info("=" * 50)
        
        final_results = self.summarizer.batch_summarize(transcription_results)
        
        if not final_results:
            self.logger.error("No successful summarizations")
            return transcription_results  # Return transcriptions even if summarization fails
        
        # Save results
        self.logger.info("=" * 50)
        self.logger.info("SAVING RESULTS")
        self.logger.info("=" * 50)
        
        self.save_results(final_results, output_dir)
        
        # Print summary
        self.print_summary(final_results)
        
        return final_results
    
    def print_summary(self, results: Dict[str, Dict[str, Any]]) -> None:
        """
        Print a summary of processing results.
        
        Args:
            results: Dictionary containing processing results
        """
        total_files = len(results)
        total_tokens = sum(
            result.get('tokens_used', {}).get('total_tokens', 0) 
            for result in results.values()
        )
        
        languages = set(result.get('language', 'unknown') for result in results.values())
        
        print("\n" + "=" * 60)
        print("PROCESSING COMPLETE")
        print("=" * 60)
        print(f"Files processed: {total_files}")
        print(f"Languages detected: {', '.join(sorted(languages))}")
        print(f"Total tokens used: {total_tokens}")
        print(f"Transcriptions saved to: {config.transcriptions_dir}")
        print(f"Summaries saved to: {config.summaries_dir}")
        print("=" * 60)
        
        # Show individual file results
        for filename, result in results.items():
            print(f"\n📁 {filename}")
            print(f"   Language: {result.get('language', 'unknown')}")
            print(f"   Transcription: {len(result.get('transcription', ''))} characters")
            print(f"   Summary: {len(result.get('summary', ''))} characters")
            if 'tokens_used' in result:
                print(f"   Tokens: {result['tokens_used']['total_tokens']}")
    
    def process_single_file(self, audio_file: Path, language: Optional[str] = None) -> Dict[str, Any]:
        """
        Process a single audio file and save results to separate directories.
        
        Args:
            audio_file: Path to the audio file
            language: Optional language code for transcription
        
        Returns:
            Processing results dictionary
        """
        if not audio_file.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_file}")
        
        if not config.is_supported_audio_format(audio_file):
            raise ValueError(f"Unsupported audio format: {audio_file.suffix}")
        
        self.logger.info(f"Processing single file: {audio_file}")
        
        try:
            # Step 1: Transcribe
            transcription_result = self.transcriber.transcribe_audio(audio_file, language)
            
            # Step 2: Summarize
            summary_result = self.summarizer.summarize_text(transcription_result['transcription'])
            
            # Combine results
            result_data = {
                'filename': audio_file.name,
                'language': transcription_result['language'],
                'transcription': transcription_result['transcription'],
                'summary': summary_result['summary'],
                'model_used': summary_result['model_used'],
                'tokens_used': summary_result['tokens_used']
            }
            
            # Save to separate directories - prepare results dict in expected format
            results = {audio_file.name: result_data}
            self.save_results(results, config.output_dir)
            
            self.logger.info(f"Successfully processed: {audio_file}")
            
            return result_data
            
        except Exception as e:
            self.logger.error(f"Failed to process {audio_file}: {str(e)}")
            raise

    def get_system_info(self) -> Dict[str, Any]:
        """Get system information for debugging."""
        return {
            "transcriber_info": self.transcriber.get_model_info(),
            "summarizer_info": self.summarizer.get_model_info(),
            "config": {
                "input_dir": str(config.input_dir),
                "output_dir": str(config.output_dir),
                "transcriptions_dir": str(config.transcriptions_dir),
                "summaries_dir": str(config.summaries_dir),
                "supported_languages": config.supported_languages,
                "supported_formats": config.supported_audio_formats
            }
        }


def main():
    """Main function with CLI interface."""
    parser = argparse.ArgumentParser(
        description="Audio Transcription and Summarization Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process all files in a directory
  python pipeline.py --input input_mp3s --output output
  python pipeline.py --input audio_files --output results --model gpt-4
  python pipeline.py --input input_mp3s --output output --language hi
  
  # Process a single file
  python pipeline.py --file audio.mp3
  python pipeline.py --file audio.wav --model gpt-4 --language en
  
  # Show system information
  python pipeline.py --info
  
Note: Transcriptions are saved to output/transcriptions/ and summaries to output/summaries/
        """
    )
    
    parser.add_argument(
        '--input', '-i',
        type=str,
        default='input_mp3s',
        help='Input directory containing audio files (default: input_mp3s)'
    )
    
    parser.add_argument(
        '--output', '-o',
        type=str,
        default='output',
        help='Output directory for results (default: output)'
    )
    
    parser.add_argument(
        '--model', '-m',
        type=str,
        choices=config.get_available_gpt_models(),
        default=config.default_gpt_model,
        help='GPT model to use for summarization'
    )
    
    parser.add_argument(
        '--whisper-model',
        type=str,
        choices=config.get_whisper_models(),
        default=config.whisper_model,
        help='Whisper model to use for transcription'
    )
    
    parser.add_argument(
        '--language', '-l',
        type=str,
        choices=config.supported_languages,
        help='Force transcription in specific language (auto-detect if not specified)'
    )
    
    parser.add_argument(
        '--info',
        action='store_true',
        help='Show system information and exit'
    )
    
    parser.add_argument(
        '--file', '-f',
        type=str,
        help='Process a single audio file instead of a directory'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging'
    )
    
    args = parser.parse_args()
    
    # Set log level if verbose
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    try:
        # Initialize pipeline
        pipeline = TranscriptionPipeline(
            gpt_model=args.model,
            whisper_model=args.whisper_model
        )
        
        # Show system info if requested
        if args.info:
            info = pipeline.get_system_info()
            print(json.dumps(info, indent=2))
            return
        
        # Process single file or directory
        if args.file:
            # Single file processing
            audio_file = Path(args.file)
            result = pipeline.process_single_file(audio_file, args.language)
            
            print(f"\n✅ Single file processing completed successfully!")
            print(f"📂 Transcription saved to: {config.transcriptions_dir}")
            print(f"📂 Summary saved to: {config.summaries_dir}")
            print(f"📁 File: {result['filename']}")
            print(f"🌐 Language: {result['language']}")
            print(f"📝 Transcription: {len(result['transcription'])} characters")
            print(f"📋 Summary: {len(result['summary'])} characters")
            if 'tokens_used' in result:
                print(f"🎫 Tokens used: {result['tokens_used']['total_tokens']}")
        else:
            # Directory processing
            input_dir = Path(args.input)
            output_dir = Path(args.output)
            
            results = pipeline.process_files(input_dir, output_dir, args.language)
            
            if results:
                print(f"\n✅ Directory processing completed successfully!")
                print(f"📂 Transcriptions saved to: {config.transcriptions_dir}")
                print(f"📂 Summaries saved to: {config.summaries_dir}")
            else:
                print(f"\n❌ No files were processed successfully.")
                sys.exit(1)
            
    except KeyboardInterrupt:
        print("\n⏹️  Processing interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Pipeline failed: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main() 