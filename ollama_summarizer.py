"""
Ollama summarizer module for intent analysis and summarization.
Reads AWS Transcribe JSON from S3 and generates summaries via a local/remote Ollama service.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict

import requests
from requests import Response

from config import config
from s3_handler import S3Handler


class OllamaSummarizer:
    """Summarizer that uses an Ollama model to analyze transcripts and produce structured summaries."""

    def __init__(self) -> None:
        self.logger = logging.getLogger(__name__)
        self.s3_handler = S3Handler()
        self.base_url = config.ollama_base_url.rstrip('/')
        self.model = config.ollama_model
        self.timeout = config.ollama_timeout
        self.verify_ssl = config.ollama_verify_ssl
        self.logger.info(f"OllamaSummarizer initialized (model={self.model}, base_url={self.base_url})")

    def analyze_transcription_from_s3(self, transcription_s3_key: str) -> Dict[str, Any]:
        """
        Download transcription JSON from S3, summarize via Ollama, and save summary JSON back to S3.

        Args:
            transcription_s3_key: S3 key to the transcription JSON produced by AWS Transcribe module

        Returns:
            Dict with input/output keys and analysis payload
        """
        import tempfile

        with tempfile.NamedTemporaryFile(mode="w+", suffix=".json", delete=False) as tmp_file:
            tmp_path = Path(tmp_file.name)

        try:
            success = self.s3_handler.download_transcription_result(transcription_s3_key, tmp_path)
            if not success:
                raise FileNotFoundError(f"Transcription not found in S3: {transcription_s3_key}")

            with open(tmp_path, "r") as f:
                transcription_data = json.load(f)

            transcript_text = self._extract_transcript_text(transcription_data)
            analysis_result = self._analyze_with_ollama(transcript_text)

            output_key = f"summaries/{Path(transcription_s3_key).stem}_summary.json"
            self._save_analysis_to_s3(analysis_result, transcription_data, output_key)

            return {
                "input_s3_key": transcription_s3_key,
                "output_s3_key": output_key,
                "analysis": analysis_result,
                "status": "completed",
            }
        finally:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except Exception:
                pass

    def _extract_transcript_text(self, transcription_data: Dict[str, Any]) -> str:
        """Extract plain transcript text from our saved AWS Transcribe JSON structure."""
        if "transcription" in transcription_data:
            transcription = transcription_data["transcription"]
            if "transcript" in transcription and transcription["transcript"]:
                return transcription["transcript"]
            if "speaker_segments" in transcription and transcription["speaker_segments"]:
                return " ".join(segment.get("content", "") for segment in transcription["speaker_segments"]) or ""

        if "results" in transcription_data and transcription_data["results"].get("transcripts"):
            transcripts = transcription_data["results"]["transcripts"]
            if transcripts:
                return transcripts[0].get("transcript", "")

        for key in ("transcript", "text", "content"):
            if key in transcription_data and transcription_data[key]:
                return str(transcription_data[key])

        raise ValueError("No transcript text found in transcription data")

    def _analyze_with_ollama(self, transcript_text: str) -> Dict[str, Any]:
        """Call the Ollama server to get a structured analysis of the transcript."""
        system_prompt = config.summary_system_prompt

        user_prompt = (
            "Please analyze the following conversation transcript and provide the requested analysis:\n\n"
            "TRANSCRIPT:\n" + transcript_text + "\n\n"
            "Please provide your analysis in the following structured format:\n\n"
            "**USER INTENT:** [Clear statement of what the user wants to achieve]\n\n"
            "**KEY DETAILS:**\n"
            "- [Critical information relevant to the intent]\n"
            "- [Include amounts, dates, product names, reference numbers, etc.]\n\n"
            "**BRIEF SUMMARY:**\n"
            "[2-3 sentence overview focusing on essential context]\n\n"
            "**CONFIDENCE LEVEL:** [High/Medium/Low based on clarity of intent]\n\n"
            "**RECOMMENDED ACTIONS:**\n"
            "- [Specific next steps based on the identified intent]"
        )

        payload = {
            "model": self.model,
            # Some Ollama models accept a system prompt via \n\n<|system|> ... or dedicated key if supported by client; we prefix instructions.
            "prompt": f"System Instructions:\n{system_prompt}\n\nUser:\n{user_prompt}",
            "stream": False,
            # Temperature-like controls are model dependent; keep defaults stable.
        }

        url = f"{self.base_url}/api/generate"
        self.logger.info("Calling Ollama for intent analysis...")
        headers = {}
        if config.ollama_api_key:
            headers["Authorization"] = f"Bearer {config.ollama_api_key}"

        resp: Response = requests.post(
            url,
            json=payload,
            headers=headers,
            timeout=self.timeout,
            verify=self.verify_ssl,
        )
        resp.raise_for_status()
        data = resp.json()

        # The `response` field carries the generated text for /api/generate
        analysis_text: str = data.get("response", "").strip()
        parsed = self._parse_analysis_response(analysis_text)

        return {
            "raw_analysis": analysis_text,
            "parsed_analysis": parsed,
            "model_used": self.model,
        }

    def _parse_analysis_response(self, analysis_text: str) -> Dict[str, Any]:
        """Parse the markdown-like sections into structured fields."""
        parsed: Dict[str, Any] = {
            "user_intent": "",
            "key_details": [],
            "brief_summary": "",
            "confidence_level": "Medium",
            "recommended_actions": [],
        }

        try:
            lines = analysis_text.splitlines()
            current = None
            for raw in lines:
                line = raw.strip()
                if line.startswith("**USER INTENT:**"):
                    current = "user_intent"
                    parsed["user_intent"] = line.replace("**USER INTENT:**", "").strip()
                elif line.startswith("**KEY DETAILS:**"):
                    current = "key_details"
                elif line.startswith("**BRIEF SUMMARY:**"):
                    current = "brief_summary"
                    parsed["brief_summary"] = line.replace("**BRIEF SUMMARY:**", "").strip()
                elif line.startswith("**CONFIDENCE LEVEL:**"):
                    current = "confidence_level"
                    parsed["confidence_level"] = line.replace("**CONFIDENCE LEVEL:**", "").strip()
                elif line.startswith("**RECOMMENDED ACTIONS:**"):
                    current = "recommended_actions"
                elif line and current:
                    if current == "key_details" and line.startswith("-"):
                        parsed["key_details"].append(line[1:].strip())
                    elif current == "recommended_actions" and line.startswith("-"):
                        parsed["recommended_actions"].append(line[1:].strip())
                    elif current == "brief_summary" and not parsed["brief_summary"]:
                        parsed["brief_summary"] = line
                    elif current == "user_intent" and not parsed["user_intent"]:
                        parsed["user_intent"] = line
        except Exception as e:
            self.logger.warning(f"Failed to parse analysis response: {e}")

        if not parsed["user_intent"] and analysis_text:
            # Fallback minimal parse
            parsed["key_details"].append(analysis_text)
            parsed["confidence_level"] = "Low"

        return parsed

    def _save_analysis_to_s3(self, analysis_result: Dict[str, Any], original_transcription: Dict[str, Any], output_key: str) -> None:
        """Save the Ollama analysis JSON to the output bucket."""
        import tempfile

        output_data = {
            "timestamp": original_transcription.get("timestamp"),
            "service": "Ollama",
            "original_transcription": original_transcription,
            "analysis": analysis_result,
            "metadata": {
                "ollama_base_url": self.base_url,
                "ollama_model": self.model,
                "analysis_version": "1.0",
            },
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tmp_file:
            json.dump(output_data, tmp_file, indent=2, ensure_ascii=False)
            tmp_path = Path(tmp_file.name)

        try:
            self.s3_handler.s3_client.upload_file(
                str(tmp_path),
                config.s3_output_bucket,
                output_key,
                ExtraArgs={"ContentType": "application/json"},
            )
            self.logger.info(
                f"Analysis results saved to s3://{config.s3_output_bucket}/{output_key}"
            )
        finally:
            try:
                tmp_path.unlink()
            except Exception:
                pass

