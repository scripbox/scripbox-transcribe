# AWS Transcription and Summarization Pipeline

This project provides a comprehensive audio transcription and summarization pipeline using AWS services. The architecture separates transcription and summarization into distinct processes, enabling scalable and flexible audio processing workflows.

## Architecture Overview

```mermaid
graph TB
    A[Audio Files] --> B[S3 Input Bucket]
    B --> C[AWS Transcribe]
    C --> D[S3 Output Bucket - Transcriptions]
    D --> E[Amazon Bedrock/Claude]
    E --> F[S3 Output Bucket - Summaries]
    
    G[Local Files] --> H[S3 Handler]
    H --> B
    
    I[AWS Pipeline Controller] --> C
    I --> E
    I --> J[Status Monitoring]
```

## Key Features

- **Separated Processing**: Transcription and summarization run as independent processes
- **AWS Native**: Uses AWS Transcribe for audio-to-text and Amazon Bedrock for intent analysis
- **S3 Integration**: Seamless file management with S3 buckets for input and output
- **Batch Processing**: Support for processing multiple files simultaneously
- **JSON Output**: Structured JSON output for easy integration with other systems
- **User Intent Analysis**: Advanced intent detection using Claude via Amazon Bedrock
- **Scalable**: Can handle large volumes of audio files

## AWS Services Used

1. **Amazon S3**: File storage for audio inputs and JSON outputs
2. **AWS Transcribe**: Audio-to-text transcription with speaker identification
3. **Amazon Bedrock**: AI-powered summarization and intent analysis using Claude
4. **IAM**: Access control and permissions management

## Installation and Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. AWS Configuration

#### Option A: AWS Credentials File
```bash
aws configure
```

#### Option B: Environment Variables
Create a `.env` file based on `.env.example`:

```bash
cp .env.example .env
# Edit .env with your AWS credentials and bucket names
```

#### Option C: IAM Roles (Recommended for EC2/Lambda)
Use IAM roles for applications running on AWS infrastructure.

### 3. S3 Bucket Setup

Create two S3 buckets:
- Input bucket: for audio files
- Output bucket: for transcription and summary results

```bash
aws s3 mb s3://your-transcribe-input-bucket
aws s3 mb s3://your-transcribe-output-bucket
```

### 4. IAM Permissions

Ensure your AWS credentials have the following permissions. Replace `your-transcribe-input-bucket` and `your-transcribe-output-bucket` with your actual bucket names:

```json
{
    "Version": "2012-10-17",
    "Statement": [
        {
            "User": "S3BucketPermissions",
            "Effect": "Allow",
            "Action": [
                "s3:GetObject",
                "s3:PutObject",
                "s3:DeleteObject",
                "s3:ListBucket",
                "s3:CreateBucket",
                "s3:GetBucketLocation"
            ],
            "Resource": [
                "arn:aws:s3:::your-transcribe-input-bucket",
                "arn:aws:s3:::your-transcribe-input-bucket/*",
                "arn:aws:s3:::your-transcribe-output-bucket",
                "arn:aws:s3:::your-transcribe-output-bucket/*"
            ]
        },
        {
            "User": "TranscribePermissions", 
            "Effect": "Allow",
            "Action": [
                "transcribe:StartTranscriptionJob",
                "transcribe:GetTranscriptionJob",
                "transcribe:DeleteTranscriptionJob",
                "transcribe:ListTranscriptionJobs"
            ],
            "Resource": "*"
        },
        {
            "User": "BedrockPermissions",
            "Effect": "Allow", 
            "Action": [
                "bedrock:InvokeModel"
            ],
            "Resource": [
                "arn:aws:bedrock:*:*:model/anthropic.claude-3-sonnet-20240229-v1:0",
                "arn:aws:bedrock:*:*:model/anthropic.claude-*"
            ]
        }
    ]
}
```

#### Minimum Required Permissions by Service:

**Amazon S3:**
- `s3:GetObject` - Download audio files and transcription results
- `s3:PutObject` - Upload audio files and save results  
- `s3:DeleteObject` - Clean up temporary files
- `s3:ListBucket` - List bucket contents
- `s3:CreateBucket` - Auto-create buckets if they don't exist
- `s3:GetBucketLocation` - Determine bucket region

**AWS Transcribe:**
- `transcribe:StartTranscriptionJob` - Start transcription jobs
- `transcribe:GetTranscriptionJob` - Check job status and get results
- `transcribe:DeleteTranscriptionJob` - Clean up completed jobs
- `transcribe:ListTranscriptionJobs` - List existing jobs

**Amazon Bedrock:**
- `bedrock:InvokeModel` - Call Claude models for summarization

#### Setting Up IAM Policy:

1. **For IAM Users:**
   ```bash
   aws iam create-policy --policy-name TranscriptionPipelinePolicy --policy-document file://iam-policy.json
   aws iam attach-user-policy --user-name your-username --policy-arn arn:aws:iam::ACCOUNT:policy/TranscriptionPipelinePolicy
   ```

2. **For EC2/Lambda (IAM Roles):**
   ```bash
   aws iam create-role --role-name TranscriptionPipelineRole --assume-role-policy-document file://trust-policy.json
   aws iam attach-role-policy --role-name TranscriptionPipelineRole --policy-arn arn:aws:iam::ACCOUNT:policy/TranscriptionPipelinePolicy
   ```

## Usage

### Command Line Interface

The AWS pipeline provides a comprehensive CLI for different use cases:

#### 1. Transcribe Single File

```bash
# Transcribe local audio file
python aws_pipeline.py transcribe --file path/to/audio.mp3

# Transcribe existing S3 file
python aws_pipeline.py transcribe --s3-key audio/existing-file.mp3
```

#### 2. Summarize Existing Transcription

```bash
python aws_pipeline.py summarize --transcription-key transcriptions/job-123.json
```

#### 3. Complete Pipeline (Transcribe + Summarize)

```bash
python aws_pipeline.py pipeline --file path/to/audio.mp3
```

#### 4. Batch Processing

```bash
# Batch transcribe all files in S3 input bucket
python aws_pipeline.py batch-transcribe --prefix audio/

# Batch summarize all transcriptions
python aws_pipeline.py batch-summarize --prefix transcriptions/

# Complete batch pipeline
python aws_pipeline.py batch-pipeline --prefix audio/
```

#### 5. Status and Monitoring

```bash
# List files in S3 buckets
python aws_pipeline.py list-files

# Get processing status
python aws_pipeline.py status
```

### Python API

#### Individual Services

```python
from aws_pipeline import AWSTranscriptionPipeline
from s3_handler import S3Handler
from aws_transcriber import AWSTranscriber
from bedrock_summarizer import BedrockSummarizer

# Initialize pipeline
pipeline = AWSTranscriptionPipeline()

# Transcribe only
result = pipeline.transcribe_only(input_path=Path("audio.mp3"))

# Summarize only
summary = pipeline.summarize_only("transcriptions/job-123.json")

# Complete pipeline
complete = pipeline.process_complete_pipeline(Path("audio.mp3"))
```

#### Individual Components

```python
# S3 operations
s3 = S3Handler()
s3_uri = s3.upload_audio_file(Path("audio.mp3"))
files = s3.list_input_files()

# AWS Transcribe
transcriber = AWSTranscriber()
result = transcriber.transcribe_audio_file(Path("audio.mp3"))

# Bedrock summarization
summarizer = BedrockSummarizer()
analysis = summarizer.analyze_transcription_from_s3("transcriptions/job-123.json")
```

## Output Format

### Transcription Output

Transcriptions are saved as JSON files in the S3 output bucket under `transcriptions/`:

```json
{
  "timestamp": "2024-01-15 10:30:00",
  "service": "AWS Transcribe",
  "transcription": {
    "transcript": "Full transcript text...",
    "speaker_segments": [
      {
        "speaker": "spk_0",
        "content": "Speaker 0 content...",
        "start_time": 0.0,
        "end_time": 5.2
      }
    ],
    "confidence_scores": {
      "average_confidence": 0.95,
      "min_confidence": 0.85,
      "max_confidence": 0.99,
      "total_words": 150
    },
    "language_code": "en-US",
    "job_name": "audio-123456789"
  },
  "metadata": {
    "region": "us-east-1",
    "language_code": "en-US",
    "media_format": "mp3"
  }
}
```

### Summary Output

Summaries are saved as JSON files in the S3 output bucket under `summaries/`:

```json
{
  "timestamp": "2024-01-15 10:35:00",
  "service": "Amazon Bedrock",
  "original_transcription": { /* Original transcription data */ },
  "analysis": {
    "raw_analysis": "Full analysis text from Claude...",
    "parsed_analysis": {
      "user_intent": "Customer wants to invest in penny stocks",
      "key_details": [
        "Company Name: Aerotine",
        "Stock Price: 10 cents per share",
        "Ies, nvestment amount: $4,000"
      ],
      "brief_summary": "Customer interested in investing in high-tech penny stock with growth potential.",
      "confidence_level": "High",
      "recommended_actions": [
        "Process investment order",
        "Send confirmation details"
      ]
    },
    "model_used": "anthropic.claude-3-sonnet-20240229-v1:0",
    "input_tokens": 500,
    "output_tokens": 200
  },
  "metadata": {
    "region": "us-east-1",
    "bedrock_model": "anthropic.claude-3-sonnet-20240229-v1:0",
    "analysis_version": "1.0"
  }
}
```

## S3 Bucket Structure

```
Input Bucket (s3://your-transcribe-input-bucket/):
├── audio/
│   ├── file1.mp3
│   ├── file2.wav
│   └── file3.m4a

Output Bucket (s3://your-transcribe-output-bucket/):
├── transcriptions/
│   ├── job-123456789.json
│   ├── job-123456790.json
│   └── job-123456791.json
├── summaries/
│   ├── job-123456789_summary.json
│   ├── job-123456790_summary.json
│   └── job-123456791_summary.json
└── raw-transcriptions/  # AWS Transcribe raw output
    ├── job-123456789.json
    └── job-123456790.json
```

## Configuration

### Environment Variables

All configuration is handled through environment variables. See `.env.example` for a complete list.

Key configurations:
- **AWS_REGION**: AWS region for all services
- **S3_INPUT_BUCKET**: Bucket for audio file uploads
- **S3_OUTPUT_BUCKET**: Bucket for transcription and summary outputs
- **TRANSCRIBE_LANGUAGE_CODE**: Language for transcription (e.g., en-US, es-ES)
- **BEDROCK_MODEL_ID**: Bedrock model for summarization

### Supported Audio Formats

- MP3
- WAV
- M4A
- FLAC

### Supported Languages

AWS Transcribe supports 100+ languages. Common ones:
- English (en-US, en-GB, en-AU)
- Spanish (es-ES, es-US)
- French (fr-FR, fr-CA)
- German (de-DE)
- And many more...

## Error Handling and Monitoring

### Logging

All operations are logged to:
- Console output
- `aws_transcription_pipeline.log` file

Log levels: DEBUG, INFO, WARNING, ERROR

### Error Recovery

- Failed transcription jobs are automatically cleaned up
- Partial failures in batch processing don't stop the entire batch
- Detailed error messages for troubleshooting

### Monitoring

Use the status command to monitor processing:

```bash
python aws_pipeline.py status
```

Returns:
- Number of audio files in input bucket
- Completed transcriptions
- Completed summaries
- Pending operations

## Migration from Local Pipeline

To migrate from the existing local Whisper/OpenAI pipeline:

1. Install new dependencies: `pip install -r requirements.txt`
2. Set up AWS credentials and S3 buckets
3. Upload existing audio files to S3 input bucket
4. Use the AWS pipeline instead of the local pipeline

The output format is compatible, with additional AWS-specific metadata.

## Cost Considerations

### AWS Transcribe
- $0.024 per minute for standard transcription
- $0.048 per minute with speaker identification

### Amazon Bedrock (Claude)
- Input tokens: $3.00 per 1M tokens
- Output tokens: $15.00 per 1M tokens

### S3 Storage
- Standard storage: $0.023 per GB per month
- PUT requests: $0.0005 per 1,000 requests

### Example Cost for 1 Hour of Audio
- Transcription: ~$1.44
- Summarization: ~$0.50 (estimated)
- S3 storage: ~$0.001
- **Total: ~$2.00 per hour of audio**

## Troubleshooting

### Common Issues

1. **Credentials Error**: Ensure AWS credentials are properly configured
2. **Bucket Access**: Verify S3 bucket permissions and existence
3. **Transcription Timeout**: Large files may take longer; increase timeout if needed
4. **Bedrock Access**: Ensure Bedrock is available in your region and model access is enabled

### Debug Mode

Enable debug logging:

```bash
export LOG_LEVEL=DEBUG
python aws_pipeline.py status
```

## Support and Contributing

For issues and contributions, please refer to the main project documentation.