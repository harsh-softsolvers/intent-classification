# CRM Intent Classification API

A high-performance FastAPI server for serving fine-tuned DistilBERT model for CRM intent classification. Built with caching and model instance optimization for minimal latency.

## Features

- ✅ **Fast Inference**: Model and tokenizer loaded once at startup, reused across all requests
- ✅ **Token Caching**: LRU cache (1024 items) for tokenization results on repeated inputs
- ✅ **GPU Support**: Automatic GPU detection and utilization (falls back to CPU)
- ✅ **Batch Processing**: Process multiple texts efficiently in a single request (up to 100 items)
- ✅ **Top-K Suggestions**: Get alternative intent suggestions with confidence scores
- ✅ **Query Caching**: Persistent cache for full prediction results
- ✅ **Comprehensive Logging**: Full request/response logging with daily rotation
- ✅ **Cache Monitoring**: Built-in endpoints to track cache performance
- ✅ **Input Validation**: Comprehensive validation for all inputs
- ✅ **API Documentation**: Interactive API docs at `/docs` (Swagger UI)

## Installation

### Prerequisites
- Python 3.8+
- pip or conda

### Setup

1. **Clone or download the project**
```bash
cd "intent_classifier"
```

2. **Create a virtual environment (optional but recommended)**
```bash
# Using venv
python -m venv venv

# Activate virtual environment
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

## Running the Server

### Basic Usage
```bash
python api_server.py
```

The server will start on `http://127.0.0.1:8000` by default.

### Custom Host and Port
Edit the bottom of `api_server.py` to customize:
```python
uvicorn.run(
    app,
    host="0.0.0.0",  # Listen on all interfaces
    port=8080,        # Custom port
    log_level="info"
)
```

Or run with environment variables:
```bash
# Windows PowerShell
$env:HOST="0.0.0.0"; $env:PORT="8080"; python api_server.py
```

## API Endpoints

### 1. Health Check
**GET** `/health`

Check if the API is running and model is loaded.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "device": "cuda" or "cpu",
  "num_labels": 10
}
```

### 2. Single Prediction
**POST** `/predict`

Classify a single text input.

**Request Body:**
```json
{
  "text": "I want to update my account information",
  "threshold": 0.6,
  "top_k": 3
}
```

**Parameters:**
- `text` (string, required): The text to classify
- `threshold` (float, optional): Confidence threshold (0.0-1.0), default: 0.6
- `top_k` (int, optional): Number of top suggestions to return, default: 3

**Response:**
```json
{
  "intent": "update_account",
  "confidence": 0.9534,
  "all_probabilities": [0.9534, 0.0312, 0.0154, ...],
  "top_k_suggestions": [
    {"label": "update_account", "probability": 0.9534},
    {"label": "view_account", "probability": 0.0312},
    {"label": "delete_account", "probability": 0.0154}
  ]
}
```

### 3. Batch Prediction
**POST** `/batch-predict`

Classify multiple texts in a single request (max 100 items).

**Request Body:**
```json
[
  {
    "text": "I want to update my account",
    "threshold": 0.6,
    "top_k": 3
  },
  {
    "text": "How do I reset my password?",
    "threshold": 0.5,
    "top_k": 2
  }
]
```

**Response:**
```json
[
  {
    "intent": "update_account",
    "confidence": 0.9534,
    "all_probabilities": [...],
    "top_k_suggestions": [...]
  },
  {
    "intent": "reset_password",
    "confidence": 0.8823,
    "all_probabilities": [...],
    "top_k_suggestions": [...]
  }
]
```

### 4. Get All Labels
**GET** `/labels`

Retrieve all available intent labels.

**Response:**
```json
{
  "labels": {
    "0": "create_account",
    "1": "update_account",
    "2": "delete_account",
    "3": "reset_password",
    ...
  },
  "total_labels": 10
}
```

### 5. Cache Information
**GET** `/cache-info`

Monitor tokenization cache performance.

**Response:**
```json
{
  "hits": 245,
  "misses": 128,
  "maxsize": 1024,
  "currsize": 128,
  "hit_rate": 0.657
}
```

### 6. Clear Cache
**POST** `/clear-cache`

Clear the tokenization cache.

**Response:**
```json
{
  "message": "Cache cleared successfully",
  "cache_info": "CacheInfo(hits=245, misses=128, maxsize=1024, currsize=0)"
}
```

## Usage Examples

### Using cURL

**Single Prediction:**
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "I need to change my password",
    "threshold": 0.6,
    "top_k": 3
  }'
```

**Batch Prediction:**
```bash
curl -X POST "http://127.0.0.1:8000/batch-predict" \
  -H "Content-Type: application/json" \
  -d '[
    {"text": "Update my account", "threshold": 0.6},
    {"text": "Reset my password", "threshold": 0.6}
  ]'
```

**Health Check:**
```bash
curl http://127.0.0.1:8000/health
```

### Using Python

```python
import requests

# Single prediction
response = requests.post(
    "http://127.0.0.1:8000/predict",
    json={
        "text": "I want to update my account",
        "threshold": 0.6,
        "top_k": 3
    }
)
print(response.json())

# Batch prediction
batch_requests = [
    {"text": "Update my account", "threshold": 0.6},
    {"text": "Reset my password", "threshold": 0.6}
]
response = requests.post(
    "http://127.0.0.1:8000/batch-predict",
    json=batch_requests
)
print(response.json())
```

### Using JavaScript/Node.js

```javascript
// Single prediction
const response = await fetch('http://127.0.0.1:8000/predict', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    text: 'I want to update my account',
    threshold: 0.6,
    top_k: 3
  })
});

const result = await response.json();
console.log(result);
```

## Interactive API Documentation

Once the server is running, visit:
- **Swagger UI**: http://127.0.0.1:8000/docs
- **ReDoc**: http://127.0.0.1:8000/redoc

These provide interactive documentation where you can test all endpoints directly.

## Model Information

- **Model Type**: DistilBERT (fine-tuned for CRM intent classification)
- **Model Location**: `./crm_intent_model_new/`
- **Max Sequence Length**: 128 tokens
- **Tokenizer**: DistilBertTokenizer
- **Device**: GPU (CUDA) if available, otherwise CPU

## Logging

### Log Files

The API maintains comprehensive logs with automatic daily rotation:

- **Main Logs**: `logs/YYYY-MM-DD_api.log`
  - General application logs and events
  - One file per day, automatically rotated at midnight
  - Keeps 30 days of history

- **Request/Response Logs**: `logs/YYYY-MM-DD_api_requests.log`
  - Detailed request and response information
  - Full headers, URL, body, and processing time
  - Sensitive headers are masked for security

### Log Contents

Each request/response pair includes:

**Request Log:**
- Timestamp and method (GET, POST, etc.)
- Full URL with query parameters
- Client IP and port
- All request headers
- Full request body (JSON formatted if applicable)

**Response Log:**
- Status code
- Processing time in seconds
- All response headers
- Full response body (JSON formatted if applicable)

### Example Log Entry

```
================================================================================
REQUEST DETAILS
================================================================================
Timestamp: 2025-12-25T14:35:22.123456
Method: POST
Full URL: http://127.0.0.1:8000/predict?debug=true
Path: /predict
Query Params: {'debug': 'true'}
Client IP: 127.0.0.1
Client Port: 54321

Request Headers:
  host: 127.0.0.1:8000
  content-type: application/json
  user-agent: curl/7.85.0
  accept: */*

Request Body:
{
  "text": "I want to update my account",
  "threshold": 0.6,
  "top_k": 3
}
================================================================================

================================================================================
RESPONSE DETAILS
================================================================================
Timestamp: 2025-12-25T14:35:22.456789
Status Code: 200
Processing Time: 0.334s

Response Headers:
  content-type: application/json
  content-length: 450
  x-process-time: 0.334

Response Body:
{
  "intent": "update_account",
  "confidence": 0.9534,
  "all_probabilities": [...],
  "top_k_suggestions": [...],
  "cached": false
}
================================================================================
```

### Monitoring Logs

**View live logs (Windows):**
```bash
Get-Content -Path ./logs/api_server.log -Wait
```

**View live logs (macOS/Linux):**
```bash
tail -f ./logs/api_server.log
```

**View request/response details:**
```bash
tail -f ./logs/api_server_requests.log
```

### Configuring Logging

Edit `.env` to control logging behavior:

```env
LOG_LEVEL=DEBUG              # DEBUG, INFO, WARNING, ERROR, CRITICAL
LOG_FILE=./logs/api_server.log  # Path to log file (date auto-added)
```

The logs automatically rotate daily. Previous days' logs are preserved with date-based filenames for historical analysis.

## Performance Optimization

### Tokenization Caching
The API caches tokenization results with an LRU cache of 1024 entries. Monitor cache performance:

```bash
curl http://127.0.0.1:8000/cache-info
```

A high `hit_rate` indicates efficient caching. Clear cache if needed:

```bash
curl -X POST http://127.0.0.1:8000/clear-cache
```

### Model Loading
- Model is loaded **once** at server startup
- Tokenizer is cached in memory
- All requests reuse the same model instance
- GPU memory is managed efficiently

## Troubleshooting

### Model Not Loading
Ensure the `crm_intent_model_new` directory exists with required files:
- `config.json`
- `tokenizer_config.json`
- `vocab.txt`
- `model.safetensors` or `pytorch_model.bin`
- `label_mapping.json`

### CUDA/GPU Issues
If you encounter GPU errors, the API automatically falls back to CPU. Check device:

```bash
curl http://127.0.0.1:8000/health
```

### High Latency
1. Check cache hit rate with `/cache-info`
2. Monitor batch sizes (max 100)
3. Ensure GPU is available (check health endpoint)
4. Consider running on a machine with GPU

### Port Already in Use
Change the port in `api_server.py` or kill the process using the port:

```bash
# Windows
netstat -ano | findstr :8000
taskkill /PID <PID> /F

# macOS/Linux
lsof -i :8000
kill -9 <PID>
```

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| torch | >=2.0.0 | Deep learning framework |
| transformers | >=4.30.0 | Pre-trained models and tokenizers |
| fastapi | >=0.100.0 | Web framework |
| uvicorn | >=0.23.0 | ASGI server |
| pydantic | >=2.0.0 | Data validation |

## Project Structure

```
.
├── api_server.py           # Main FastAPI application
├── run_inference.py        # Original inference script
├── requirements.txt        # Python dependencies
├── README.md              # This file
└── crm_intent_model_new/  # Fine-tuned model
    ├── config.json
    ├── model.safetensors
    ├── tokenizer_config.json
    ├── vocab.txt
    ├── label_mapping.json
    └── checkpoint-*/
```

## Advanced Configuration

### Modify Cache Size
Edit `cached_tokenize` function in `api_server.py`:
```python
@lru_cache(maxsize=2048)  # Increase from 1024
def cached_tokenize(text: str, max_length: int = MAX_LENGTH):
    ...
```

### Modify Batch Size Limit
Edit `/batch-predict` endpoint:
```python
if len(requests) > 500:  # Change from 100
    raise HTTPException(...)
```

### Production Deployment

For production, consider using a process manager:

```bash
# Using Gunicorn with Uvicorn workers
pip install gunicorn
gunicorn api_server:app --workers 4 --worker-class uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000
```

## License

[Add your license information here]

## Contact & Support

For issues or questions, please contact the development team.
