# Configuration and Caching Guide

## Environment Configuration (.env)

The application uses a `.env` file for configuration management. This allows you to customize behavior without modifying code.

### Available Configuration Variables

```env
# Server Configuration
SERVER_HOST=127.0.0.1          # Server host address
SERVER_PORT=8000               # Server port
SERVER_LOG_LEVEL=info          # Server log level

# Model Configuration
MODEL_PATH=./intent_model       # Path to fine-tuned model
MAX_SEQUENCE_LENGTH=128         # Maximum token sequence length

# Cache Configuration
TOKEN_CACHE_SIZE=1024           # LRU cache size for tokenization
QUERY_CACHE_FILE=./query_cache.json  # Path to query cache file

# Logging Configuration
LOG_FILE=./logs/api_server.log  # Log file path
LOG_LEVEL=INFO                  # Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
LOG_FORMAT=json                 # Log format (currently supports standard format)

# API Configuration
API_TITLE=CRM Intent Classification API
API_VERSION=1.0.0
BATCH_PREDICTION_LIMIT=100      # Maximum batch size for batch predictions

# Device Configuration
DEVICE=auto                     # Device to use (auto, cuda, cpu)
```

### Setup

1. **Copy the example file:**
   ```bash
   copy .env.example .env  # Windows
   cp .env.example .env    # macOS/Linux
   ```

2. **Edit .env with your settings:**
   ```bash
   # Example: Use GPU on different port
   SERVER_PORT=8080
   DEVICE=cuda
   LOG_LEVEL=DEBUG
   ```

3. **The application will automatically load these settings on startup**

---

## Logging Middleware

The API includes a comprehensive logging middleware that captures all HTTP requests and responses with automatic daily rotation.

### Logging Features

1. **Dual Log Files:**
   - **General Logs** (`<date>_api.log`): Application events, cache info, startup/shutdown
   - **Request/Response Logs** (`<date>_api_requests.log`): Full HTTP details for each request

2. **Daily Automatic Rotation:**
   - Logs rotate automatically at midnight
   - Previous days' logs are preserved with date-based filenames
   - Keeps 30 days of historical logs

3. **Full Request Capture:**
   - HTTP method, full URL, path, and query parameters
   - Client IP address and port
   - All request headers
   - Complete request body (formatted as JSON if applicable)

4. **Full Response Capture:**
   - HTTP status code
   - Processing time in milliseconds
   - All response headers
   - Complete response body (formatted as JSON if applicable)

5. **Security:**
   - Sensitive headers (Authorization, Password, Token, etc.) are masked
   - Large response bodies are truncated to prevent log bloat
   - Each log entry clearly separated with delimiters

### Log File Format

Logs are created in the `./logs/` directory with date-based naming:

```
logs/
├── 2025-12-25_api.log
├── 2025-12-25_api_requests.log
├── 2025-12-24_api.log
├── 2025-12-24_api_requests.log
└── ...
```

Each file contains logs for that specific date, automatically created and rotated.

### Example Log Content

**Main Log (`<date>_api.log`):**
```
2025-12-25 14:35:20 - main - INFO - Starting up API server...
2025-12-25 14:35:20 - main - INFO - Device: cuda
2025-12-25 14:35:20 - main - INFO - Model Path: ./crm_intent_model_new
2025-12-25 14:35:21 - main - INFO - Loading tokenizer...
2025-12-25 14:35:21 - main - INFO - Model loaded on device: cuda
2025-12-25 14:35:22 - main - INFO - REQUEST | Method: POST | Path: /predict | Client: 127.0.0.1
2025-12-25 14:35:22 - main - INFO - Cache MISS for query: I want to update my account...
2025-12-25 14:35:22 - main - INFO - Prediction: intent=update_account, confidence=0.9534, cached=False
2025-12-25 14:35:22 - main - INFO - RESPONSE | Status: 200 | Duration: 0.334s
```

**Request/Response Log (`<date>_api_requests.log`):**
```
2025-12-25 14:35:22 - REQUEST DETAILS
================================================================================
Timestamp: 2025-12-25T14:35:22.123456
Method: POST
Full URL: http://127.0.0.1:8000/predict
Path: /predict
Query Params: {}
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

2025-12-25 14:35:22 - RESPONSE DETAILS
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

### Viewing Logs

**View current day's main logs:**
```bash
# Windows
Get-Content -Path ./logs/*_api.log -Wait

# macOS/Linux
tail -f ./logs/*_api.log
```

**View current day's request/response logs:**
```bash
# Windows
Get-Content -Path ./logs/*_api_requests.log -Wait

# macOS/Linux
tail -f ./logs/*_api_requests.log
```

**View specific date's logs:**
```bash
# Windows
Get-Content -Path ./logs/2025-12-25_api.log

# macOS/Linux
cat ./logs/2025-12-25_api.log
```

### Configuring Logging

Update `.env` to customize logging:

```env
LOG_LEVEL=INFO                      # DEBUG, INFO, WARNING, ERROR, CRITICAL
LOG_FILE=./logs/api_server.log      # Base log file path (date auto-appended)
```

**Log Levels:**
- **DEBUG**: Detailed information for diagnosing problems (verbose)
- **INFO**: General information about application operations (recommended)
- **WARNING**: Warning messages for potentially harmful situations
- **ERROR**: Error messages for serious problems
- **CRITICAL**: Critical messages for very serious errors

### Log Rotation Details

The logging system uses `TimedRotatingFileHandler` which:
- Automatically rotates logs at midnight UTC
- Renames previous day's log file with date prefix
- Keeps 30 days of historical logs automatically
- Creates new log file for the new day

**Example rotation sequence:**
```
Day 1 (Dec 25):  ./logs/api_server.log
                 (at midnight, renamed to)
                 ./logs/2025-12-25_api.log
                 
Day 2 (Dec 26):  ./logs/api_server.log (new)
                 (previous: ./logs/2025-12-25_api.log)
```

---

## Logging Middleware (Legacy)

---

## Query Caching System

The API includes an intelligent query caching system that stores prediction results for identical queries. This dramatically improves latency for repeated requests.

### How It Works

1. **Query Hashing:** Each unique combination of text + threshold is hashed using MD5
2. **Cache Storage:** Results are stored in a JSON file (`query_cache.json`)
3. **Hit Detection:** Incoming queries are checked against cache before inference
4. **Performance Tracking:** Cache tracks hits and maintains usage statistics

### Query Cache File Structure

```json
{
  "a1b2c3d4e5f6...": {
    "text": "I want to update my account",
    "threshold": 0.6,
    "result": {
      "intent": "update_account",
      "confidence": 0.9534,
      "all_probabilities": [...],
      "top_k_suggestions": [...]
    },
    "timestamp": "2025-12-25T14:35:22.456789",
    "hits": 5
  },
  "f6e5d4c3b2a1...": {
    ...
  }
}
```

### Using Query Cache

#### Check Cache Status

```bash
curl http://127.0.0.1:8000/cache-info
```

Response:
```json
{
  "tokenization_cache": {
    "hits": 45,
    "misses": 12,
    "maxsize": 1024,
    "currsize": 12,
    "hit_rate": 0.789
  },
  "query_cache": {
    "total_unique_queries": 8,
    "total_hits": 37,
    "cache_file_size_kb": 4.256
  }
}
```

#### Clear All Caches

```bash
curl -X POST http://127.0.0.1:8000/clear-cache
```

Response:
```json
{
  "message": "All caches cleared successfully",
  "tokenization_cache": "CacheInfo(hits=0, misses=0, maxsize=1024, currsize=0)",
  "query_cache": "Cleared"
}
```

### Cache Performance Indicators

**Tokenization Cache Hit Rate:**
- Measures how often the same token sequences are reused
- Higher is better (should be >50% in production)

**Query Cache:**
- `total_unique_queries`: Number of different queries processed
- `total_hits`: Total number of cache hits
- `cache_file_size_kb`: Storage used by query cache

### Best Practices

1. **Monitor hit rates:** Use `/cache-info` to track cache effectiveness
2. **Clear periodically:** If model is updated, clear cache with `/clear-cache`
3. **File cleanup:** Query cache file persists across restarts (intentional for consistency)
4. **Storage:** Monitor `query_cache.json` file size in production

---

## Response Enhancements

All prediction responses now include a `cached` flag:

```json
{
  "intent": "update_account",
  "confidence": 0.9534,
  "all_probabilities": [...],
  "top_k_suggestions": [...],
  "cached": false
}
```

- `cached: true` - Result was retrieved from cache (instant)
- `cached: false` - Result required model inference

### Processing Time Header

All responses include an `X-Process-Time` header:

```bash
curl -i http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Update my account"}'

# Response headers include:
# X-Process-Time: 0.334
```

---

## Multi-Level Caching Strategy

The API employs two levels of caching for optimal performance:

### Level 1: Tokenization Cache (In-Memory)
- **What:** Tokenization results for identical inputs
- **Where:** RAM (LRU cache)
- **Size:** Configurable (default 1024 entries)
- **Benefit:** Fast tokenization for repeated inputs

### Level 2: Query Cache (Persistent)
- **What:** Full prediction results
- **Where:** Disk (JSON file)
- **Size:** Unlimited (limited by disk space)
- **Benefit:** Results survive API restarts

### Cache Hit Scenarios

1. **Identical query (same text + threshold):**
   - Result retrieved from query cache (file)
   - No tokenization, no inference
   - Response time: <10ms

2. **Same tokenization, different threshold:**
   - Tokenization retrieved from cache
   - Inference runs (fast)
   - Response time: ~50-100ms

3. **New query:**
   - Tokenization and inference both run
   - Results cached for future use
   - Response time: ~300-400ms

---

## Monitoring and Troubleshooting

### View Real-Time Logs

```bash
# Windows
Get-Content -Path ./logs/api_server.log -Wait

# macOS/Linux
tail -f ./logs/api_server.log
```

### Enable Debug Logging

Update `.env`:
```env
LOG_LEVEL=DEBUG
```

Then restart the server. Debug logs will show:
- Cache hits/misses
- Detailed inference steps
- Tokenization details

### Check Model Status

```bash
curl http://127.0.0.1:8000/health
```

### Performance Analysis

Monitor three metrics:

1. **Tokenization Cache Hit Rate**
   - `(hits) / (hits + misses)`
   - Target: >70% for production

2. **Query Cache Usage**
   - Compare `total_unique_queries` to batch requests
   - More unique queries = lower hit rate

3. **Response Times**
   - Cached: <10ms
   - With tokenization cache: 50-100ms
   - Fresh inference: 300-400ms

---

## Security Considerations

### .env File Security

⚠️ **IMPORTANT:** Never commit `.env` to version control!

The `.gitignore` file already excludes `.env`, but verify:

```bash
git status
# Should NOT show .env in uncommitted files
```

### Query Cache Privacy

Query cache stores user text. Consider:
- Running cache cleanup in production if privacy is critical
- Using environment variables to disable query caching if needed
- Monitoring `query_cache.json` access

---

## Production Deployment

### Recommended Configuration

```env
SERVER_HOST=0.0.0.0
SERVER_PORT=8000
LOG_LEVEL=INFO
TOKEN_CACHE_SIZE=2048
BATCH_PREDICTION_LIMIT=50
DEVICE=cuda
```

### Using Process Manager

Example with Gunicorn:

```bash
pip install gunicorn

gunicorn api_server:app \
  --workers 4 \
  --worker-class uvicorn.workers.UvicornWorker \
  --bind 0.0.0.0:8000 \
  --log-config ./logging.conf
```

### Docker Deployment

```dockerfile
FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# Use environment from .env
ENV PYTHONUNBUFFERED=1

CMD ["python", "api_server.py"]
```

Build and run:
```bash
docker build -t crm-intent-api .
docker run --env-file .env -p 8000:8000 crm-intent-api
```

---

## Summary

| Feature | Benefit | Configuration |
|---------|---------|---|
| **Environment Variables** | Easy config management | `.env` file |
| **Logging Middleware** | Request/response visibility | `LOG_LEVEL`, `LOG_FILE` |
| **Query Caching** | Instant responses for repeated queries | `QUERY_CACHE_FILE` |
| **Tokenization Cache** | Fast token generation | `TOKEN_CACHE_SIZE` |
| **Processing Time Tracking** | Performance monitoring | `X-Process-Time` header |
| **Cache Statistics** | Cache performance analysis | `/cache-info` endpoint |

All features work together to provide a production-ready, high-performance CRM intent classification API.
