import json
import torch
import logging
import logging.handlers
import os
from pathlib import Path
from functools import lru_cache
from typing import Optional, List, Tuple
from datetime import datetime
import hashlib

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
import uvicorn
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from dotenv import load_dotenv
from starlette.middleware.base import BaseHTTPMiddleware
import time
import io

# Load environment variables
load_dotenv()

# Configuration
OUTPUT_DIR = Path(os.getenv("MODEL_PATH", "./model"))
MAX_LENGTH = int(os.getenv("MAX_SEQUENCE_LENGTH", "128"))
TOKEN_CACHE_SIZE = int(os.getenv("TOKEN_CACHE_SIZE", "1024"))
QUERY_CACHE_FILE = Path(os.getenv("QUERY_CACHE_FILE", "./query_cache.json"))
BATCH_PREDICTION_LIMIT = int(os.getenv("BATCH_PREDICTION_LIMIT", "100"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FILE = Path(os.getenv("LOG_FILE", "./logs/api_server.log"))

# Create logs directory if it doesn't exist
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

# Setup logging with daily rotation
def setup_logging():
    """Setup logging with daily file rotation and separate request/response logging"""
    
    # Create date-based logger name and path
    log_dir = LOG_FILE.parent
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Main logger with daily rotation
    main_logger = logging.getLogger("main")
    main_logger.setLevel(getattr(logging, LOG_LEVEL))
    
    # Create rotating file handler (daily rotation at midnight)
    # Uses date format in filename
    rotating_handler = logging.handlers.TimedRotatingFileHandler(
        filename=str(LOG_FILE),
        when="midnight",
        interval=1,
        backupCount=30,  # Keep 30 days of logs
        utc=False
    )
    
    # Custom naming scheme for daily logs: <date>_api.log
    def namer(name):
        # Extract date from rotation and format as YYYY-MM-DD_api.log
        import re
        match = re.search(r'\.(\d{4})-(\d{2})-(\d{2})', name)
        if match:
            year, month, day = match.groups()
            return f"{log_dir}/{year}-{month}-{day}_api.log"
        return name
    
    rotating_handler.namer = namer
    
    # Formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    rotating_handler.setFormatter(formatter)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    
    main_logger.addHandler(rotating_handler)
    main_logger.addHandler(console_handler)
    
    # Request/Response logger with daily rotation
    request_logger = logging.getLogger("request_response")
    request_logger.setLevel(logging.INFO)
    request_logger.propagate = False
    
    # Request/Response file handler
    request_rotating_handler = logging.handlers.TimedRotatingFileHandler(
        filename=str(log_dir / "api_requests.log"),
        when="midnight",
        interval=1,
        backupCount=30,
        utc=False
    )
    
    def request_namer(name):
        import re
        match = re.search(r'\.(\d{4})-(\d{2})-(\d{2})', name)
        if match:
            year, month, day = match.groups()
            return f"{log_dir}/{year}-{month}-{day}_api_requests.log"
        return name
    
    request_rotating_handler.namer = request_namer
    
    # Detailed formatter for requests
    request_formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    request_rotating_handler.setFormatter(request_formatter)
    
    request_logger.addHandler(request_rotating_handler)
    
    return main_logger, request_logger

logger, request_logger = setup_logging()

# Device configuration
device_name = os.getenv("DEVICE", "auto")
if device_name == "auto":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
else:
    DEVICE = torch.device(device_name)

# Models will be loaded once at startup
tokenizer = None
model = None
id2label = None


class QueryCache:
    """Manages query caching to disk and memory"""
    
    def __init__(self, cache_file: Path):
        self.cache_file = cache_file
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        self.cache = self._load_cache()
    
    def _load_cache(self) -> dict:
        """Load cache from file"""
        if self.cache_file.exists():
            try:
                with open(self.cache_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"Error loading cache file: {e}")
                return {}
        return {}
    
    def _save_cache(self):
        """Save cache to file"""
        try:
            with open(self.cache_file, 'w') as f:
                json.dump(self.cache, f, indent=2, default=str)
        except Exception as e:
            logger.error(f"Error saving cache file: {e}")
    
    def _generate_key(self, text: str, threshold: float) -> str:
        """Generate cache key from text and threshold"""
        combined = f"{text.strip().lower()}:{threshold}"
        return hashlib.md5(combined.encode()).hexdigest()
    
    def get(self, text: str, threshold: float) -> Optional[dict]:
        """Get cached result if exists"""
        key = self._generate_key(text, threshold)
        return self.cache.get(key)
    
    def set(self, text: str, threshold: float, result: dict):
        """Cache a prediction result"""
        key = self._generate_key(text, threshold)
        self.cache[key] = {
            "text": text,
            "threshold": threshold,
            "result": result,
            "timestamp": datetime.now().isoformat(),
            "hits": self.cache.get(key, {}).get("hits", 0) + 1 if key in self.cache else 1
        }
        self._save_cache()
        logger.debug(f"Cached query: {key[:8]}...")
    
    def get_stats(self) -> dict:
        """Get cache statistics"""
        total_queries = len(self.cache)
        total_hits = sum(item.get("hits", 0) for item in self.cache.values())
        return {
            "total_unique_queries": total_queries,
            "total_hits": total_hits,
            "cache_file_size_kb": self.cache_file.stat().st_size / 1024 if self.cache_file.exists() else 0
        }
    
    def clear(self):
        """Clear all cache"""
        self.cache = {}
        if self.cache_file.exists():
            self.cache_file.unlink()
        logger.info("Query cache cleared")


# Initialize query cache
query_cache = QueryCache(QUERY_CACHE_FILE)


class InputText(BaseModel):
    """Request model for inference"""
    text: str
    threshold: float = 0.6
    top_k: int = 3


class SuggestionItem(BaseModel):
    """Model for top-k suggestion items"""
    label: str
    probability: float


class PredictionResponse(BaseModel):
    """Response model for inference"""
    intent: Optional[str]
    confidence: float
    all_probabilities: List[float]
    top_k_suggestions: Optional[List[SuggestionItem]]
    cached: bool = False


class LoggingMiddleware(BaseHTTPMiddleware):
    """Middleware to log all requests and responses with full details"""
    
    async def dispatch(self, request: Request, call_next):
        start_time = time.time()
        request_body = ""
        request_headers = dict(request.headers)
        
        # Capture request body
        try:
            if request.method in ["POST", "PUT", "PATCH"]:
                body = await request.body()
                request_body = body.decode() if body else ""
                request._body = body  # Re-attach body for handler
        except Exception as e:
            logger.error(f"Error reading request body: {e}")
        
        # Log basic request info
        logger.info(
            f"REQUEST | Method: {request.method} | Path: {request.url.path} | "
            f"Client: {request.client.host if request.client else 'Unknown'}"
        )
        
        # Log full request details to request logger
        request_log = self._format_request_log(request, request_headers, request_body)
        request_logger.info(request_log)
        
        # Call the actual handler
        response = await call_next(request)
        
        # Calculate processing time
        process_time = time.time() - start_time
        
        # Capture response body
        response_body = b""
        try:
            async for chunk in response.body_iterator:
                response_body += chunk
            
            # Create new response with the body
            from starlette.responses import Response as StarletteResponse
            response = StarletteResponse(
                content=response_body,
                status_code=response.status_code,
                headers=dict(response.headers),
                media_type=response.media_type
            )
        except Exception as e:
            logger.error(f"Error capturing response body: {e}")
        
        # Log basic response info
        logger.info(
            f"RESPONSE | Status: {response.status_code} | "
            f"Duration: {process_time:.3f}s"
        )
        
        # Log full response details to request logger
        response_headers = dict(response.headers)
        response_log = self._format_response_log(response, response_headers, response_body, process_time)
        request_logger.info(response_log)
        
        # Add custom header with processing time
        response.headers["X-Process-Time"] = str(process_time)
        
        return response
    
    def _format_request_log(self, request: Request, headers: dict, body: str) -> str:
        """Format detailed request log"""
        log_parts = [
            "\n" + "="*80,
            "REQUEST DETAILS",
            "="*80,
            f"Timestamp: {datetime.now().isoformat()}",
            f"Method: {request.method}",
            f"Full URL: {request.url}",
            f"Path: {request.url.path}",
            f"Query Params: {dict(request.query_params)}",
            f"Client IP: {request.client.host if request.client else 'Unknown'}",
            f"Client Port: {request.client.port if request.client else 'Unknown'}",
            "\nRequest Headers:",
            self._format_headers(headers)
        ]
        
        if body:
            log_parts.append("\nRequest Body:")
            try:
                body_json = json.loads(body)
                log_parts.append(json.dumps(body_json, indent=2))
            except:
                log_parts.append(body[:1000])  # Limit body size
        
        log_parts.append("="*80)
        return "\n".join(log_parts)
    
    def _format_response_log(self, response, headers: dict, body: bytes, process_time: float) -> str:
        """Format detailed response log"""
        body_str = body.decode() if body else ""
        
        log_parts = [
            "\n" + "="*80,
            "RESPONSE DETAILS",
            "="*80,
            f"Timestamp: {datetime.now().isoformat()}",
            f"Status Code: {response.status_code}",
            f"Processing Time: {process_time:.3f}s",
            "\nResponse Headers:",
            self._format_headers(headers)
        ]
        
        if body_str:
            log_parts.append("\nResponse Body:")
            try:
                body_json = json.loads(body_str)
                log_parts.append(json.dumps(body_json, indent=2))
            except:
                log_parts.append(body_str[:2000])  # Limit body size
        
        log_parts.append("="*80)
        return "\n".join(log_parts)
    
    def _format_headers(self, headers: dict) -> str:
        """Format headers for logging"""
        lines = []
        for key, value in headers.items():
            # Mask sensitive headers
            if key.lower() in ['authorization', 'password', 'secret', 'token', 'apikey']:
                value = "***MASKED***"
            lines.append(f"  {key}: {value}")
        return "\n".join(lines) if lines else "  (no headers)"


def load_model_and_tokenizer():
    """Load model, tokenizer, and label mapping - called once at startup"""
    global tokenizer, model, id2label
    
    logger.info("Loading tokenizer...")
    tokenizer = DistilBertTokenizer.from_pretrained(OUTPUT_DIR)
    
    logger.info("Loading model...")
    model = DistilBertForSequenceClassification.from_pretrained(OUTPUT_DIR)
    model.to(DEVICE)
    model.eval()
    
    logger.info("Loading label mapping...")
    with open(OUTPUT_DIR / "label_mapping.json", "r") as f:
        mappings = json.load(f)
        id2label = {int(k): v for k, v in mappings["id2label"].items()}
    
    logger.info(f"Model loaded on device: {DEVICE}")
    logger.info(f"Total labels: {len(id2label)}")
    logger.info(f"Max sequence length: {MAX_LENGTH}")
    logger.info(f"Token cache size: {TOKEN_CACHE_SIZE}")


@lru_cache(maxsize=TOKEN_CACHE_SIZE)
def cached_tokenize(text: str, max_length: int = MAX_LENGTH):
    """Cache tokenization results for identical inputs"""
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        padding=True
    )
    return inputs


def predict(
    text: str,
    threshold: float = 0.6,
    top_k: int = 3
) -> Tuple[Optional[str], float, List[float], Optional[List[dict]], bool]:
    """
    Predict intent for given text
    
    Args:
        text: Input text to classify
        threshold: Confidence threshold for prediction
        top_k: Number of top suggestions to return if confidence is low
        
    Returns:
        Tuple of (predicted_intent, confidence, all_probabilities, top_k_suggestions, is_cached)
    """
    if model is None or tokenizer is None or id2label is None:
        raise RuntimeError("Model not loaded. Call load_model_and_tokenizer() first.")
    
    # Check query cache first
    cached_result = query_cache.get(text, threshold)
    if cached_result:
        logger.info(f"Cache HIT for query: {text[:50]}...")
        result = cached_result["result"]
        return (
            result["intent"],
            result["confidence"],
            result["all_probabilities"],
            result["top_k_suggestions"],
            True  # Mark as cached
        )
    
    logger.debug(f"Cache MISS for query: {text[:50]}...")
    
    # Get tokenized inputs (cached if same input)
    inputs = cached_tokenize(text)
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    
    # Inference
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        conf, pred = probs.max(dim=-1)
        pred_id = int(pred.item())
        confidence = float(conf.item())
    
    probs_list = probs.cpu().squeeze().tolist()
    
    # Always generate top-k suggestions
    topk = sorted(
        enumerate(probs_list),
        key=lambda x: x[1],
        reverse=True
    )[:top_k]
    topk_suggestions = [
        {"label": id2label[idx], "probability": float(p)}
        for idx, p in topk
    ]
    
    # Always return the highest confidence prediction as intent
    # Threshold is informational only - client can decide if confidence is acceptable
    predicted_intent = id2label[pred_id]
    
    # Cache the result
    result_to_cache = {
        "intent": predicted_intent,
        "confidence": confidence,
        "all_probabilities": probs_list,
        "top_k_suggestions": topk_suggestions
    }
    query_cache.set(text, threshold, result_to_cache)
    
    return predicted_intent, confidence, probs_list, topk_suggestions, False


# Initialize FastAPI app
app = FastAPI(
    title=os.getenv("API_TITLE", "CRM Intent Classification API"),
    description="FastAPI server for fine-tuned DistilBERT intent classification",
    version=os.getenv("API_VERSION", "1.0.0")
)

# Add logging middleware
app.add_middleware(LoggingMiddleware)


@app.on_event("startup")
async def startup_event():
    """Load model at startup"""
    logger.info("=" * 60)
    logger.info("Starting up API server...")
    logger.info(f"Device: {DEVICE}")
    logger.info(f"Model Path: {OUTPUT_DIR}")
    logger.info(f"Cache File: {QUERY_CACHE_FILE}")
    logger.info(f"Log File: {LOG_FILE}")
    load_model_and_tokenizer()
    cache_stats = query_cache.get_stats()
    logger.info(f"Query Cache Stats: {cache_stats}")
    logger.info("API server ready!")
    logger.info("=" * 60)


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup at shutdown"""
    logger.info("=" * 60)
    logger.info("Shutting down API server...")
    if model is not None and hasattr(model, 'cpu'):
        model.cpu()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    cache_stats = query_cache.get_stats()
    logger.info(f"Final Query Cache Stats: {cache_stats}")
    logger.info("API server shutdown complete")
    logger.info("=" * 60)


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "device": str(DEVICE),
        "num_labels": len(id2label) if id2label else 0
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict_intent(request: InputText):
    """
    Predict intent for the given text
    
    Args:
        request: InputText containing text to classify, threshold, and top_k
        
    Returns:
        PredictionResponse with intent, confidence, and probabilities
    """
    try:
        # Validate input
        if not request.text or len(request.text.strip()) == 0:
            logger.warning("Empty text provided for prediction")
            raise HTTPException(
                status_code=400,
                detail="Text cannot be empty"
            )
        
        if not 0.0 <= request.threshold <= 1.0:
            logger.warning(f"Invalid threshold: {request.threshold}")
            raise HTTPException(
                status_code=400,
                detail="Threshold must be between 0.0 and 1.0"
            )
        
        # Perform prediction
        intent, confidence, probs, topk, is_cached = predict(
            request.text,
            threshold=request.threshold,
            top_k=request.top_k
        )
        
        # Convert topk dicts to SuggestionItem objects
        suggestions = [SuggestionItem(**item) for item in topk] if topk else None
        
        response = PredictionResponse(
            intent=intent,
            confidence=confidence,
            all_probabilities=probs,
            top_k_suggestions=suggestions,
            cached=is_cached
        )
        
        logger.info(
            f"Prediction: intent={intent}, confidence={confidence:.4f}, "
            f"cached={is_cached}, text_len={len(request.text)}"
        )
        
        return response
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


@app.post("/batch-predict")
async def batch_predict(requests: List[InputText]):
    """
    Predict intents for multiple texts in batch
    
    Args:
        requests: List of InputText objects
        
    Returns:
        List of PredictionResponse objects
    """
    try:
        if len(requests) > BATCH_PREDICTION_LIMIT:
            logger.warning(f"Batch size {len(requests)} exceeds limit {BATCH_PREDICTION_LIMIT}")
            raise HTTPException(
                status_code=400,
                detail=f"Batch size cannot exceed {BATCH_PREDICTION_LIMIT}"
            )
        
        logger.info(f"Processing batch of {len(requests)} predictions")
        results = []
        
        for idx, req in enumerate(requests):
            if not req.text or len(req.text.strip()) == 0:
                logger.warning(f"Empty text in batch item {idx}")
                results.append({
                    "error": "Text cannot be empty",
                    "intent": None,
                    "confidence": 0.0,
                    "all_probabilities": [],
                    "top_k_suggestions": None,
                    "cached": False
                })
                continue
            
            intent, confidence, probs, topk, is_cached = predict(
                req.text,
                threshold=req.threshold,
                top_k=req.top_k
            )
            
            suggestions = [SuggestionItem(**item) for item in topk] if topk else None
            
            results.append({
                "intent": intent,
                "confidence": confidence,
                "all_probabilities": probs,
                "top_k_suggestions": suggestions,
                "cached": is_cached
            })
        
        logger.info(f"Batch processing complete: {len(results)} items")
        return results
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Batch prediction failed: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Batch prediction failed: {str(e)}"
        )


@app.get("/labels")
async def get_labels():
    """Get all available intent labels"""
    if id2label is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded"
        )
    return {
        "labels": id2label,
        "total_labels": len(id2label)
    }


@app.get("/cache-info")
async def get_cache_info():
    """Get tokenization cache statistics"""
    info = cached_tokenize.cache_info()
    query_stats = query_cache.get_stats()
    
    logger.info(f"Cache info requested: token_hits={info.hits}, query_unique={query_stats['total_unique_queries']}")
    
    return {
        "tokenization_cache": {
            "hits": info.hits,
            "misses": info.misses,
            "maxsize": info.maxsize,
            "currsize": info.currsize,
            "hit_rate": info.hits / (info.hits + info.misses) if (info.hits + info.misses) > 0 else 0
        },
        "query_cache": query_stats
    }


@app.post("/clear-cache")
async def clear_cache():
    """Clear all caches (tokenization and query)"""
    cached_tokenize.cache_clear()
    query_cache.clear()
    
    logger.info("Both caches cleared by user request")
    
    return {
        "message": "All caches cleared successfully",
        "tokenization_cache": str(cached_tokenize.cache_info()),
        "query_cache": "Cleared"
    }


if __name__ == "__main__":
    # Run the server
    # Command to run: python api_server.py
    # Or with custom host/port: python api_server.py --host 0.0.0.0 --port 8080
    host = os.getenv("SERVER_HOST", "127.0.0.1")
    port = int(os.getenv("SERVER_PORT", "8000"))
    
    logger.info(f"Starting server on {host}:{port}")
    
    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level=LOG_LEVEL.lower()
    )
