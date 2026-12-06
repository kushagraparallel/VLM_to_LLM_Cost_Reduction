# Architecture

## Two comparable paths

### Direct VLM baseline
The image and the user's prompt are sent to a configured vision-capable model. The user's prompt is passed unchanged.

### Structured OCR/object pipeline
1. Validate and decode the uploaded image.
2. Run PaddleOCR to extract recognized text and geometry.
3. Run YOLO26 Nano through OpenVINO to detect objects and bounding boxes.
4. Normalize detections and OCR regions into a versioned JSON representation, including pixel/normalized bounding boxes and bounded geometric relationships such as left-of, above, overlap, and below.
5. Send that representation and the exact same user prompt to a text-capable LLM. This path adds a separate system instruction explaining that the supplied structured representation is the pipeline's internal visual evidence, not a literal image.

## Boundaries
- API routes handle HTTP validation and response shaping only.
- Vision services own PaddleOCR and YOLO/OpenVINO lifecycle and inference.
- A representation builder converts OCR and detections into provider-neutral JSON.
- LLM and VLM provider adapters encapsulate provider SDKs, model identifiers, token metadata, errors, and usage reporting.
- Evaluation services normalize latency, usage, cost estimates, errors, and user preference feedback.
- Persistence is isolated behind a repository interface; SQLite is suitable for local experiments, while hosted deployments should use a managed database.

## Fairness and measurement
- Keep the user prompt byte-for-byte identical between paths.
- Do not send the original image to the structured LLM call.
- Record preprocessing, provider-call, and total elapsed time separately.
- Report provider-reported usage when available; distinguish missing usage from zero usage.
- Treat cost as an estimate derived from configurable per-model rates, not as a billing statement.
- Preserve errors and partial results instead of silently comparing an answer against a failed run.
- The JSON evidence sent to the structured path's text LLM is compacted (processing timings, OCR polygons/pixel boxes, and detection class ids/pixel boxes are dropped; the frontend and persisted record still get the full `ImageStructure`) and bounded to an approximate `STRUCTURED_EVIDENCE_MAX_TOKENS` budget (default 6000), dropping lowest-confidence OCR regions and detections first if needed. This keeps the prompt clear of small-context providers' hard limits (e.g. Groq's 8K-token models) and applies the same cap across providers for a fair comparison, rather than only to whichever provider would otherwise error.

## OCR model selection
paddleocr's own default for `lang="en"` pairs a heavy `PP-OCRv5_server_det` detection backbone with an already-lightweight `en_PP-OCRv5_mobile_rec` recognizer. Detection runs over the whole image and is typically the dominant cost of a CPU OCR call, so `app/services/paddle_ocr.py` pins the mobile detector for English by default (same recognizer paddleocr would have chosen). `PADDLEOCR_DETECTION_MODEL_NAME`/`PADDLEOCR_RECOGNITION_MODEL_NAME` override this per environment; any other `PADDLEOCR_LANGUAGE` falls back to paddleocr's own default pairing, since its per-language model table is not replicated here.

## OCR runs in its own process
PaddleOCR's `predict()` call holds Python's GIL for its entire duration without releasing it (confirmed empirically: a concurrent thread doing nothing but `time.sleep()` was starved for the whole call, even with idle CPU cores available; capping its internal thread count made no difference). Dispatched through `run_in_threadpool` like other blocking calls, this would starve every other concurrent call sharing the process - including the direct-VLM provider call and YOLO detection - for just as long, defeating their intended concurrency. `app/services/ocr_process_pool.py` instead runs OCR in a separate worker process (`ProcessPoolExecutor`, size `OCR_PROCESS_POOL_WORKERS`, default 1), which has its own independent GIL. The process is warmed up at startup alongside the other models and shut down on exit. YOLO/OpenVINO does not need this: measured in isolation, it does not hold the GIL for any meaningful duration.

## Model loading
Heavy models are initialized lazily (`lru_cache`-wrapped getters) and reused within the process; loading never happens at module import time, so importing these modules for health checks and tests stays cheap. When the HTTP server starts, `app/main.py`'s lifespan handler calls each getter once (`PRELOAD_MODELS_ON_STARTUP`, default enabled) so PaddleOCR and the YOLO/OpenVINO detector are already loaded before the first request, instead of the first request paying that latency. Preloading is per-model and best-effort: a failure (e.g. a missing exported OpenVINO model) is logged and does not stop the server from starting; that model simply falls back to lazy initialization on its first real use. Set `PRELOAD_MODELS_ON_STARTUP=false` to keep fully lazy loading (e.g. for a fast-starting dev/test process). OpenVINO model export/download artifacts should be kept out of Git.

## Logging and concurrency

- `POST /api/v1/compare` runs both paths concurrently but returns one JSON response only once both have finished. `POST /api/v1/compare/stream` runs the same two paths concurrently and streams a Server-Sent Event per path the moment that path finishes (`direct_vlm`, `structured_pipeline`, in whichever order they complete), followed by a `comparison` summary and a `done` event; this lets a client render each result independently instead of waiting for the slower path.
- Configure application logging through `LOG_LEVEL` (defaults to `INFO`); use `DEBUG` for local troubleshooting.
- Request middleware records request start/completion, HTTP status, duration, and an optional caller-supplied `X-Request-ID`. It does not log prompts, credentials, or image contents.
- Route, OCR, detector, comparison, provider, and SQLite operations log stage start/completion and failures with durations or item counts where useful.
- Synchronous provider SDK calls, image decoding/normalization, OCR, object detection, SQLite operations, representation construction, and pricing-file reads are dispatched through Starlette's thread pool from async routes/services. Declaring blocking work as `async` alone does not make it non-blocking.
- Provider adapters remain synchronous functions intentionally: they execute in a worker thread via `run_in_threadpool`, keeping blocking vendor SDK calls off the event loop without forcing a vendor-specific async client.
- Avoid logging prompts, OCR contents, raw provider responses, API keys, or uploaded image data because these may contain sensitive information.
