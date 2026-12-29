# Nutrition Label Scanner

A Flutter and Python application that scans packaged-food nutrition labels, extracts structured nutrition information, and compares products against alternatives available in European markets.

The Android client captures nutrition-label images and sends them to a FastAPI backend. The backend detects the label, corrects its perspective, extracts text using OCR, and uses an LLM to interpret the OCR output into structured nutrition data.

> **Current V1 scope:** End-to-end Android scanning, YOLO-based label detection, PaddleOCR, Gemini structured nutrition extraction, and opt-in Open Food Facts comparison across supported European markets, including the UK.

## Current capabilities

- Capture nutrition-label images using the Flutter Android application.
- Detect nutrition-label panels using a custom YOLO oriented bounding-box (OBB) model.
- Correct the perspective of detected nutrition-label regions using OpenCV.
- Recognize text using PaddleOCR.
- Preserve OCR results in a versioned JSON input document.
- Interpret the complete OCR document using Gemini or optional OpenAI extraction.
- Validate structured nutrition output against a versioned JSON Schema.
- Display extracted nutrient values in the Android application.
- Compare extracted nutrition against Open Food Facts products.
- Search supported European markets, including the United Kingdom.
- Rank exact matches, same-brand matches, and similar alternatives.
- Normalize comparable nutrition values to a per-100g basis.
- Validate uploaded image extensions and file sizes.
- Isolate request artifacts in UUID-based directories.
- Initialize inference models and configured extraction providers during application startup.

## Processing pipeline

```text
Flutter Android application
          |
          v
     Image capture
          |
          v
     FastAPI upload
          |
          v
    Image validation
          |
          v
     YOLO OBB detection
          |
          +---- No detection ------> no_detection
          |
          +---- Multiple detections -> ambiguous_detection
          |
          v
   Perspective correction
          |
          v
       PaddleOCR
          |
          v
   OCR contract generation
          |
          v
   Structured extraction
          |
          +---- No provider configured -> ocr_completed
          |
          +---- Gemini configured ----+
          |                            |
          +---- OpenAI configured ----+
                                       |
                                       v
                            JSON Schema validation
                                       |
                                       v
                                   completed
                                       |
                                       v
                         Extracted nutrition display
                                       |
                                       v
                              Product comparison
                                       |
                                       v
                         Open Food Facts (opt-in)
```

Gemini is selected when configured. OpenAI is supported as an optional alternative. If no extraction provider is configured, the scan can still complete detection and OCR and return the `ocr_completed` status.

The OCR contract preserves recognized text, confidence scores, bounding-box information, image metadata, and OCR engine configuration. The extraction provider interprets this complete OCR document rather than relying only on flattened text.

Open Food Facts requests are disabled by default and must be explicitly enabled.



## Technology stack

| Component | Technology |
|---|---|
| Backend language | Python 3.13 |
| Mobile application | Flutter 3.50.4 / Dart 3.14.4 |
| Package management | uv |
| Object detection | Ultralytics YOLO OBB |
| Image processing | OpenCV |
| OCR | PaddleOCR |
| API | FastAPI |
| Data validation | Pydantic |
| Nutrition extraction | Google Gemini (`google-genai`) |
| Optional extraction provider | OpenAI |
| Extraction schema validation | JSON Schema |
| Product comparison | Open Food Facts API |
| Testing | pytest |
| Code quality | Ruff |

```text
nutrition-label-scanner/
├── mobile/                         # Flutter Android application
├── src/
│   └── nutrition_label_scanner/
│       ├── api/
│       │   ├── models/
│       │   ├── routes/
│       │   ├── app.py
│       │   └── dependencies.py
│       ├── comparison/
│       ├── config/
│       ├── detection/
│       ├── extraction/
│       │   └── providers/
│       ├── imaging/
│       ├── ocr/
│       └── pipeline.py
├── tests/
│   ├── api/
│   ├── comparison/
│   ├── config/
│   ├── detection/
│   ├── extraction/
│   ├── imaging/
│   ├── ocr/
│   └── pipeline/
├── .env.example
├── pyproject.toml
├── uv.lock
└── README.md
```

## Prerequisites

- Linux or WSL2 Ubuntu.
- Python 3.13.
- [uv](https://docs.astral.sh/uv/).
- Sufficient memory and compute resources for YOLO and PaddleOCR inference.
- The trained YOLO OBB checkpoint used by the application.

GPU inference is optional. The default configuration uses CPU inference.



## Installation

Clone the repository and enter the project directory:

```bash
git clone <repository-url>
cd nutrition-label-scanner
```

Install the backend and development dependencies with Gemini support:

```bash
uv sync --extra gemini
```

Optional provider dependencies:

```bash
# OpenAI instead of Gemini
uv sync --extra openai

# Both extraction providers
uv sync --all-extras
```

The project uses separate package indexes for PyTorch CUDA 13.2 wheels and CPU PaddlePaddle wheels, as configured in `pyproject.toml`.

### Environment configuration

Create your local environment file:

```bash
cp .env.example .env
```

Configure `NLS_GEMINI_API_KEY` in `.env` to enable Gemini extraction. The default model is `gemini-3.5-flash-lite`.

Also verify that `NLS_YOLO_WEIGHTS_PATH` points to the trained checkpoint.

Open Food Facts comparison is disabled by default. Set `NLS_OPEN_FOOD_FACTS_ENABLED=true` only when live product searches are intended and approved.

If both Gemini and OpenAI are configured, Gemini takes priority.

Keep `.env` local and never commit it. The `.env.example` file contains safe defaults and can be committed.

## YOLO model weights

The application expects a trained YOLO OBB checkpoint at:

```text
data/nutrition_label_cv_experiment/runs/fold4_80/weights/best.pt
```

The model weights and training data are excluded from Git. Obtain the checkpoint separately and place it at the expected path, or configure another path through `NLS_YOLO_WEIGHTS_PATH`.

The detector validates the checkpoint during initialization and requires a class named `nutrition_label`.

## Configuration

Application settings are loaded from environment variables with the `NLS_` prefix. A local `.env` file is also supported.

The following defaults are provided:

| Variable | Default | Description |
|---|---|---|
| `NLS_APP_NAME` | `Nutrition Label Scanner` | Application name |
| `NLS_ENVIRONMENT` | `development` | `development`, `test`, or `production` |
| `NLS_DEBUG` | `false` | FastAPI debug mode |
| `NLS_YOLO_WEIGHTS_PATH` | `data/nutrition_label_cv_experiment/runs/fold4_80/weights/best.pt` | YOLO checkpoint |
| `NLS_YOLO_CONFIDENCE_THRESHOLD` | `0.25` | Detection confidence threshold |
| `NLS_YOLO_IMAGE_SIZE` | `640` | YOLO inference image size |
| `NLS_YOLO_DEVICE` | `cpu` | Inference device |
| `NLS_OCR_USE_DOC_ORIENTATION_CLASSIFY` | `true` | Document orientation classification |
| `NLS_OCR_USE_DOC_UNWARPING` | `false` | Document unwarping |
| `NLS_OCR_USE_TEXTLINE_ORIENTATION` | `true` | Text-line orientation classification |
| `NLS_ARTIFACTS_DIR` | `artifacts` | Request artifact directory |
| `NLS_UPLOAD_MAX_BYTES` | `10485760` | Maximum upload size in bytes |
| `NLS_ALLOWED_IMAGE_EXTENSIONS` | `[".jpg",".jpeg",".png",".webp"]` | Allowed image extensions |
| `NLS_MAX_CONCURRENT_INFERENCE` | `1` | Maximum concurrent inference requests |

### Gemini extraction (preferred)

| Variable | Default | Description |
|---|---|---|
| `NLS_GEMINI_API_KEY` | Unset | Google Gemini API key |
| `NLS_GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model identifier |
| `NLS_GEMINI_TIMEOUT` | `90` | Request timeout in seconds |

Configure `NLS_GEMINI_API_KEY` to enable Gemini structured nutrition extraction.

### OpenAI extraction (optional alternative)

| Variable | Default | Description |
|---|---|---|
| `NLS_OPENAI_API_KEY` | Unset | OpenAI API key |
| `NLS_OPENAI_MODEL` | Unset | OpenAI model identifier |
| `NLS_OPENAI_TIMEOUT` | `60` | Request timeout in seconds |
| `NLS_OPENAI_MAX_RETRIES` | `2` | Maximum retries |

OpenAI requires both its API key and model identifier.

When both providers are configured, Gemini takes priority. If neither provider is configured, scanning can still return OCR results without structured extraction.

External LLM API requests may incur charges or be subject to provider quotas and availability. Configure credentials and use live extraction only when intended.

Open Food Facts is also opt-in:

| Variable | Default | Description |
|---|---|---|
| `NLS_OPEN_FOOD_FACTS_ENABLED` | `false` | Enables live read-only product searches |
| `NLS_OPEN_FOOD_FACTS_TIMEOUT` | `15` | Search timeout in seconds |

The comparison endpoint uses the Open Food Facts text-search API and filters returned products to the selected European markets. An empty country list means all configured European markets, including the UK.

Do not commit `.env` or expose API keys in source control.

## Running the API

Run the following command from the project root:

```bash
uv run uvicorn nutrition_label_scanner.api.app:create_app --factory --host 0.0.0.0 --port 8000
```

The application initializes the YOLO detector and PaddleOCR engine during startup. Startup therefore requires the trained YOLO checkpoint and the necessary model dependencies.

The default configuration uses CPU inference and permits one concurrent inference operation per application process.

Once started, the interactive API documentation is available at:

```text
http://127.0.0.1:8000/docs
```

## API endpoints

### Health checks

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health/live` | Checks whether the API process is responding |
| GET | `/health/ready` | Checks whether YOLO and PaddleOCR are initialized |

Liveness response:

```json
{
  "status": "ok"
}
```

Readiness response:

```json
{
  "status": "ready"
}
```

If required inference resources are unavailable, readiness returns HTTP `503`:

```json
{
  "status": "not_ready"
}
```

### Scan a nutrition label

**Endpoint:** `POST /api/v1/scan`

**Content type:** `multipart/form-data`

**Form field:** `file`

Supported image extensions by default:

- `.jpg`
- `.jpeg`
- `.png`
- `.webp`

Maximum upload size: 10 MiB.

Example:

```bash
curl -X POST \
  http://127.0.0.1:8000/api/v1/scan \
  -F "file=@nutrition_label.jpg"
```

A successful OCR response has this general structure:

```json
{
  "request_id": "generated-request-uuid",
  "status": "ocr_completed",
  "image_id": "generated-image-id",
  "detections": [
    {
      "confidence": 0.98,
      "class_id": 0,
      "class_name": "nutrition_label",
      "quadrilateral": [
        [120.0, 80.0],
        [850.0, 90.0],
        [840.0, 950.0],
        [110.0, 940.0]
      ]
    }
  ],
  "ocr_input": "<actual versioned OCR contract object>"
}
```

This is a schematic response example. The `ocr_input` value in an actual response is a structured JSON object conforming to the versioned OCR input contract.

Possible scan statuses:

| Status | Meaning |
|---|---|
| `no_detection` | No nutrition-label region was detected |
| `ambiguous_detection` | More than one nutrition-label region was detected |
| `ocr_completed` | One region was detected and OCR completed, but extraction is not configured |
| `completed` | OCR and structured nutrition extraction completed |

### Error responses

| HTTP status | Meaning |
|---|---|
| `400` | Missing filename, empty upload, or unreadable image |
| `413` | Upload exceeds the configured size limit |
| `415` | Unsupported file extension |
| `500` | Pipeline processing or OCR artifact-reading failure |
| `502` | Unexpected scan or nutrition extraction failure, including extraction-provider errors |
| `503` | Required inference service or optional comparison service is unavailable or disabled |

## Generated artifacts

Each scan request receives its own UUID-based workspace under the configured artifacts directory.

A successful OCR operation generates:

```text
artifacts/
└── <request-id>/
    ├── <request-id>.<uploaded-extension>
    ├── <request-id>_nutrition_crop.jpg
    ├── <request-id>_ocr_input_v1.json
    └── <request-id>_extraction_v1.json  # only when a configured extraction provider is enabled
```

The exact input image extension depends on the uploaded file.

The OCR JSON file contains the versioned OCR input contract. Existing crop or OCR JSON artifacts are not overwritten by the pipeline.

Generated artifacts are retained by the current implementation. A production artifact-retention and cleanup policy has not yet been implemented.

## Running tests

Run the test suite:

```bash
uv run pytest -v
```

Run Ruff lint checks:

```bash
uv run ruff check src tests
```

Check formatting:

```bash
uv run ruff format --check src tests
```

## Comparison API

`POST /api/v1/compare` accepts JSON containing `product_name`, optional `brand` and `product_country`, `countries` (ISO alpha-2 codes; an empty list searches all configured European markets), and the `extraction` object returned by `/api/v1/scan`.

The response includes exact matches and similar alternatives, available product metadata, per-100g nutrient values, signed absolute differences, percentage differences where the target value is non-zero, and explicit availability flags. Missing values are `null`, never zero. Per-100ml target values are not compared against per-100g values.

Supported country codes are defined in `comparison/open_food_facts.py`; `GB` represents the United Kingdom.

## Flutter Android client

See [`mobile/README.md`](mobile/README.md) for Flutter setup, Android scaffold generation, emulator/physical-device API URLs, and backend configuration. Flutter and Android SDK installation are not performed automatically.

## Current limitations

- Multiple detections are reported as ambiguous rather than automatically resolved.
- Gemini extraction depends on API availability and applicable quota or billing limits. OpenAI is supported as an optional alternative.
- Open Food Facts search is disabled by default; enabling it makes live external requests.
- Open Food Facts search quality depends on catalog coverage, returned country tags, and the legacy text-search endpoint.
- The current similarity ranker is a lightweight name/category heuristic, not a verified food-equivalence model.
- Per-100ml target nutrients are reported but are not compared with per-100g Open Food Facts values because density conversion is unavailable.
- Artifact cleanup, authentication, rate limiting, and production deployment hardening are not implemented.


## License

This project is licensed under the [MIT License](LICENSE).

Copyright (c) 2026 jarvisultron03-lang.
