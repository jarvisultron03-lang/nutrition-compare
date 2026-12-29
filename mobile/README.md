# Nutrition Compare — Android app

Flutter Android client for the Nutrition Label Scanner backend.

Features:
- In-app camera preview with capture, retake and accept.
- Multipart image upload to FastAPI.
- Product name and brand input.
- European market selection, including the UK.
- Structured extracted nutrition display.
- Open Food Facts alternative-product comparisons.

## Prerequisites

- Flutter SDK (tested with Flutter 3.50.4).
- Dart SDK (tested with Dart 3.14.4).
- Android SDK and a configured Android device or emulator.
- Backend dependencies installed using `uv sync`.

## Install dependencies

From the `mobile/` directory:

```bash
flutter pub get
```

The Android platform scaffold is already included in this repository. You do not need to regenerate it.

## Run

Start the FastAPI backend from the repository root:

```bash
uv run uvicorn nutrition_label_scanner.api.app:create_app --factory --host 0.0.0.0 --port 8000
```

For an Android emulator:

```bash
flutter run --dart-define=API_BASE_URL=http://10.0.2.2:8000
```

For a physical Android phone connected through ADB reverse:

```bash
adb reverse tcp:8000 tcp:8000
flutter run --dart-define=API_BASE_URL=http://127.0.0.1:8000
```

For direct LAN access, replace the API URL with the computer's reachable LAN IP address and ensure the backend listens on `0.0.0.0:8000`.

## Backend configuration

### Gemini extraction

Gemini is the preferred extraction provider.

Configure `NLS_GEMINI_API_KEY` in the backend `.env` file.

Default model:

```text
NLS_GEMINI_MODEL=gemini-3.5-flash-lite
```

### OpenAI extraction

OpenAI is an optional alternative. Configure both `NLS_OPENAI_API_KEY` and `NLS_OPENAI_MODEL` if using it.

### Open Food Facts comparison

Set:

```text
NLS_OPEN_FOOD_FACTS_ENABLED=true
```

This enables live, read-only product searches. It is disabled by default.

### YOLO model

`NLS_YOLO_WEIGHTS_PATH` must point to the trained nutrition-label detection checkpoint.

## Android permissions

The Android manifest requires camera and internet permissions. Local HTTP development requires cleartext traffic to be enabled. Use HTTPS and disable cleartext traffic for production.
