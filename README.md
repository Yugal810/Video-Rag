# Video RAG for CCTV

Type a description, get the moments in your footage that match. Runs locally on CPU; footage never
leaves the machine.

## Setup

    python -m venv .venv
    .venv\Scripts\pip install -r requirements.txt

The models (about 1 GB) download on first use.

## Use

    .venv\Scripts\python vrag.py index "D:\footage"        # a file or a folder; rerun to resume
    .venv\Scripts\python vrag.py search "white car"
    .venv\Scripts\python app.py                            # web UI at http://127.0.0.1:8000

If a file name contains the start time (`ch01_20261227_083000.mp4`), results also show the real
clock time. Otherwise pass `--start "2026-12-27 08:30:00"` when indexing that one file.

Indexing options:

- `--every 0.5` samples two frames a second (default 1 s). Use it for fast events; it is slower.
- `--speech` also transcribes the audio, with `--whisper small --language hi` for better accuracy.

To re-index with different options, delete `data/index.db` first.

## Java backend

`backend/` is a Spring Boot API in front of the Python service. Java handles the web page, input checks,
errors and video streaming; Python runs the AI models and the search.

    Browser --> Java, port 8080 --> Python, port 8000 --> index and models

It needs JDK 25 or newer. Start both, in two terminals:

    .venv\Scripts\python app.py

    cd backend
    .\mvnw spring-boot:run

Then open http://127.0.0.1:8080. `.\mvnw test` runs the tests. Settings are in
`backend/src/main/resources/application.properties`.

| Endpoint | Returns |
| :-- | :-- |
| `GET /api/videos` | Indexed videos |
| `GET /api/search?q=&k=&mode=&video=` | Matching events; `mode` is `all`, `visual` or `speech` |
| `GET /video/{id}` | The video file, with seeking |
| `GET /clip/{id}?t=` | A converted clip, for formats browsers can't play |
| `GET /thumb/{id}?t=&box=` | A frame, optionally with a box drawn on it |

## How it works

1. One frame per second is sampled. Frames where nothing moved are skipped.
2. YOLOX finds people, vehicles, bags and animals, zooming in on the moving area to catch small ones.
   Movement it can't name is kept too.
3. CLIP turns each object, and the whole scene every 10 s, into a vector.
4. A query is compared with all of them, with extra checks on object type and colour. Neighbouring
   hits are merged into one event.

## Limits

- Queries work best in English, and as a short description: object, colour, clothing.
- Actions (fighting, falling, stealing), faces, number plates and counting are not supported.
- Search always returns the closest moments. Dimmed ones are weak. The cut-off is `WEAK` in `vrag.py`;
  tune it on your own cameras.
- Treat results as leads to check by eye, not as evidence.
