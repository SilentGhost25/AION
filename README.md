# AION API Edition (Standalone)

An independent, API-only VTU Question Paper Generator that runs completely standalone without any dependency on the original `AION` repository, local LLMs, Ollama, or vLLM.

## Prerequisites & System Packages
- **Python 3.11+** (`pip`)
- **Node.js 20+ & `pnpm`** (only needed if rebuilding `frontend/dist/`)
- **No external LaTeX/LibreOffice required for DOCX/PDF export**: PDF export uses `reportlab` + `pymupdf`; DOCX export uses `python-docx`.

## Setup
1. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Configure environment variables:**
   Copy `.env.example` to `.env` and fill in your provider keys (`AION_API_KEY` / `NVIDIA_API_KEY` and/or `GROQ_API_KEY`), or provide `pool_config.json` (see `pool_config.example.json`):
   ```bash
   cp .env.example .env
   ```
3. **Frontend production bundle (pre-built in `frontend/dist/`):**
   To rebuild if needed:
   ```bash
   cd frontend && pnpm install && pnpm run build && cd ..
   ```

## Directory & Writable Storage Layout
Ensure the process user has read/write permissions on `workspace/`:
- `workspace/uploads/` — uploaded syllabus/reference PDFs
- `workspace/cache/` — extracted text & figure caches
- `workspace/derived/` — derived figure assets
- `workspace/generated_papers/` — exported `.pdf` and `.docx` files
- `workspace/runs/` — per-run diagnostic JSON files (`<paper_id>.json`)

## Server Startup Commands
- **Linux Production (Recommended — Gunicorn behind Nginx/systemd with `>= 300s` timeout):**
  ```bash
  pip install gunicorn
  gunicorn -w 2 --threads 4 --timeout 300 -b 0.0.0.0:8100 backend.app:app
  ```
- **Direct Python Server:**
  ```bash
  python -m backend.app
  ```
  Listens on `AION_HOST` (default `0.0.0.0`) and `AION_PORT` (default `8100`), serving both `/api/*` and the built UI from `frontend/dist/`.
- **Windows (Local):**
  ```powershell
  .\start_app.ps1
  ```

## Health & Canary Monitoring
```bash
python scripts/canary_check.py --url http://127.0.0.1:8100
python scripts/canary_check.py --url http://127.0.0.1:8100 --live
```

## Key API Endpoints
- `GET /api/health` — service health check
- `POST /api/upload` — upload syllabus/reference PDF
- `POST /api/generate` — generate VTU question paper (`IAT1`, `IAT2`, `SEE`)
- `POST /api/download/pdf` — export generated paper as PDF
- `POST /api/export/docx` — export generated paper as DOCX
