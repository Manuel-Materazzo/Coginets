# Configuration

## Ports

| Port | Used by |
|---|---|
| 8080 | Inference API: images, Compose (published 8080 to 8080) and direct start of the API module |

Starting with `uvicorn` by hand uses uvicorn's own default unless `--port 8080` is given.

## Environment variables

| Variable | Default | Effect |
|---|---|---|
| `COGINETS_TARGET_DIR` | `target/` at the repository root | Artifact folder for saving and loading |
| `COGINETS_CORS_ORIGINS` | `*` | Comma-separated allowed origins |
| `COGINETS_MAX_BATCH` | `1000` | Maximum rows per prediction request |
| `WEB_CONCURRENCY` | `1` | Number of server workers (read by uvicorn) |
| `FORWARDED_ALLOW_IPS` | uvicorn default (loopback) | Proxies whose `X-Forwarded-*` headers are trusted |

The images also set `PYTHONPATH`, `PYTHONIOENCODING`, `PYTHONUNBUFFERED` and `MPLCONFIGDIR` (a writable chart cache). The self-training build sets `OMP_NUM_THREADS=1` for training only.

The application reads no secrets. CI secrets are listed in [CI/CD](ci-cd.md#secrets).

## Dependency sets

| File in `src/` | Contents |
|---|---|
| `requirements-core.txt` | Training and API runtime; uses the CPU-only PyTorch index |
| `requirements.txt` | What the images install (currently just core) |
| `requirements-dev.txt` | The above plus test tools and optional features |

For GPU training on Linux, change the PyTorch index in the core file.
