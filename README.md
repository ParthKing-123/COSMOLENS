# CosmoLens

**Refine the Signal. Reveal the Cosmos.**  
*Core Philosophy: Enhance, Not Invent.*

CosmoLens is an adaptive, scientifically grounded astrophotography processing, calibration, and mobile visualization application combining Siril, Astropy/Photutils, Astrometry.net, SIMBAD, GraXpert (with classical fallback), a Scientific Quality Gate, and a Flutter Android-first mobile client.

## Repository Layout

- `backend/` — FastAPI REST service, persistent processing worker, ingestion/metadata/calibration engine, Siril & GraXpert adapters, adaptive intelligence, quality gate
- `mobile/` — Flutter (Material 3, Riverpod, GoRouter, Dio) Android-first mobile application
- `ml/` — Offline Noise2Noise dataset scanner, target-wise splitter, Residual U-Net, training & evaluation scripts
- `storage/` — Local filesystem storage for uploads, job workspaces, outputs, and JSON reports (gitignored)
- `docs/` — Architecture, setup, and troubleshooting guides

## Quick Diagnostics

```powershell
backend\.venv\Scripts\python.exe backend\scripts\diagnose.py
```

## Configuration

Copy `.env.example` to `.env` and fill in optional credentials (`ASTROMETRY_API_KEY`, `GRAXPERT_EXECUTABLE`, etc.). Never commit `.env`.
