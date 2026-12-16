# CosmoLens — Windows Setup, Mobile Connection & Troubleshooting Guide

## 1. Backend & Persistent Worker Startup (Windows)

From the repository root (`COSMOLENS/`):

### 1.1 Environment Diagnostics
```powershell
backend\.venv\Scripts\python.exe backend\scripts\diagnose.py
```

### 1.2 Start the FastAPI Server
```powershell
backend\.venv\Scripts\uvicorn.exe app.main:app --app-dir backend --host 0.0.0.0 --port 8000
```

### 1.3 Start the Persistent Processing Worker (Separate Terminal)
```powershell
backend\.venv\Scripts\python.exe backend\app\worker.py
```

### 1.4 Run Backend Test Suite
```powershell
backend\.venv\Scripts\python.exe -m pytest backend\tests -v
```

---

## 2. Flutter Mobile Application (Android-First)

From `mobile/`:

```powershell
flutter pub get
flutter test
flutter run --dart-define=COSMOLENS_API_URL=http://10.0.2.2:8000
```

### Connecting to the Backend
- **Android Emulator:** `http://10.0.2.2:8000` (default in debug mode).
- **Physical Android / iOS Device on Same Wi-Fi:** Use your Windows PC's LAN IPv4 address (check via `ipconfig`), e.g. `http://192.168.1.42:8000`, either via `--dart-define=COSMOLENS_API_URL=http://192.168.1.42:8000` or inside **Settings → Backend URL**. Never use `http://localhost:8000` on a physical phone.
- **Release Builds:** Clear-text HTTP is restricted to debug/local development (`network_security_config.xml` for debug only). Production deployments should terminate TLS (HTTPS) in front of FastAPI.

---

## 3. Offline ML Pipeline (Cosmothon Dataset)

1. Scan dataset (produces `storage/reports/dataset_inventory.json` and `.csv`):
   ```powershell
   backend\.venv\Scripts\python.exe ml\datasets\scanner.py
   ```
2. Build target-wise splits (`ml/datasets/split_targets.py`), generate Noise2Noise pairs (`ml/datasets/pair_generator.py`), train (`ml/train.py`), evaluate (`ml/evaluate.py`), and register (`ml/export_model.py`). The custom Residual U-Net remains disabled (`CUSTOM_MODEL_ENABLED=false`, `validated: false`) until evaluation acceptance criteria pass.

---

## 4. Troubleshooting

- **Windows Firewall blocking phone connection:** Allow incoming TCP on port `8000` for Private networks (`New-NetFirewallRule -DisplayName "CosmoLens API 8000" -Direction Inbound -LocalPort 8000 -Protocol TCP -Action Allow`).
- **Incorrect Backend Address / Device Isolation:** Ensure phone and PC are on the same Wi-Fi (disable AP/client isolation on guest Wi-Fi). Test `http://<LAN_IP>:8000/api/v1/health` in the phone's browser.
- **Siril executable not found:** Set `SIRIL_EXECUTABLE=C:/Program Files/SiriL/bin/siril-cli.exe` in `.env`.
- **GraXpert executable or AI models missing:** Install GraXpert and set `GRAXPERT_EXECUTABLE` in `.env`. Until installed, CosmoLens reports `graxpert.available: false` and automatically falls back to conservative Photutils `Background2D` and masked OpenCV NLM.
- **Astrometry authentication failure:** Verify `ASTROMETRY_API_KEY` in `.env` (never placed in the mobile app) and confirm user plate-solving consent is enabled in Settings.
- **Insufficient disk space:** A 40-exposure FITS stack expands temporarily to ~10–12× raw size during 32-bit Siril calibration/debayering. Keep at least 15 GB free and delete unused old projects via Project History.
- **GPU unavailability:** On CPU-only systems (`torch.cuda.is_available() == False`), keep `CUSTOM_MODEL_DEVICE=cpu` and `GRAXPERT_GPU=false`.

---

## 5. Free Cloud Deployment on Render (`render.yaml`)

1. Push the repository to GitHub (includes `Dockerfile`, `start.sh`, `render.yaml`, `.dockerignore`, and `backend/requirements-render.txt`).
2. In the Render Dashboard, select **New +** → **Blueprint** (or **New + → Web Service → Docker**) and connect `ParthKing-123/COSMOLENS` (`main`).
3. Render automatically reads `render.yaml` (`plan: free`, `runtime: docker`, `healthCheckPath: /api/v1/health`). Provide `ASTROMETRY_API_KEY` when prompted (leave blank if unused).
4. Once live, copy your `https://<service>.onrender.com` URL into **CosmoLens Settings → Backend URL** on your phone.

### Free-Tier Caveats
- **512 MB RAM ceiling:** Ideal for smartphone **JPEG/PNG** processing (`MAX_RENDERED_DIM=2560` keeps memory bounded, and PyTorch stays lazy-unloaded when `CUSTOM_MODEL_ENABLED=false`). Multi-frame `3008×3008` FITS stacking requires more than 512 MB RAM and should be run on your local Windows backend.
- **Ephemeral `/tmp` storage & cold starts:** Free Render services sleep after 15 minutes of inactivity (first request takes ~30–50s to wake) and wipe `/tmp/cosmolens_storage` on restart/redeploy. Download your processed outputs right after processing.
