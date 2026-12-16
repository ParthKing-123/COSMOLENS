FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Install Siril CLI and runtime libraries needed by Siril / OpenCV / RawPy
RUN apt-get update && apt-get install -y --no-install-recommends \
    siril \
    libgomp1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY backend/requirements-render.txt /app/backend/requirements-render.txt
RUN pip install --upgrade pip && pip install -r /app/backend/requirements-render.txt

COPY backend /app/backend
COPY ml /app/ml
COPY start.sh /app/start.sh
RUN chmod +x /app/start.sh && mkdir -p /tmp/cosmolens_storage/uploads /tmp/cosmolens_storage/workspaces /tmp/cosmolens_storage/outputs /tmp/cosmolens_storage/reports

EXPOSE 10000

CMD ["/app/start.sh"]
