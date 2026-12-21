FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    fastapi>=0.115,<1.0 \
    uvicorn>=0.32,<1.0 \
    python-multipart>=0.0.12,<1.0

COPY detector.py entity_resolution.py time_series.py loader.py sample_data.py ./
COPY api/ ./api/

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
