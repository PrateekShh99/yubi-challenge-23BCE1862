FROM python:3.12.6-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml run.py calibrate.py README.md SUBMISSION.md ./
COPY config/ ./config/
COPY src/ ./src/
COPY tests/ ./tests/

EXPOSE 8000

CMD ["python", "run.py"]
