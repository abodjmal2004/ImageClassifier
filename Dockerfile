# Reproducible training environment: python + requirements, nothing else.
FROM python:3.11-slim

# scikit-learn needs libgomp1 (OpenMP) at runtime; everything else ships in wheels.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

COPY . .

# Dataset is expected mounted at /app/dataset; artifacts and results stay on the host via volumes.
CMD ["python", "train.py"]
