# Food-101 classifier (PDC Assignment 2, SP22-BDS-022)
# app/model.pt and app/metrics.json come from the Kaggle training run
# (Jenkins downloads them with `kaggle kernels output` before docker build).
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

# CPU-only PyTorch keeps the image small (no CUDA libraries needed for serving)
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY app/requirements.txt .
RUN pip install -r requirements.txt

COPY app/main.py app/model.pt app/metrics.json ./

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
