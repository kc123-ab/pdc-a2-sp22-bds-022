# PDC Assignment 2 – Food-101 Pipeline (SP22-BDS-022)

Student: Khuldoon Ahmed (SP22-BDS-022)

Food-101 image classifier trained on Kaggle (GPU T4 x2), served with FastAPI in Docker on AWS EC2,
and retrained automatically by Jenkins whenever a new data batch is pushed to `data/`.

## Layout
- `config/SP22-BDS-022.json` – personal config (seed, split fractions)
- `split.py` – instructor's split script; produces `train.txt` (70,700) and `test.txt` (20,200)
- `data/` – new data batches (`batch_XX.csv`, columns `image_id,label`)
- `kaggle/` – `train.py` and `kernel-metadata.json` for Kaggle training
- `app/` – FastAPI app (`GET /accuracy`, `POST /predict`)
- `Dockerfile` – container image for the app

## Endpoints
- `GET /accuracy` → accuracy, model_version, trained_on_batch, gpus, train_minutes, student_id
- `POST /predict` (multipart field `image`) → label, confidence
