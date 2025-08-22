## Flask CNN API (512x512)

Minimal Flask backend serving a CNN classifier with 512x512 input.

### Files

- `app.py` — Flask app: `/health`, `/model/info`, `/metrics`, `/predict`.
- `models/cnn.py` — CNN model, transforms, load helpers.
- `scalars/weights.pth` — Saved model weights (dummy).
- `scalars/class_names.json` — Class labels.
- `scalars/metrics.json` — Placeholder metrics.
- `.env` — Paths and server options.
- `requirements.txt` — Dependencies.
- `.gitignore` — Ignores `.venv`.

### .env

```env
WEIGHTS_PATH=scalars/weights.pth
CLASS_NAMES_PATH=scalars/class_names.json
METRICS_PATH=scalars/metrics.json
HOST=0.0.0.0
PORT=5000
```

### Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

### Inference

Create a dummy 512x512 image for testing:
```bash
python - <<'PY'
from PIL import Image
Image.new('RGB',(512,512),(100,150,200)).save('dummy.png')
print('dummy.png saved')
PY
```

- Health
```bash
curl -s http://localhost:5000/health | jq -c .
```

- Model info
```bash
curl -s http://localhost:5000/model/info | jq -c .
```

- Metrics
```bash
curl -s http://localhost:5000/metrics | jq -c .
```

- Predict (multipart, using dummy image)
```bash
curl -s -X POST "http://localhost:5000/predict?top_k=3" \
  -F "file=@dummy.png" | jq -c .
```

- Predict (JSON base64, using dummy image)
```bash
base64 -i dummy.png | tr -d '\n' > img.b64
curl -s -X POST "http://localhost:5000/predict?top_k=3" \
  -H "Content-Type: application/json" \
  -d "{\"image_base64\":\"$(cat img.b64)\"}" | jq -c .
```


