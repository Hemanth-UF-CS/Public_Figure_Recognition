# Public Figure Recognition

Classifies a face photo as one of five athletes (Virat Kohli, P. V. Sindhu, Lionel Messi, Jeremy Lin, Roger Federer). A Flask API does the inference and a small HTML/JS page lets you drop an image in the browser.

## How it works

1. **Face crop.** OpenCV Haar cascades find a face, and the image is kept only if two eyes are detected inside it. This throws away side profiles and occluded faces, which were most of the noise in the scraped data.
2. **Features.** The 32x32 colour crop is stacked with a 32x32 Haar wavelet transform of it (PyWavelets), which brings out edges around the eyes, nose and mouth.
3. **Model.** `GridSearchCV` over SVM, random forest and logistic regression. The SVM won.

| Model | Test accuracy (34 images) |
|---|---|
| SVM (chosen) | 88.2% |
| Logistic regression | 82.4% |

The test set is small and recall is uneven across classes (Jeremy Lin has the fewest images), so treat these numbers as indicative.

## Layout

| Path | What it is |
|---|---|
| `model_training.ipynb` | Cropping, wavelet features, model selection, export |
| `server/` | Flask API (`POST /classify_image`, base64 image in form field `image_data`) |
| `server/artifacts/` | Trained model and class map loaded by the API |
| `ui/` | Static front end (Dropzone.js) |

## Running

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd server && python server.py      # http://127.0.0.1:7000
# then open ui/app.html in a browser
```

Re-running the notebook writes `saved_model.pkl` and `class_dictionary.json`; copy them into `server/artifacts/` to serve the new model.

Built while following the Codebasics sports-celebrity classifier tutorial.
