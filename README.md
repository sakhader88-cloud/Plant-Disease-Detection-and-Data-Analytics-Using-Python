# Plant Disease Classifier (CNN -> TFLite -> Serverless)

MobileNetV2 transfer learning on PlantVillage, exported to TFLite (float16) and served
through a Google Cloud Function.

## Layout
```
src/            config, data pipeline, train, evaluate, convert_tflite
api/            Cloud Function (main.py) + requirements
app/            optional Streamlit demo
models/         saved model, .tflite, labels.json (generated)
reports/        metrics and confusion matrix (generated)
data/           put the dataset here (not committed)
```

## 1. Setup
```bash
pip install -r requirements.txt
```
Download PlantVillage (Kaggle: "New Plant Diseases Dataset" or "PlantVillage Dataset"),
extract so class folders sit directly in `data/PlantVillage/`.
If it is nested (e.g. `train/` and `valid/`), merge them; the code re-splits stratified.

## 2. Train, evaluate, convert (use a Colab/Kaggle GPU)
```bash
cd src
python train.py
python evaluate.py
python convert_tflite.py
```

## 3. Deploy the API (Google Cloud Functions)
```bash
cp models/plant_model.tflite models/labels.json api/
cd api
gcloud functions deploy plant-disease-predict \
  --gen2 --runtime=python311 --region=asia-south1 \
  --source=. --entry-point=predict --trigger-http --allow-unauthenticated \
  --memory=1GB
```

Test:
```bash
curl -X POST -F "image=@leaf.jpg" https://<your-function-url>
```

## 4. Demo UI (optional)
```bash
pip install streamlit requests
API_URL=https://<your-function-url> streamlit run app/streamlit_app.py
```

## Notes
- Preprocessing (rescale to [-1, 1]) is inside the model, so clients send raw 0-255 pixels.
- PlantVillage photos have clean backgrounds; expect lower accuracy on real field photos.
  Report this honestly as a limitation.
- Local test of the function: `cd api && functions-framework --target=predict`.
