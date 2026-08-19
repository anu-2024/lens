# AI-Based Visual Search and OCR System

## What is included
Image acquisition, preprocessing, YOLO object detection/localization, Tesseract traditional OCR, Hugging Face TrOCR, CER/WER evaluation, TF-IDF information retrieval, optional translation and context summary.

## Run locally
Use Python 3.11/3.12.
1. `pip install -r requirements.txt`
2. Install Tesseract OCR on Windows and add it to PATH.
3. `streamlit run app.py`

## Deploy to Streamlit Community Cloud
Upload the project to GitHub, then create an app using `app.py`. `requirements.txt` installs Python packages and `packages.txt` installs Tesseract on Linux. YOLO and TrOCR weights are downloaded on first use.

## Research experiment
Use 10–20 images. Record ground truth, Tesseract output, TrOCR output, CER, WER and execution time. Compare clear printed text, small text, rotated text, product packaging and text in real-world scenes.

## Important
TrOCR works best on localized printed text-line crops. This project therefore uses Tesseract text regions as the localization stage before TrOCR recognition. The project is a research/learning implementation, not a clone of Google Lens.
