import io
import time

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from utils.preprocessing import preprocess_for_ocr
from utils.ocr_engine import tesseract_ocr, trocr_ocr_regions
from utils.detector import detect_objects
from utils.evaluation import cer, wer
from utils.retrieval import retrieve_information
from utils.translation import translate_text

st.set_page_config(page_title="Visual Search & Intelligent OCR",page_icon="🔎",layout="wide")
st.title("🔎 Visual Search & Intelligent OCR")
st.caption("Google Lens-inspired visual search: preprocessing, object detection, traditional OCR, Hugging Face TrOCR, retrieval and translation.")

with st.sidebar:
    st.header("Settings")
    run_objects=st.checkbox("Run object detection",True)
    run_traditional=st.checkbox("Run traditional OCR (Tesseract)",True)
    run_transformer=st.checkbox("Run Transformer OCR (TrOCR)",True)
    translate_enabled=st.checkbox("Enable translation",True)
    target_language=st.selectbox("Translation target",["English","Hindi","Kannada","Tamil","Telugu","Malayalam","French","Spanish"])
    st.info("First model run downloads pretrained weights. CPU inference is supported but slower.")

uploaded=st.file_uploader("Upload an image",type=["jpg","jpeg","png","webp"])
if not uploaded:
    st.markdown("### Pipeline\n**Image → Preprocessing → Object/Text Localization → Tesseract vs TrOCR → CER/WER/Time → Retrieval → Translation/Context**")
    st.stop()

image=Image.open(io.BytesIO(uploaded.getvalue())).convert("RGB")
rgb=np.array(image)
st.subheader("1. Image Acquisition")
a,b=st.columns([1.4,1])
with a: st.image(image,caption=uploaded.name,use_container_width=True)
with b:
    st.write(f"**Size:** {image.width} × {image.height}px")
    st.write(f"**Mode:** {image.mode}")
    st.write(f"**File:** {len(uploaded.getvalue())/1024:.1f} KB")

with st.expander("2. Image Preprocessing"):
    processed=preprocess_for_ocr(rgb)
    st.image(processed,caption="Preprocessed OCR image",use_container_width=True)

st.subheader("3. Object Detection and Localization")
objects=[]
if run_objects:
    try:
        with st.spinner("Running YOLO object detection..."): objects=detect_objects(rgb)
    except Exception as e: st.error(f"Object detection failed: {e}")
if objects:
    ann=rgb.copy()
    for x in objects:
        x1,y1,x2,y2=x["box"]; cv2.rectangle(ann,(x1,y1),(x2,y2),(0,255,0),2)
        cv2.putText(ann,f'{x["label"]} {x["confidence"]:.2f}',(x1,max(20,y1-8)),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,255,0),2)
    st.image(ann,caption="Detected objects and bounding boxes",use_container_width=True)
    st.dataframe(pd.DataFrame([{"Object":x["label"],"Confidence":round(x["confidence"],3),"Box":str(x["box"])} for x in objects]),hide_index=True,use_container_width=True)

st.subheader("4. OCR Comparison")
traditional=""; regions=[]; t_time=None; transformer=""; tr_time=None
if run_traditional:
    try:
        with st.spinner("Running Tesseract OCR..."):
            t=time.perf_counter(); traditional,regions=tesseract_ocr(rgb); t_time=time.perf_counter()-t
    except Exception as e: st.error(f"Tesseract failed: {e}")
if run_transformer:
    try:
        with st.spinner("Running Hugging Face TrOCR..."):
            t=time.perf_counter(); transformer=trocr_ocr_regions(rgb,regions); tr_time=time.perf_counter()-t
    except Exception as e: st.error(f"TrOCR failed: {e}")

c1,c2=st.columns(2)
with c1:
    st.markdown("### Traditional OCR — Tesseract")
    st.text_area("Output",traditional or "No text detected.",height=170)
    if t_time: st.metric("Time",f"{t_time:.2f} s")
with c2:
    st.markdown("### Transformer OCR — Hugging Face TrOCR")
    st.text_area("Output",transformer or "No text produced.",height=170)
    if tr_time: st.metric("Time",f"{tr_time:.2f} s")

st.subheader("5. OCR Evaluation")
truth=st.text_area("Ground-truth text (optional)",height=80)
if truth.strip():
    rows=[]
    if traditional: rows.append({"Method":"Tesseract","CER":round(cer(truth,traditional),4),"WER":round(wer(truth,traditional),4),"Time (s)":round(t_time,3) if t_time else None})
    if transformer: rows.append({"Method":"TrOCR","CER":round(cer(truth,transformer),4),"WER":round(wer(truth,transformer),4),"Time (s)":round(tr_time,3) if tr_time else None})
    st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)

st.subheader("6. Image Search and Information Retrieval")
query=" ".join([traditional,transformer]+[x["label"] for x in objects]).strip()
if query:
    results=retrieve_information(query)
    if results:
        for r in results:
            with st.container(border=True):
                st.markdown(f"**{r['title']}**")
                st.write(r["description"])
                st.caption(f"{r['category']} | relevance {r['score']:.3f}")
    else: st.info("No matching information in the local knowledge base.")

st.subheader("7. Translation and Context Understanding")
if translate_enabled and query:
    translated=translate_text(query,target_language)
    if translated: st.success(f"**{target_language}:** {translated}")
    else: st.warning("Translation service unavailable; the core OCR/retrieval modules remain usable.")
context=[]
if objects: context.append("Detected objects: "+", ".join(x["label"] for x in objects[:5])+".")
if traditional or transformer: context.append("Text was recognized using traditional and/or transformer OCR.")
if context: st.info("Context summary: "+" ".join(context))

st.subheader("8. Final Comparison")
rows=[]
if traditional: rows.append({"Component":"Traditional OCR","Technology":"Tesseract","Characters":len(traditional),"Time (s)":round(t_time,3) if t_time else None})
if transformer: rows.append({"Component":"Transformer OCR","Technology":"Hugging Face TrOCR","Characters":len(transformer),"Time (s)":round(tr_time,3) if tr_time else None})
if rows: st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
