from PIL import Image
def _crop(img,box):
    x1,y1,x2,y2=map(int,box); h,w=img.shape[:2]
    x1=max(0,min(x1,w-1)); x2=max(1,min(x2,w)); y1=max(0,min(y1,h-1)); y2=max(1,min(y2,h))
    return Image.fromarray(img[y1:y2,x1:x2]).convert("RGB") if x2>x1 and y2>y1 else None

def tesseract_ocr(img):
    import pytesseract
    from pytesseract import Output
    d=pytesseract.image_to_data(img,output_type=Output.DICT,config="--oem 3 --psm 6")
    regions=[]; words=[]
    for i,text in enumerate(d["text"]):
        text=(text or "").strip()
        try: conf=float(d["conf"][i])
        except: conf=-1
        if text and conf>=0:
            x,y,w,h=map(int,(d["left"][i],d["top"][i],d["width"][i],d["height"][i]))
            regions.append({"box":(x,y,x+w,y+h),"text":text,"confidence":conf}); words.append(text)
    text=pytesseract.image_to_string(img,config="--oem 3 --psm 6").strip()
    return text,regions

def trocr_ocr_regions(img,regions,max_regions=12):
    import torch
    from transformers import TrOCRProcessor,VisionEncoderDecoderModel
    name="microsoft/trocr-small-printed"
    processor=TrOCRProcessor.from_pretrained(name)
    model=VisionEncoderDecoderModel.from_pretrained(name); model.eval()
    if not regions:
        h,w=img.shape[:2]; regions=[{"box":(0,0,w,h)}]
    regions=sorted(regions,key=lambda r:(r["box"][1],r["box"][0]))[:max_regions]
    out=[]
    for r in regions:
        crop=_crop(img,r["box"])
        if crop is None: continue
        px=processor(images=crop,return_tensors="pt").pixel_values
        with torch.no_grad(): ids=model.generate(px,max_new_tokens=64)
        text=processor.batch_decode(ids,skip_special_tokens=True)[0].strip()
        if text: out.append(text)
    return "\\n".join(out).strip()
