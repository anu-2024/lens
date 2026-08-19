def detect_objects(img):
    from ultralytics import YOLO
    results=YOLO("yolo11n.pt").predict(source=img,conf=.35,verbose=False)
    out=[]
    for r in results:
        if r.boxes is None: continue
        for b in r.boxes:
            cls=int(b.cls[0].item()); conf=float(b.conf[0].item())
            out.append({"label":r.names[cls],"confidence":conf,"box":tuple(int(v) for v in b.xyxy[0].tolist())})
    return out
