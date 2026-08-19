import cv2,numpy as np
def preprocess_for_ocr(img,max_width=1600):
    h,w=img.shape[:2]
    if w>max_width:
        s=max_width/w; img=cv2.resize(img,(int(w*s),int(h*s)),interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)
    gray=cv2.fastNlMeansDenoising(gray,None,10,7,21)
    return cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,31,11)
