import re, csv, io
from pathlib import Path
import streamlit as st
import numpy as np
import cv2
from PIL import Image
from ultralytics import YOLO

try:
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
except Exception:
    pytesseract = None

BASE = Path(__file__).resolve().parent
PDET = BASE / "runs/detect/runs/detect/synthetic_products/weights/best.pt"
PCLS = BASE / "runs/classify/runs/freiburg/yolo11_classification/weights/best.pt"
EDET = BASE / "runs/detect/runs/empty_shelf/yolo11n_detection/weights/best.pt"

st.set_page_config(page_title="YOLO11 Retail Shelf Analytics", page_icon="🛒", layout="wide")
st.title("🛒 YOLO11 Retail Shelf Analytics")
st.write("Combined product detection, empty-shelf detection, OCR and estimated shelf-row analytics.")

missing = [str(p) for p in (PDET, PCLS, EDET) if not p.is_file()]
if missing:
    st.error("Model file(s) not found:")
    for p in missing: st.code(p)
    st.stop()

@st.cache_resource
def load_model(p): return YOLO(str(p))
product_detector, product_classifier, empty_detector = map(load_model, (PDET, PCLS, EDET))

def name_of(names, idx):
    return str(names.get(int(idx), f"class_{idx}")) if isinstance(names, dict) else str(names[int(idx)])

def classify(crop):
    try:
        r = product_classifier.predict(source=crop, imgsz=224, device="cpu", verbose=False)[0]
        if r.probs is None: return "Unclassified", 0.0
        p = r.probs.data.cpu().numpy()
        i = int(np.argmax(p))
        return name_of(product_classifier.names, i), float(p[i])
    except Exception: return "Unclassified", 0.0

def get_weight(crop):
    if pytesseract is None: return None, "pytesseract unavailable"
    try:
        im = Image.fromarray(crop)
        if max(im.size) < 900: im = im.resize((im.width*2, im.height*2))
        gray = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2GRAY)
        gray = cv2.bilateralFilter(gray, 7, 50, 50)
        bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        texts = [pytesseract.image_to_string(bw, config=f"--oem 3 --psm {psm}") for psm in (11, 6)]
        raw = " ".join(texts).replace(",", ".")
        patterns = [r"\b\d+(?:\.\d+)?\s?(?:kg|kgs|kilograms?)\b", r"\b\d+(?:\.\d+)?\s?(?:g|gm|gms|grams?)\b", r"\b\d+(?:\.\d+)?\s?(?:mg|milligrams?)\b", r"\b\d+(?:\.\d+)?\s?(?:ml|millilit(?:er|re)s?)\b", r"\b\d+(?:\.\d+)?\s?(?:l|ltr|lit(?:er|re)s?)\b"]
        for pattern in patterns:
            m = re.search(pattern, raw, re.I)
            if m: return m.group(0), raw[:160]
        return None, raw[:160]
    except Exception as e: return None, f"OCR error: {e}"

def union_width(intervals):
    if not intervals: return 0
    intervals = sorted((a,b) for a,b in intervals if b>a)
    if not intervals: return 0
    total, start, end = 0, intervals[0][0], intervals[0][1]
    for a,b in intervals[1:]:
        if a <= end: end = max(end,b)
        else: total += end-start; start,end = a,b
    return total+end-start

def group_rows(items, height):
    groups=[]
    for item in sorted(items, key=lambda x:x["cy"]):
        tol=max(35,height*0.075)
        if not groups or abs(item["cy"]-np.mean([z["cy"] for z in groups[-1]]))>tol: groups.append([item])
        else: groups[-1].append(item)
    return groups

t1,t2=st.tabs(["Combined Shelf Analysis","Model Information"])
with t1:
    st.header("RQ1: Combined Detection | RQ4: Shelf Analytics")
    st.caption("Package weight is read from visible printed text by OCR; it is not physically measured.")
    up=st.file_uploader("Upload supermarket shelf image",type=["jpg","jpeg","png","webp"])
    c1,c2=st.columns(2)
    pc=c1.slider("Product confidence threshold",0.05,0.95,0.25,0.05)
    ec=c2.slider("Empty-shelf confidence threshold",0.05,0.95,0.25,0.05)
    if up and st.button("Run Combined Shelf Analysis",type="primary"):
        im=np.array(Image.open(up).convert("RGB")); h,w=im.shape[:2]
        with st.spinner("Running both YOLO models..."):
            pr=product_detector.predict(source=im,conf=pc,imgsz=640,device="cpu",verbose=False)[0]
            er=empty_detector.predict(source=im,conf=ec,imgsz=640,device="cpu",verbose=False)[0]
        products=[]; empties=[]; rows=[]
        if pr.boxes is not None:
            for b in pr.boxes:
                x1,y1,x2,y2=[int(v) for v in b.xyxy[0].cpu().tolist()]
                x1,y1,x2,y2=max(0,x1),max(0,y1),min(w,x2),min(h,y2)
                if x2<=x1 or y2<=y1: continue
                dname=name_of(product_detector.names,int(b.cls[0].cpu().item()))
                if "empty" in dname.lower(): continue
                crop=im[y1:y2,x1:x2]
                if crop.size==0: continue
                dc=float(b.conf[0].cpu().item()); pname,cc=classify(crop); weight,ocr=get_weight(crop)
                products.append(dict(kind="product",x1=x1,y1=y1,x2=x2,y2=y2,cy=(y1+y2)/2))
                rows.append({"Product":pname,"Detection confidence":f"{dc*100:.2f}%","Classification confidence":f"{cc*100:.2f}%","Printed net weight":weight or "Not readable","OCR text":(ocr or "No text detected")[:120]})
        if er.boxes is not None:
            for b in er.boxes:
                x1,y1,x2,y2=[int(v) for v in b.xyxy[0].cpu().tolist()]
                x1,y1,x2,y2=max(0,x1),max(0,y1),min(w,x2),min(h,y2)
                if x2<=x1 or y2<=y1: continue
                empties.append(dict(kind="empty",x1=x1,y1=y1,x2=x2,y2=y2,cy=(y1+y2)/2,conf=float(b.conf[0].cpu().item())))
        out=im.copy()
        for item in products:
            x1,y1,x2,y2=[item[k] for k in ("x1","y1","x2","y2")]
            cv2.rectangle(out,(x1,y1),(x2,y2),(0,255,0),4)
            cv2.putText(out,"PRODUCT",(x1,max(22,y1-7)),cv2.FONT_HERSHEY_SIMPLEX,0.65,(0,255,0),2)
        for item in empties:
            x1,y1,x2,y2=[item[k] for k in ("x1","y1","x2","y2")]
            cv2.rectangle(out,(x1,y1),(x2,y2),(255,120,0),4)
            cv2.putText(out,f"EMPTY {item['conf']*100:.1f}%",(x1,max(22,y1-7)),cv2.FONT_HERSHEY_SIMPLEX,0.65,(255,120,0),2)
        st.subheader("Combined output: green = product, blue/orange = empty shelf")
        st.image(out,use_container_width=True)
        a,b,c=st.columns(3); a.metric("Product regions",len(products)); b.metric("Empty regions",len(empties)); c.metric("Total regions",len(products)+len(empties))
        if rows:
            st.subheader("Product-wise results"); st.dataframe(rows,use_container_width=True,hide_index=True)
            buf=io.StringIO(); wr=csv.DictWriter(buf,fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
            st.download_button("Download product CSV",buf.getvalue(),"shelf_products.csv","text/csv")
        else: st.warning("No product regions detected. Try a lower threshold.")
        groups=group_rows(products+empties,h)
        if groups:
            analytics=[]
            for i,g in enumerate(groups,1):
                pp=[x for x in g if x["kind"]=="product"]; ee=[x for x in g if x["kind"]=="empty"]
                pcov=union_width([(x["x1"],x["x2"]) for x in pp])/w*100
                ecov=union_width([(x["x1"],x["x2"]) for x in ee])/w*100
                analytics.append({"Estimated row":f"Row {i}","Product count":len(pp),"Empty-region count":len(ee),"Product horizontal coverage":f"{pcov:.1f}%","Empty horizontal coverage":f"{ecov:.1f}%"})
            st.subheader("Estimated shelf-row analytics")
            st.dataframe(analytics,use_container_width=True,hide_index=True)
            st.caption("Row grouping and horizontal coverage are image-based estimates, not physical shelf measurements.")
        st.warning("Research limitation: the product detector was trained on synthetic composites. The empty-shelf detector is a separate model. Combined results are a prototype and must be validated on real shelf images before reporting research accuracy.")
        if pytesseract is None: st.info("OCR package is unavailable. Install using: .venv\\Scripts\\python.exe -m pip install pytesseract")
with t2:
    st.header("Trained model paths and classes")
    for title,path,model in [("Product detector",PDET,product_detector),("Freiburg classifier",PCLS,product_classifier),("Empty-shelf detector",EDET,empty_detector)]:
        st.subheader(title); st.code(str(path.relative_to(BASE))); st.write(model.names)
