from pathlib import Path
import numpy as np
from PIL import Image
import streamlit as st
from ultralytics import YOLO

st.set_page_config(
    page_title="Smart Traffic Light Detection",
    page_icon="🚦",
    layout="wide",
)

st.title("🚦 Smart Traffic Light Detection (YOLOv11)")
st.write(
    "ارفع صورة شارع أو إشارة مرور لاكتشاف حالة الإشارة باستخدام نموذج YOLOv11."
)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = (
    BASE_DIR / "runs" / "traffic_light_v1-2" / "weights" / "best.pt"
)
FALLBACK_MODEL_PATH = BASE_DIR / "best.pt" 

model_path = DEFAULT_MODEL_PATH

DEFAULT_MODEL_PATH = BASE_DIR / "runs" / "traffic_light_v1-3" / "weights" / "best.pt"


@st.cache_resource
def load_model(path):
  return YOLO(str(path))


if not model_path.exists():
  st.error(f"ملف الموديل غير موجود في المسار: {model_path}")
  st.stop()

model = load_model(model_path)

st.sidebar.header("⚙️ إعدادات الاكتشاف")
conf_threshold = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.25,
    step=0.05,
)
img_size = st.sidebar.selectbox(
    "Image Size (imgsz)", options=[416, 640], index=0
)

uploaded_file = st.file_uploader(
    "اختر صورة (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"]
)

image = None
if uploaded_file is not None:
  image = Image.open(uploaded_file).convert("RGB")
else:
  test_dir = BASE_DIR / "data" / "test" / "images"
  if test_dir.exists():
    sample_images = sorted(
        list(test_dir.glob("*.jpg")) + list(test_dir.glob("*.png"))
    )
    if sample_images:
      sample_names = ["اختر صورة من مجلد الاختبار للتجربة..."] + [
          p.name for p in sample_images[:30]
      ]
      selected_sample = st.selectbox(
          "أو جرّب صورة جاهزة من بيانات الاختبار:", sample_names
      )
      if selected_sample != sample_names[0]:
        image = Image.open(test_dir / selected_sample).convert("RGB")

if image is not None:
  col1, col2 = st.columns(2)
  with col1:
    st.subheader("الصورة الأصلية")
    st.image(image, use_container_width=True)

  with st.spinner("جاري تحليل الصورة..."):
    results = model.predict(
        source=np.array(image), conf=conf_threshold, imgsz=img_size, device="cpu"
    )
    annotated_bgr = results[0].plot()
    annotated_rgb = annotated_bgr[:, :, ::-1]

  with col2:
    st.subheader("نتيجة الاكتشاف")
    st.image(annotated_rgb, use_container_width=True)

  boxes = results[0].boxes
  st.subheader("📋 تفاصيل الإشارات المكتشفة")
  if boxes is not None and len(boxes) > 0:
    for i, box in enumerate(boxes, start=1):
      cls_id = int(box.cls[0])
      cls_name = model.names.get(cls_id, str(cls_id))
      conf = float(box.conf[0])
      st.success(f"**{i}. {cls_name}** — نسبة الثقة: `{conf:.2%}`")
  else:
    st.warning(
        "لم يتم اكتشاف أي إشارة مرور عند مستوى الثقة الحالي. جرّب تقليل"
        " Confidence Threshold من القائمة الجانبية."
    )