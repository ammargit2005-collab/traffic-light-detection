from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import streamlit as st
from ultralytics import YOLO

st.set_page_config(
    page_title="Smart Traffic Light Detection (YOLOv11)",
    layout="wide",
)

st.title("🚦 Smart Traffic Light Detection (YOLOv11)")
st.write(
    "ارفع صورة شارع أو إشارة مرور لاكتشاف حالة الإشارة باستخدام نموذج YOLOv11."
)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = (
    BASE_DIR / "runs" / "traffic_light_v1-3" / "weights" / "best.pt"
)
FALLBACK_MODEL_PATH = BASE_DIR / "best.pt"


def resolve_model_path(custom_path_text: str) -> Path:
    cleaned = custom_path_text.strip()
    if cleaned:
        candidate = Path(cleaned)
        if not candidate.is_absolute():
            candidate = BASE_DIR / candidate
        return candidate

    if DEFAULT_MODEL_PATH.exists():
        return DEFAULT_MODEL_PATH
    return FALLBACK_MODEL_PATH


@st.cache_resource
def load_model(path_str: str) -> YOLO:
    return YOLO(path_str)


with st.sidebar:
    st.header("إعدادات الاكتشاف ⚙️")
    conf_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.01,
        max_value=1.00,
        value=0.10,
        step=0.01,
    )
    img_size = st.selectbox(
        "Image Size (imgsz)",
        options=[416, 640, 800],
        index=1,
    )
    custom_model_input = st.text_input(
        "مسار ملف الأوزان (.pt) اختياري",
        value="",
        placeholder="مثال: runs/traffic_light_v1-3/weights/best.pt",
    )

model_path = resolve_model_path(custom_model_input)

if not model_path.exists():
    st.error(
        f"لم يتم العثور على ملف الأوزان في المسار: `{model_path}`. "
        "تأكد من وجود ملف `best.pt` أو ارفع التدريب على GitHub."
    )
    st.stop()

try:
    model = load_model(str(model_path))
except Exception as exc:
    st.error(f"حدث خطأ أثناء تحميل النموذج: {exc}")
    st.stop()

uploaded_file = st.file_uploader(
    "اختر صورة (JPG, JPEG, PNG, WEBP)",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    img_array = np.array(image)
    bgr_image = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

    with st.spinner("جاري تحليل الصورة واكتشاف إشارات المرور..."):
        results = model.predict(
            source=bgr_image,
            conf=conf_threshold,
            imgsz=img_size,
            verbose=False,
        )

    result = results[0]
    annotated_bgr = result.plot()
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("الصورة الأصلية")
        st.image(image, width="stretch")

    with col2:
        st.subheader("نتيجة الاكتشاف")
        st.image(annotated_rgb, width="stretch")

    st.subheader("تفاصيل الإشارات المكتشفة 📋")
    boxes = result.boxes

    if boxes is None or len(boxes) == 0:
        st.warning(
            "لم يتم اكتشاف أي إشارة مرور عند مستوى الثقة الحالي. جرّب تقليل "
            "`Confidence Threshold` أو تجربة صورة أوضح من مجموعة البيانات."
        )
    else:
        names = result.names
        detections = []
        for box in boxes:
            cls_id = int(box.cls[0].item())
            conf_val = float(box.conf[0].item())
            label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else names[cls_id]
            detections.append(
                {
                    "Class": label,
                    "Confidence": f"{conf_val:.2%}",
                }
            )

        st.success(f"تم اكتشاف {len(detections)} إشارة مرور.")
        st.table(detections)