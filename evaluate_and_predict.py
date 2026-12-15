from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path("D:/traffic-light-detection")
WEIGHTS_PATH = BASE_DIR / "runs/traffic_light_v1-2/weights/best.pt"
DATA_YAML = BASE_DIR / "data/data.yaml"
TEST_IMAGES = BASE_DIR / "data/test/images"


def evaluate_model():
    model = YOLO(str(WEIGHTS_PATH))
    metrics = model.val(
        data=str(DATA_YAML),
        split="val",
        imgsz=416,
        device="cpu",
        project=str(BASE_DIR / "runs/val"),
        name="traffic_light_val",
    )
    print("mAP50:", metrics.box.map50)
    print("mAP50-95:", metrics.box.map)


def run_prediction(source_path=None):
    model = YOLO(str(WEIGHTS_PATH))
    target = source_path if source_path else str(TEST_IMAGES)
    model.predict(
        source=target,
        conf=0.25,
        imgsz=416,
        device="cpu",
        save=True,
        project=str(BASE_DIR / "runs/predict"),
        name="traffic_light_preds",
    )


if __name__ == "__main__":
    evaluate_model()
    run_prediction()
