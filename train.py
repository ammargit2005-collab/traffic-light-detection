from pathlib import Path
from ultralytics import YOLO


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    data_yaml = base_dir / "data" / "data.yaml"
    project_dir = base_dir / "runs"

    model = YOLO("yolo11n.pt")
    model.train(
        data=str(data_yaml),
        epochs=25,
        imgsz=512,
        batch=8,
        device="cpu",
        workers=2,
        project=str(project_dir),
        name="traffic_light_v1-4",
        exist_ok=True,
    )


if __name__ == "__main__":
    main()