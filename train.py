from ultralytics import YOLO

def main():
    model = YOLO("yolo11n.pt")
    model.train(
        data="D:/traffic-light-detection/data/data.yaml",
        epochs=50,
        imgsz=640,
        batch=4,
        device="cpu",
        workers=0,
        project="D:/traffic-light-detection/runs",
        name="traffic_light_v1"
    )

if __name__ == "__main__":
    main()
