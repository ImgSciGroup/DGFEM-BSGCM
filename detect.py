"""Run batch prediction with a trained YOLO11 checkpoint."""

import argparse

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, help="Path to the trained .pt checkpoint")
    parser.add_argument("--source", required=True, help="Path to an image or an image directory")
    parser.add_argument("--device", default=None, help='Inference device, for example "0" or "cpu"')
    parser.add_argument("--imgsz", type=int, default=800, help="Input image size")
    parser.add_argument("--project", default="runs/detect", help="Output root directory")
    parser.add_argument("--name", default="predict", help="Output run name")
    args = parser.parse_args()

    model = YOLO(args.weights)
    for _ in model.predict(
        source=args.source,
        imgsz=args.imgsz,
        device=args.device,
        project=args.project,
        name=args.name,
        save=True,
        save_txt=True,
        save_conf=True,
        stream=True,
    ):
        pass


if __name__ == "__main__":
    main()
