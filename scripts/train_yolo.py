import argparse

from ultralytics import YOLO

from sim3d import paths

DATA = paths.DATASET_DIR / "synth_fall" / "data.yaml"
RUNS = paths.ROOT / "runs" / "pose"


def train(args):
    model = YOLO(args.model)
    return model.train(data=str(DATA), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                       project=str(RUNS), name=args.name, seed=0, patience=15, workers=8, plots=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolo11s-pose.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--name", default="exp1_synth")
    train(parser.parse_args())
