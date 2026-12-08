"""Run detector inference on video files or VisDrone2019-VID-val image sequences."""

from __future__ import annotations

import argparse

from visdrone.inference import run_video_inference


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Video/sequence inference for VisDrone.")
    parser.add_argument("--weights", type=str, default=None, help="Checkpoint path (.pt).")
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="Video file or sequence directory (defaults to paths.VID_VAL_SEQUENCES).",
    )
    parser.add_argument("--conf", type=float, default=0.3, help="Confidence threshold.")
    parser.add_argument(
        "--imgsz", type=int, default=640, help="Inference image size (default: 640)."
    )
    parser.add_argument("--fps", type=int, default=30, help="Compiled MP4 frame rate.")
    parser.add_argument(
        "--save", action="store_true", default=True, help="Save outputs (default: True)."
    )
    parser.add_argument("--no-save", dest="save", action="store_false", help="Do not save outputs.")
    parser.add_argument("--show", action="store_true", help="Display live frames.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = run_video_inference(
        video_source=args.video,
        weights_path=args.weights,
        conf=args.conf,
        imgsz=args.imgsz,
        fps=args.fps,
        save=args.save,
        show=args.show,
    )
    print(f"Video inference complete. Outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
