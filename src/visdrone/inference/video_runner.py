"""Video and image-sequence inference runner."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from visdrone.utils import paths

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def compile_frames_to_video(frames_dir: Path, video_path: Path, fps: int = 30) -> bool:
    """Compile rendered frames in ``frames_dir`` into an MP4 video."""
    import cv2

    frames = sorted(list(frames_dir.glob("*.jpg")) + list(frames_dir.glob("*.png")))
    if not frames:
        print(f"No frames found in {frames_dir.name}")
        return False

    first_frame = cv2.imread(str(frames[0]))
    if first_frame is None:
        print(f"ERROR: Could not read first frame in {frames_dir}")
        return False

    height, width = first_frame.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))
    if not out.isOpened():
        print(f"ERROR: Could not create video writer at {video_path}")
        return False

    try:
        for frame_path in frames:
            frame = cv2.imread(str(frame_path))
            if frame is not None:
                out.write(frame)
    finally:
        out.release()

    print(f"Video saved: {video_path.name}")
    return True


def _process_video_file(
    model: object,
    video_path: Path,
    output_dir: Path,
    conf: float,
    imgsz: int,
    save: bool,
    show: bool,
) -> int:
    results = model.predict(
        source=str(video_path),
        imgsz=imgsz,
        conf=conf,
        iou=0.7,
        max_det=500,
        save=save,
        show=show,
        project=str(output_dir.parent),
        name=output_dir.name,
        exist_ok=True,
        stream=True,
        verbose=True,
    )
    return sum(1 for _ in results)


def _process_sequence_dir(
    model: object,
    seq_folder: Path,
    output_dir: Path,
    conf: float,
    imgsz: int,
    fps: int,
    save: bool,
    show: bool,
) -> int:
    images = sorted(list(seq_folder.glob("*.jpg")) + list(seq_folder.glob("*.png")))
    if not images:
        print(f"WARNING: No images found in {seq_folder.name}")
        return 0

    seq_output = output_dir / seq_folder.name
    seq_output.mkdir(parents=True, exist_ok=True)

    results = model.predict(
        source=str(seq_folder),
        imgsz=imgsz,
        conf=conf,
        iou=0.7,
        max_det=500,
        save=save,
        show=show,
        project=str(output_dir),
        name=seq_folder.name,
        exist_ok=True,
        stream=True,
        verbose=False,
    )
    frame_count = 0
    for _ in results:
        frame_count += 1
        if frame_count % 50 == 0:
            print(f"  Processed {frame_count}/{len(images)} frames...")

    if save:
        compile_frames_to_video(seq_output, output_dir / f"{seq_folder.name}.mp4", fps=fps)

    return frame_count


def run_video_inference(
    video_source: Path | str | None = None,
    weights_path: Path | str | None = None,
    conf: float = 0.3,
    imgsz: int = 640,
    fps: int = 30,
    save: bool = True,
    show: bool = False,
) -> Path:
    """Run inference on a video file, sequence folder, or directory of sequences."""
    from ultralytics import YOLO

    resolved_weights = (
        paths.resolve_config_path(weights_path)
        if weights_path is not None
        else paths.find_latest_weights()
    )
    if not resolved_weights.exists():
        raise FileNotFoundError(f"Weights not found: {resolved_weights}")

    if video_source is not None:
        source_path = paths.resolve_config_path(video_source)
    elif paths.VID_VAL_SEQUENCES is not None:
        source_path = paths.VID_VAL_SEQUENCES
    else:
        raise FileNotFoundError("vid_val_sequences is not configured in configs/paths.yaml")

    if not source_path.exists():
        raise FileNotFoundError(f"Video source not found: {source_path}")

    model = YOLO(str(resolved_weights))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = paths.VIDEOS / f"demo_{timestamp}"
    paths.ensure_dirs(output_dir)

    if source_path.is_file():
        _process_video_file(model, source_path, output_dir, conf, imgsz, save, show)
    elif source_path.is_dir():
        images_in_dir = sorted(list(source_path.glob("*.jpg")) + list(source_path.glob("*.png")))
        if images_in_dir:
            _process_sequence_dir(model, source_path, output_dir, conf, imgsz, fps, save, show)
        else:
            video_files = (
                list(source_path.glob("*.mp4"))
                + list(source_path.glob("*.avi"))
                + list(source_path.glob("*.mov"))
            )
            sequence_folders = sorted(d for d in source_path.iterdir() if d.is_dir())
            if not video_files and not sequence_folders:
                raise FileNotFoundError(f"No videos or sequence folders found in {source_path}")
            for vf in sorted(video_files):
                _process_video_file(model, vf, output_dir, conf, imgsz, save, show)
            for seq_dir in sequence_folders:
                _process_sequence_dir(model, seq_dir, output_dir, conf, imgsz, fps, save, show)
    else:
        raise ValueError(f"Invalid video source: {source_path}")

    return output_dir
