"""Inventory original local footage and build review sheets; no defect claims."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np


def inspect(path: Path, out: Path, samples=12):
    out.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        return {"file": str(path), "status": "missing", "defect_assessment": "not inspected"}
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    info = {"file": str(path.resolve()), "sha256": digest.hexdigest(), "bytes": path.stat().st_size,
            "defect_assessment": "Manual review required. Optical anomaly is not a confirmed PET defect."}
    is_photo = path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    cap = None
    tiles = []
    try:
        if is_photo:
            frame = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            frames = [(None, frame)]
            if frame is None:
                raise ValueError("Photo decoder failed")
            info.update(status="decoded_photo", width=frame.shape[1], height=frame.shape[0])
        else:
            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                raise ValueError("Video decoder failed")
            count, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
            info.update(status="sampled_video", reported_frames=count, reported_fps=fps,
                        reported_duration_s=count/fps if fps > 0 else None,
                        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                        note="Contact sheet samples are not exhaustive. Phone VFR/compression, glare, blur and absent scale may prevent defect assessment.")
            frames = []
            for index in np.linspace(0, max(0, count-1), min(samples, max(count, 1)), dtype=int):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                ok, frame = cap.read()
                if ok:
                    frames.append((int(index), frame))
            info["sampled_frames"] = [i for i, _ in frames]
            if not frames:
                raise ValueError("No frames decoded")
        for index, frame in frames:
            h, w = frame.shape[:2]
            scaled = cv2.resize(frame, (400, max(1, round(400*h/w))))
            tile = np.full((285, 400, 3), 24, dtype=np.uint8)
            scaled = cv2.resize(scaled, (min(400, round(w*min(400/w, 250/h))), min(250, round(h*min(400/w, 250/h)))))
            tile[:scaled.shape[0], :scaled.shape[1]] = scaled
            label = "PHOTO - scale unknown" if index is None else f"frame {index} / {index/fps:.3f}s (nominal)" if fps > 0 else f"frame {index}"
            cv2.putText(tile, label, (8, 273), cv2.FONT_HERSHEY_SIMPLEX, .48, (230, 230, 230), 1)
            tiles.append(tile)
        cols = min(3, len(tiles))
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        contact = np.vstack([np.hstack(tiles[i:i+cols]) for i in range(0, len(tiles), cols)])
        target = out / f"{path.stem}_contact.jpg"
        if not cv2.imwrite(str(target), contact):
            raise OSError("Could not save review sheet")
        info["review_sheet"] = str(target)
    except Exception as exc:
        info.update(status="error", error=str(exc))
    finally:
        if cap is not None:
            cap.release()
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("media_review"))
    args = parser.parse_args()
    records = [inspect(path, args.out) for path in args.files]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"inventory.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(records, ensure_ascii=False, indent=2))
    return int(any(x["status"] in ("missing", "error") for x in records))


if __name__ == "__main__":
    raise SystemExit(main())
