# -*- coding: utf-8 -*-
"""
Batch inference on a folder of strawberry images:
- Faster R-CNN: detection (bboxes + scores)
- DenseNet121 head: estimate diameter / length / phenology score for each detected fruit crop

Outputs:
- <output_dir>/annotated/*.jpg  (annotated, resized images)
- <output_dir>/predictions.csv  (one row per detected bbox)
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

import KGCV_util as util


def _iter_images(input_dir: Path) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    paths: List[Path] = []
    for p in input_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            paths.append(p)
    paths.sort()
    return paths


def _clamp_box(box: List[float], w: int, h: int) -> Tuple[int, int, int, int]:
    x0, y0, x1, y1 = box
    x0 = int(max(0, min(w - 1, round(x0))))
    y0 = int(max(0, min(h - 1, round(y0))))
    x1 = int(max(0, min(w, round(x1))))
    y1 = int(max(0, min(h, round(y1))))
    if x1 <= x0:
        x1 = min(w, x0 + 1)
    if y1 <= y0:
        y1 = min(h, y0 + 1)
    return x0, y0, x1, y1


def _crop_and_transform(
    img_pil: Image.Image,
    bbox: List[float],
    obj_enlarge: float,
    obj_size: int,
    transforms: util.ToTensor,
) -> torch.Tensor:
    w, h = img_pil.size
    x0, y0, x1, y1 = _clamp_box(bbox, w, h)
    bw = x1 - x0
    bh = y1 - y0
    pad_w = int(round(bw * obj_enlarge))
    pad_h = int(round(bh * obj_enlarge))
    x0 = max(0, x0 - pad_w)
    y0 = max(0, y0 - pad_h)
    x1 = min(w, x1 + pad_w)
    y1 = min(h, y1 + pad_h)

    crop = img_pil.crop((x0, y0, x1, y1)).resize((obj_size, obj_size), resample=0)
    t, _ = transforms(crop)
    return t


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True, help="Folder containing images.")
    parser.add_argument("--output_dir", default="results_infer", help="Output folder.")
    parser.add_argument("--score_thresh", type=float, default=0.5, help="Detection score threshold.")
    parser.add_argument("--max_boxes", type=int, default=20, help="Max boxes per image after thresholding.")
    parser.add_argument("--resize_scale", type=float, default=0.25, help="Resize scale before detection.")
    args = parser.parse_args()

    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"{device} is available.")

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    annotated_dir = output_dir / "annotated"
    annotated_dir.mkdir(parents=True, exist_ok=True)

    # Models
    model_fasterRcnn = torch.load(
        "models/fasterRcnn.pth",
        weights_only=False,
        map_location=torch.device("cpu"),
    ).to(device)
    model_fasterRcnn.eval()

    model_cnn = util.ImageClassificationModel(model="densenet121", outNum=3).to(device)
    model_cnn.load_state_dict(
        torch.load(
            "models/densenet121_state_dict.pth",
            weights_only=False,
            map_location=torch.device("cpu"),
        )
    )
    model_cnn.eval()

    trans = util.ToTensor()
    normlize_coef = 1 / 40

    # CSV output
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "predictions.csv"
    img_paths = _iter_images(input_dir)
    if not img_paths:
        raise FileNotFoundError(f"No images found under: {input_dir}")

    # Try a default font; fall back silently.
    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except Exception:
        font = None

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_path",
                "image_name",
                "box_index",
                "score",
                "x0",
                "y0",
                "x1",
                "y1",
                "diameter_mm",
                "length_mm",
                "pheno_score",
            ],
        )
        writer.writeheader()

        with torch.no_grad():
            for img_path in img_paths:
                img = Image.open(img_path).convert("RGB")
                img = ImageOps.exif_transpose(img)

                # resize for detection (match demo behavior)
                if args.resize_scale != 1.0:
                    img = img.resize(
                        (int(img.size[0] * args.resize_scale), int(img.size[1] * args.resize_scale)),
                        resample=0,
                    )

                img_t, _ = trans(img)
                pred = model_fasterRcnn(img_t.unsqueeze(0).to(device))[0]
                boxes = pred["boxes"].detach().cpu().tolist()
                scores = pred["scores"].detach().cpu().tolist()

                keep = [i for i, s in enumerate(scores) if s >= args.score_thresh]
                keep = keep[: max(0, int(args.max_boxes))]

                draw = ImageDraw.Draw(img)
                for j, idx in enumerate(keep):
                    bbox = boxes[idx]
                    score = float(scores[idx])

                    crop_t = _crop_and_transform(
                        img_pil=img,
                        bbox=bbox,
                        obj_enlarge=0.2,
                        obj_size=256,
                        transforms=trans,
                    )

                    out = torch.squeeze(model_cnn(crop_t.unsqueeze(0).to(device)))
                    dia_mm = float((out[0] / normlize_coef).detach().cpu().numpy())
                    len_mm = float((out[1] / normlize_coef).detach().cpu().numpy())
                    pheno_score = float((out[2] / 0.1).detach().cpu().numpy())

                    x0, y0, x1, y1 = _clamp_box(bbox, *img.size)
                    draw.rectangle([x0, y0, x1, y1], outline="red", width=2)
                    label = f"{score:.2f} D:{dia_mm:.1f} L:{len_mm:.1f} P:{pheno_score:.1f}"
                    if font is not None:
                        draw.text((x0 + 2, max(0, y0 - 18)), label, fill="red", font=font)
                    else:
                        draw.text((x0 + 2, max(0, y0 - 18)), label, fill="red")

                    writer.writerow(
                        {
                            "image_path": str(img_path),
                            "image_name": img_path.name,
                            "box_index": j,
                            "score": score,
                            "x0": x0,
                            "y0": y0,
                            "x1": x1,
                            "y1": y1,
                            "diameter_mm": dia_mm,
                            "length_mm": len_mm,
                            "pheno_score": pheno_score,
                        }
                    )

                out_img = annotated_dir / (img_path.stem + "_annotated.jpg")
                img.save(out_img, quality=95)

    print(f"Done. CSV: {csv_path}")
    print(f"Annotated images: {annotated_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

