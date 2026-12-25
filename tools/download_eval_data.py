"""Download lightweight evaluation datasets (~70 MB total) for face-quality-lite.

Datasets fetched into `data/eval/`:
    1. `celebahq_clean/` (~15 MB, default 300 images):
       Unseen high-res portraits from `mattymchen/celeba-hq` (distinct from training FFHQ).
    2. `real_attrs/` (~12 MB, ~260 real photos organized in intuitive folders):
       - `good/`             : CelebA real frontal photos (Blurry=0, Eyeglasses=0, Wearing_Hat=0)
       - `eyeglasses_clear/` : CelebA real eyeglasses photos (Blurry=0, Eyeglasses=1)
       - `bad_blur/`         : CelebA real blurry photos (Blurry=1)
       - `sunglasses/`       : ATR human-parsing real photos with ground-truth Sunglasses mask
       - `with_mask/`        : Kaggle/HF real photos of people wearing face masks
    3. `xqlfw/` (~58 MB):
       Official Cross-Quality LFW verification benchmark (`xqlfw_aligned_112.zip` + `xqlfw_pairs.txt`).

Works with ZERO extra dependencies via HuggingFace Datasets Server HTTP API + stdlib `urllib`/`zipfile`,
and automatically uses `datasets` streaming when installed (honoring `HF_ENDPOINT=https://hf-mirror.com`).

Usage:
    python3 tools/download_eval_data.py --target all
    HF_ENDPOINT=https://hf-mirror.com python3 tools/download_eval_data.py --target celebahq real_attrs
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

XQLFW_ZIP_URLS: Tuple[str, ...] = (
    "https://github.com/Martlgap/xqlfw/releases/download/1.0/xqlfw_aligned_112.zip",
    "https://github.com/Martlgap/xqlfw/raw/main/xqlfw_aligned_112.zip",
)
XQLFW_PAIRS_URLS: Tuple[str, ...] = (
    "https://github.com/Martlgap/xqlfw/releases/download/1.0/xqlfw_pairs.txt",
    "https://github.com/Martlgap/xqlfw/raw/main/xqlfw_pairs.txt",
)


def _require_pil_image() -> Any:
    try:
        from PIL import Image

        return Image
    except ImportError as exc:
        raise RuntimeError(
            "Pillow is required to download HuggingFace image datasets (`celebahq`, `real_attrs`). "
            "Install it with `pip install Pillow` (or `pip install -e '.[eval]'`)."
        ) from exc


def _http_get_bytes(url: str, timeout: float = 45.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "face-quality-lite-eval/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _download_file_with_progress(url: str, dst: Path, timeout: float = 60.0) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "face-quality-lite-eval/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        read_bytes = 0
        while True:
            chunk = resp.read(256 * 1024)
            if not chunk:
                break
            out.write(chunk)
            read_bytes += len(chunk)
            if total > 0 and read_bytes % (4 * 1024 * 1024) < 256 * 1024:
                pct = 100.0 * read_bytes / total
                print(f"  ... {read_bytes / (1024 * 1024):.1f} / {total / (1024 * 1024):.1f} MB ({pct:.0f}%)", flush=True)
    tmp.replace(dst)


def _save_pil_jpg(img: Any, dst: Path, max_side: int = 512, quality: int = 93) -> None:
    Image = _require_pil_image()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        img = img.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)
    img.save(dst, format="JPEG", quality=quality)


def _iter_hf_rows(
    dataset: str,
    split: str = "train",
    config: str = "default",
    max_scan: int = 4000,
) -> Iterator[Dict[str, Any]]:
    """Yield dataset rows using `datasets` streaming if available, else HF Datasets Server REST API."""
    try:
        from datasets import load_dataset  # type: ignore

        try:
            ds = load_dataset(dataset, name=None if config == "default" else config, split=split, streaming=True)
            for idx, row in enumerate(ds):
                if idx >= max_scan:
                    break
                yield dict(row)
            return
        except ValueError:
            # Fallback for `imagefolder` repos where `datasets` streaming mis-parses folder class labels:
            # load the auto-converted Parquet branch directly via huggingface_hub (honors HF_ENDPOINT).
            ds_pq = load_dataset(
                dataset,
                name=None if config == "default" else config,
                split=split,
                revision="refs/convert/parquet",
                streaming=True,
            )
            for idx, row in enumerate(ds_pq):
                if idx >= max_scan:
                    break
                yield dict(row)
            return
    except ImportError:
        pass

    server = os.environ.get("HF_DATASETS_SERVER", "https://datasets-server.huggingface.co").rstrip("/")
    offset = 0
    batch = 100
    while offset < max_scan:
        length = min(batch, max_scan - offset)
        qs = urllib.parse.urlencode(
            {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length}
        )
        url = f"{server}/rows?{qs}"
        raw = _http_get_bytes(url, timeout=45.0)
        payload = json.loads(raw.decode("utf-8"))
        rows = payload.get("rows") or []
        if not rows:
            break
        for item in rows:
            yield dict(item.get("row") or {})
        offset += len(rows)
        if len(rows) < length:
            break


def _decode_row_image(val: Any) -> Optional[Any]:
    Image = _require_pil_image()
    if isinstance(val, Image.Image):
        return val
    if isinstance(val, dict):
        if "bytes" in val and val["bytes"]:
            return Image.open(io.BytesIO(val["bytes"]))
        if "src" in val and val["src"]:
            data = _http_get_bytes(str(val["src"]), timeout=30.0)
            return Image.open(io.BytesIO(data))
    return None


def _extract_class_names_from_info(info_payload: Dict[str, Any]) -> Tuple[str, List[str]]:
    """Extract (label_column, class_names) from HF Datasets Server `/info` JSON payload."""
    dataset_info = info_payload.get("dataset_info") or info_payload
    if isinstance(dataset_info, dict) and "default" in dataset_info and isinstance(dataset_info["default"], dict):
        dataset_info = dataset_info["default"]
    features = dataset_info.get("features") if isinstance(dataset_info, dict) else None
    if not isinstance(features, dict):
        return "label", []
    for col in ("label", "labels"):
        feat = features.get(col)
        if isinstance(feat, dict) and isinstance(feat.get("names"), list):
            return col, [str(x) for x in feat["names"]]
    return "label", []


def _resolve_hf_mask_label_ids(
    dataset: str,
    split: str = "train",
    config: str = "default",
) -> Tuple[str, Set[int], Set[str]]:
    """Query HF dataset metadata to deterministically map `with_mask` class names to integer IDs."""
    names: List[str] = []
    label_col = "label"

    try:
        from datasets import load_dataset  # type: ignore

        ds = load_dataset(dataset, name=None if config == "default" else config, split=split, streaming=True)
        feats = getattr(ds, "features", None) or {}
        for col in ("label", "labels"):
            if col in feats and hasattr(feats[col], "names") and feats[col].names:
                label_col = col
                names = [str(x) for x in feats[col].names]
                break
    except Exception:
        pass

    if not names:
        server = os.environ.get("HF_DATASETS_SERVER", "https://datasets-server.huggingface.co").rstrip("/")
        qs = urllib.parse.urlencode({"dataset": dataset, "config": config})
        try:
            raw = _http_get_bytes(f"{server}/info?{qs}", timeout=30.0)
            payload = json.loads(raw.decode("utf-8"))
            label_col, names = _extract_class_names_from_info(payload)
        except Exception:
            names = []

    exact_ids: Set[int] = set()
    broad_ids: Set[int] = set()
    matched_names: Set[str] = set()
    for idx, name in enumerate(names):
        low = name.lower().strip()
        if low in ("with_mask", "masked", "mask"):
            exact_ids.add(idx)
            matched_names.add(low)
        elif "mask" in low and not any(neg in low for neg in ("without", "no_mask", "unmask", "incorrect", "improper")):
            broad_ids.add(idx)
            matched_names.add(low)

    valid_ids = exact_ids if exact_ids else broad_ids
    return label_col, valid_ids, matched_names


def download_celebahq(out_dir: Path, limit: int = 300) -> None:
    target_dir = out_dir / "celebahq_clean"
    target_dir.mkdir(parents=True, exist_ok=True)
    existing = list(target_dir.glob("*.jpg"))
    if len(existing) >= limit:
        print(f"[celebahq] Already have {len(existing)} images in {target_dir}, skipping.")
        return

    print(f"[celebahq] Fetching {limit} unseen CelebA-HQ portraits -> {target_dir} ...")
    saved = 0
    for idx, row in enumerate(_iter_hf_rows("mattymchen/celeba-hq", split="train", max_scan=limit * 2)):
        dst = target_dir / f"celebahq_{idx:05d}.jpg"
        if dst.exists():
            saved += 1
        else:
            img = _decode_row_image(row.get("image"))
            if img is None:
                continue
            _save_pil_jpg(img, dst, max_side=512)
            saved += 1
        if saved % 50 == 0 or saved >= limit:
            print(f"  [celebahq] saved {saved}/{limit}", flush=True)
        if saved >= limit:
            break


def download_real_attrs(out_dir: Path, per_group: int = 60) -> None:
    base = out_dir / "real_attrs"
    good_dir = base / "good"
    glass_dir = base / "eyeglasses_clear"
    blur_dir = base / "bad_blur"
    sun_dir = base / "sunglasses"
    mask_dir = base / "with_mask"
    for d in (good_dir, glass_dir, blur_dir, sun_dir, mask_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. CelebA real attributes: clean good, eyeglasses, blurry
    need_good = len(list(good_dir.glob("*.jpg"))) < per_group
    need_glass = len(list(glass_dir.glob("*.jpg"))) < per_group
    need_blur = len(list(blur_dir.glob("*.jpg"))) < per_group
    if need_good or need_glass or need_blur:
        print(f"[real_attrs] Sampling CelebA human-labeled good / eyeglasses / blurry -> {base} ...")
        # Start from 0 for any incomplete group so resuming from idx=0 does not double-count existing files.
        c_good = 0 if need_good else per_group
        c_glass = 0 if need_glass else per_group
        c_blur = 0 if need_blur else per_group
        attr_rows: List[Dict[str, Any]] = []

        def _flag(v: Any) -> bool:
            return v in (True, 1, "1", "True", "true")

        for idx, row in enumerate(_iter_hf_rows("flwrlabs/celeba", split="train", max_scan=6000)):
            is_blur = _flag(row.get("Blurry"))
            is_glass = _flag(row.get("Eyeglasses"))
            is_hat = _flag(row.get("Wearing_Hat"))

            bucket: Optional[str] = None
            target_p: Optional[Path] = None
            if not is_blur and not is_glass and not is_hat and c_good < per_group:
                bucket = "good"
                target_p = good_dir / f"celeba_good_{idx:05d}.jpg"
            elif is_glass and not is_blur and not is_hat and c_glass < per_group:
                bucket = "glass"
                target_p = glass_dir / f"celeba_glass_{idx:05d}.jpg"
            elif is_blur and not is_glass and c_blur < per_group:
                bucket = "blur"
                target_p = blur_dir / f"celeba_blur_{idx:05d}.jpg"

            if target_p is not None and bucket is not None:
                saved_ok = target_p.exists()
                if not saved_ok:
                    img = _decode_row_image(row.get("image"))
                    if img is not None:
                        _save_pil_jpg(img, target_p, max_side=512)
                        saved_ok = True
                if saved_ok:
                    if bucket == "good":
                        c_good += 1
                    elif bucket == "glass":
                        c_glass += 1
                    else:
                        c_blur += 1
                    attr_rows.append(
                        {
                            "filename": target_p.name,
                            "Blurry": int(is_blur),
                            "Eyeglasses": int(is_glass),
                            "Wearing_Hat": int(is_hat),
                        }
                    )
            if c_good >= per_group and c_glass >= per_group and c_blur >= per_group:
                break

        if attr_rows:
            with (base / "celeba_attributes.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["filename", "Blurry", "Eyeglasses", "Wearing_Hat"])
                writer.writeheader()
                writer.writerows(attr_rows)
        print(
            f"  [real_attrs] CelebA done: good={len(list(good_dir.glob('*.jpg')))}, "
            f"eyeglasses={len(list(glass_dir.glob('*.jpg')))}, blurry={len(list(blur_dir.glob('*.jpg')))}"
        )

    # 2. Real sunglasses via ATR human-parsing ground-truth segmentation (Label 3 == Sunglasses)
    if len(list(sun_dir.glob("*.jpg"))) < per_group:
        print(f"[real_attrs] Sampling real sunglasses photos (pixel GT label=3) -> {sun_dir} ...")
        import numpy as np

        c_sun = 0
        for idx, row in enumerate(_iter_hf_rows("mattmdjaga/human_parsing_dataset", split="train", max_scan=3500)):
            dst = sun_dir / f"real_sunglasses_{idx:05d}.jpg"
            if dst.exists():
                c_sun += 1
                if c_sun >= per_group:
                    break
                continue
            mask_img = _decode_row_image(row.get("mask"))
            if mask_img is None:
                continue
            arr = np.asarray(mask_img)
            if arr.ndim == 3:
                arr = arr[..., 0]
            # Label 3 is Sunglasses, Label 11 is Face in ATR human parsing
            sun_px = int((arr == 3).sum())
            face_px = int((arr == 11).sum())
            if sun_px < 120 or face_px < 400 or (sun_px / float(face_px + sun_px)) < 0.06:
                continue
            rgb_img = _decode_row_image(row.get("image"))
            if rgb_img is None:
                continue
            _save_pil_jpg(rgb_img, dst, max_side=640)
            c_sun += 1
            if c_sun >= per_group:
                break
        print(f"  [real_attrs] Real sunglasses saved: {len(list(sun_dir.glob('*.jpg')))}")

    # 3. Real face masks from Kai1014/facemask-kaggle (resolve ClassLabel ID from dataset metadata)
    if len(list(mask_dir.glob("*.jpg"))) < per_group:
        print(f"[real_attrs] Sampling real face-mask photos -> {mask_dir} ...")
        label_col, mask_label_ids, mask_label_names = _resolve_hf_mask_label_ids("Kai1014/facemask-kaggle")
        if not mask_label_ids:
            print(
                "  [real_attrs] Warning: Could not verify ClassLabel mapping for Kai1014/facemask-kaggle; "
                "accepting only explicit string labels ('with_mask'/'mask')."
            )
        else:
            print(
                f"  [real_attrs] Resolved masked class column='{label_col}' ids={sorted(mask_label_ids)} "
                f"names={sorted(mask_label_names)}"
            )

        c_mask = 0
        for idx, row in enumerate(_iter_hf_rows("Kai1014/facemask-kaggle", split="train", max_scan=1500)):
            lbl = row.get(label_col) if label_col in row else row.get("label", row.get("labels"))
            is_masked = False
            if isinstance(lbl, (int, bool)) and not isinstance(lbl, bool):
                is_masked = int(lbl) in mask_label_ids
            elif isinstance(lbl, str):
                low = lbl.strip().lower()
                if low.isdigit():
                    is_masked = int(low) in mask_label_ids
                else:
                    is_masked = low in ("with_mask", "masked", "mask") or (
                        "mask" in low and not any(neg in low for neg in ("without", "no_mask", "unmask", "incorrect"))
                    )
            if not is_masked:
                continue

            dst = mask_dir / f"real_mask_{idx:05d}.jpg"
            if dst.exists():
                c_mask += 1
            else:
                img = _decode_row_image(row.get("image"))
                if img is None:
                    continue
                _save_pil_jpg(img, dst, max_side=512)
                c_mask += 1
            if c_mask >= per_group:
                break
        print(f"  [real_attrs] Real masks saved: {len(list(mask_dir.glob('*.jpg')))}")


def _download_with_fallbacks(urls: Sequence[str], dst: Path, gh_proxy: str = "", timeout: float = 60.0) -> None:
    prefix = gh_proxy.rstrip("/") + "/" if gh_proxy else ""
    last_exc: Optional[Exception] = None
    for raw_url in urls:
        url = (prefix + raw_url) if (prefix and "github.com" in raw_url) else raw_url
        try:
            _download_file_with_progress(url, dst, timeout=timeout)
            return
        except Exception as exc:
            last_exc = exc
            print(f"  [xqlfw] Mirror failed ({url}): {exc}", flush=True)
    raise RuntimeError(
        f"Failed to download {dst.name} from all mirrors. "
        "You can download it manually from https://martlgap.github.io/xqlfw/."
    ) from last_exc


def _safe_extract_zip(zip_path: Path, target_dir: Path) -> None:
    """Extract zip archive while rejecting Zip Slip path traversal entries."""
    root = target_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            dest = (root / member.filename).resolve()
            if dest != root and root not in dest.parents:
                raise RuntimeError(f"Unsafe path in zip archive: {member.filename}")
        zf.extractall(root)


def download_xqlfw(out_dir: Path, gh_proxy: str = "") -> None:
    xq_dir = out_dir / "xqlfw"
    xq_dir.mkdir(parents=True, exist_ok=True)
    pairs_dst = xq_dir / "xqlfw_pairs.txt"
    zip_dst = xq_dir / "xqlfw_aligned_112.zip"
    marker = xq_dir / ".extracted"

    if not pairs_dst.exists():
        print(f"[xqlfw] Downloading xqlfw_pairs.txt -> {pairs_dst} ...")
        _download_with_fallbacks(XQLFW_PAIRS_URLS, pairs_dst, gh_proxy=gh_proxy, timeout=60.0)

    if marker.exists():
        print(f"[xqlfw] Already extracted in {xq_dir}, skipping.")
        return

    if not zip_dst.exists():
        print(f"[xqlfw] Downloading xqlfw_aligned_112.zip (~58 MB) -> {zip_dst} ...")
        _download_with_fallbacks(XQLFW_ZIP_URLS, zip_dst, gh_proxy=gh_proxy, timeout=180.0)

    print(f"[xqlfw] Extracting {zip_dst} ...")
    _safe_extract_zip(zip_dst, xq_dir)
    marker.write_text("ok\n", encoding="utf-8")
    print(f"[xqlfw] Ready at {xq_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download evaluation datasets (~70 MB) for face-quality-lite")
    parser.add_argument(
        "--target",
        nargs="+",
        default=["all"],
        choices=["all", "celebahq", "real_attrs", "xqlfw"],
        help="Which dataset(s) to download",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/eval"))
    parser.add_argument("--celebahq-limit", type=int, default=300)
    parser.add_argument("--per-attr-group", type=int, default=60)
    parser.add_argument(
        "--gh-proxy",
        type=str,
        default="",
        help="Optional GitHub proxy prefix for XQLFW download in mainland China",
    )
    args = parser.parse_args()

    targets = {"celebahq", "real_attrs", "xqlfw"} if "all" in args.target else set(args.target)
    if "celebahq" in targets:
        download_celebahq(args.out_dir, limit=args.celebahq_limit)
    if "real_attrs" in targets:
        download_real_attrs(args.out_dir, per_group=args.per_attr_group)
    if "xqlfw" in targets:
        download_xqlfw(args.out_dir, gh_proxy=args.gh_proxy)

    print(f"\nAll requested evaluation datasets are ready under: {args.out_dir.resolve()}")
    print("Note: Public benchmarks (CelebA/CelebA-HQ/XQLFW) are for non-commercial evaluation only.")


if __name__ == "__main__":
    main()
