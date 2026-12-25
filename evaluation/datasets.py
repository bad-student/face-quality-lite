"""Dataset loaders for evaluation: non-circular clean gallery, verification pairs, & labeled folders/CSVs."""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .scorer import FaceScorer, ScoreRecord

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class CleanGalleryItem:
    path: Path
    baseline_record: ScoreRecord


@dataclass
class VerificationPair:
    path_a: Path
    path_b: Path
    is_same: bool


@dataclass
class LabeledSample:
    path: Path
    accept: bool          # True = should pass quality gate; False = should be rejected
    reason: str = ""      # "", "blur", "light", "occ_eye", "occ_mouth", "yinyang", "pose", "other"
    category: str = ""    # e.g. "eyeglasses_clear", "sunglasses", "mask", "good", "bad"


def collect_images(root: Path) -> List[Path]:
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def _load_external_clean_filter(attributes_csv: Optional[Path]) -> Optional[Dict[str, bool]]:
    """Optional external ground-truth filter (e.g. CelebA Blurry=0, Eyeglasses=0, Wearing_Hat=0)."""
    if attributes_csv is None or not attributes_csv.exists():
        return None
    allowed: Dict[str, bool] = {}
    with attributes_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fname = (row.get("filename") or row.get("path") or "").strip()
            if not fname:
                continue
            blurry = str(row.get("Blurry", "0")).strip().lower() in ("1", "true", "yes")
            glasses = str(row.get("Eyeglasses", "0")).strip().lower() in ("1", "true", "yes")
            hat = str(row.get("Wearing_Hat", "0")).strip().lower() in ("1", "true", "yes")
            allowed[Path(fname).name] = not (blurry or glasses or hat)
    return allowed


def select_clean_gallery(
    image_dir: Path,
    scorer: FaceScorer,
    max_images: int = 300,
    attributes_csv: Optional[Path] = None,
) -> Tuple[List[CleanGalleryItem], Dict[str, int]]:
    """Select frontal, resolution-compliant base images WITHOUT touching BlurLightNet scores.

    Guarantees zero circularity: Stage 2 quality outputs (blur, light, occ_*, yinyang) are
    NEVER used to filter the clean gallery, so Level-0 false rejections remain 100% honest.
    """
    paths = collect_images(image_dir)
    ext_filter = _load_external_clean_filter(attributes_csv or (image_dir / "attributes.csv"))

    stats = {"scanned": 0, "filtered_external_attr": 0, "filtered_geometry": 0, "selected": 0}
    selected: List[CleanGalleryItem] = []

    for p in paths:
        if max_images > 0 and len(selected) >= max_images:
            break
        stats["scanned"] += 1
        if ext_filter is not None and not ext_filter.get(p.name, True):
            stats["filtered_external_attr"] += 1
            continue

        rec = scorer.score_file(
            p,
            prealigned_112="no",
            keep_image=True,
            keep_embedding=False,
            extract_feature=False,
        )
        if not rec.detected or rec.geom_code.value != "OK":
            stats["filtered_geometry"] += 1
            continue

        selected.append(CleanGalleryItem(path=p, baseline_record=rec))

    stats["selected"] = len(selected)
    return selected, stats


# ---------------------------------------------------------------------------
# LFW / XQLFW pairs.txt, CSV pairs, and identity folder pair builders
# ---------------------------------------------------------------------------


def _resolve_lfw_image(images_root: Path, person: str, index_str: str) -> Optional[Path]:
    idx = int(index_str)
    stem = f"{person}_{idx:04d}"
    for ext in (".jpg", ".png", ".jpeg", ".bmp", ".webp"):
        cand = images_root / person / f"{stem}{ext}"
        if cand.exists():
            return cand
        flat = images_root / f"{stem}{ext}"
        if flat.exists():
            return flat
    return None


def parse_lfw_pairs_txt(images_root: Path, pairs_file: Path) -> List[VerificationPair]:
    """Parse standard LFW / XQLFW pairs.txt (supports 10-fold header or headerless lines)."""
    pairs: List[VerificationPair] = []
    lines = [ln.strip() for ln in pairs_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for ln in lines:
        parts = ln.split()
        if len(parts) in (1, 2) and all(tok.isdigit() for tok in parts):
            continue  # header line like "10 300"
        if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
            pa = _resolve_lfw_image(images_root, parts[0], parts[1])
            pb = _resolve_lfw_image(images_root, parts[0], parts[2])
            if pa and pb:
                pairs.append(VerificationPair(pa, pb, is_same=True))
        elif len(parts) == 4 and parts[1].isdigit() and parts[3].isdigit():
            pa = _resolve_lfw_image(images_root, parts[0], parts[1])
            pb = _resolve_lfw_image(images_root, parts[2], parts[3])
            if pa and pb:
                pairs.append(VerificationPair(pa, pb, is_same=False))
    return pairs


def parse_pairs_csv(base_dir: Path, csv_file: Path) -> List[VerificationPair]:
    pairs: List[VerificationPair] = []
    with csv_file.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 3:
                continue
            a_raw, b_raw, flag = row[0].strip(), row[1].strip(), row[2].strip().lower()
            if flag in ("is_same", "same", "label"):
                continue
            pa = Path(a_raw) if Path(a_raw).is_absolute() else (base_dir / a_raw)
            pb = Path(b_raw) if Path(b_raw).is_absolute() else (base_dir / b_raw)
            if not pa.exists():
                pa = csv_file.parent / a_raw
            if not pb.exists():
                pb = csv_file.parent / b_raw
            if pa.exists() and pb.exists():
                is_same = flag in ("1", "true", "yes", "same")
                pairs.append(VerificationPair(pa, pb, is_same=is_same))
    return pairs


def build_pairs_from_identity_folders(
    identities_dir: Path,
    max_pairs: int = 3000,
    seed: int = 42,
) -> List[VerificationPair]:
    """Auto-generate balanced genuine & impostor pairs from identities_dir/<person_id>/*."""
    by_person: Dict[str, List[Path]] = {}
    for sub in sorted(p for p in identities_dir.iterdir() if p.is_dir()):
        imgs = [p for p in sorted(sub.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        if imgs:
            by_person[sub.name] = imgs

    rng = random.Random(seed)
    genuine: List[VerificationPair] = []
    for imgs in by_person.values():
        if len(imgs) < 2:
            continue
        person_pairs = [(imgs[i], imgs[j]) for i in range(len(imgs)) for j in range(i + 1, len(imgs))]
        rng.shuffle(person_pairs)
        for pa, pb in person_pairs[:20]:
            genuine.append(VerificationPair(pa, pb, is_same=True))

    rng.shuffle(genuine)
    half = max_pairs // 2 if max_pairs > 0 else len(genuine)
    genuine = genuine[: max(half, 1)]

    persons = list(by_person.keys())
    impostors: List[VerificationPair] = []
    if len(persons) >= 2:
        target_imp = max(len(genuine), 1)
        attempts = 0
        seen = set()
        while len(impostors) < target_imp and attempts < target_imp * 15:
            attempts += 1
            p1, p2 = rng.sample(persons, 2)
            pa = rng.choice(by_person[p1])
            pb = rng.choice(by_person[p2])
            key = tuple(sorted((str(pa), str(pb))))
            if key not in seen:
                seen.add(key)
                impostors.append(VerificationPair(pa, pb, is_same=False))

    return genuine + impostors


def load_verification_pairs(
    pairs_dir: Path,
    pairs_file: Optional[Path] = None,
    max_pairs: int = 0,
    seed: int = 42,
) -> List[VerificationPair]:
    """Load pairs from explicit pairs_file, auto-discovered pairs.txt, or identity folders."""
    from_parent = False
    if pairs_file is None:
        for cand_name in ("xqlfw_pairs.txt", "pairs.txt", "pairs.csv"):
            cand = pairs_dir / cand_name
            if cand.exists():
                pairs_file = cand
                break
        if pairs_file is None:
            for cand_name in ("xqlfw_pairs.txt", "pairs.txt", "pairs.csv"):
                parent_cand = pairs_dir.parent / cand_name
                if parent_cand.exists():
                    pairs_file = parent_cand
                    from_parent = True
                    break

    pairs: List[VerificationPair] = []
    if pairs_file is not None and pairs_file.exists():
        # Handle nested root folder e.g. data/eval/xqlfw/xqlfw_aligned_112/<Person>,
        # ignoring hidden dot-folders and macOS zip metadata (__MACOSX).
        img_root = pairs_dir
        subdirs = (
            [d for d in pairs_dir.iterdir() if d.is_dir() and not d.name.startswith(".") and d.name != "__MACOSX"]
            if pairs_dir.exists()
            else []
        )
        if len(subdirs) == 1 and any(
            c.is_dir() and not c.name.startswith(".") and c.name != "__MACOSX" for c in subdirs[0].iterdir()
        ):
            img_root = subdirs[0]

        if pairs_file.suffix.lower() == ".csv":
            pairs = parse_pairs_csv(img_root, pairs_file)
        else:
            pairs = parse_lfw_pairs_txt(img_root, pairs_file)

    if not pairs and (pairs_file is None or from_parent):
        pairs = build_pairs_from_identity_folders(pairs_dir, max_pairs=max_pairs or 3000, seed=seed)

    if max_pairs > 0 and len(pairs) > max_pairs:
        rng = random.Random(seed)
        pos = [p for p in pairs if p.is_same]
        neg = [p for p in pairs if not p.is_same]
        rng.shuffle(pos)
        rng.shuffle(neg)
        half = max(1, max_pairs // 2) if (pos and neg and max_pairs >= 2) else (max_pairs // 2)
        pairs = pos[:half] + neg[: max_pairs - len(pos[:half])]
    return pairs


# ---------------------------------------------------------------------------
# Labeled folder (`good/`, `bad_blur/`, `eyeglasses_clear/`, `mask/`, ...) & CSV loader
# ---------------------------------------------------------------------------

_GOOD_EXACT = frozenset(
    {
        "good",
        "clean",
        "pass",
        "accept",
        "ok",
        "normal",
        "without_mask",
        "no_mask",
        "unmasked",
        "non_mask",
    }
)
_GOOD_PREFIXES = (
    "good_",
    "clean_",
    "pass_",
    "accept_",
    "ok_",
    "normal_",
    "without_",
    "no_mask",
    "no_blur",
    "no_occ",
    "clear_",
)
_BAD_GENERIC = frozenset({"bad", "reject", "fail", "ng", "invalid"})
_BAD_PREFIXES = ("bad_", "reject_", "fail_", "ng_", "invalid_")
_REASON_RULES: Sequence[Tuple[Tuple[str, ...], str, str]] = (
    (("sunglass", "occ_eye", "bad_eye", "eye_occ"), "occ_eye", "sunglasses"),
    (("with_mask", "mask", "occ_mouth", "bad_mouth", "mouth_occ", "scarf"), "occ_mouth", "mask"),
    (("blur", "defocus", "shake"), "blur", "bad_blur"),
    (("yinyang", "asymmetric", "side_light"), "yinyang", "bad_yinyang"),
    (("light", "dark", "overexp", "underexp", "illum"), "light", "bad_light"),
    (("pose", "yaw", "pitch", "profile"), "pose", "bad_pose"),
)


def _classify_segment(seg: str) -> Optional[Tuple[bool, str, str]]:
    s = seg.lower().strip()
    if not s:
        return None

    # 1. Plain clear eyeglasses (not sunglasses and not explicitly bad) should PASS
    if ("eyeglass" in s or "glasses" in s) and "sun" not in s and not s.startswith(_BAD_PREFIXES) and "bad" not in s:
        return True, "", "eyeglasses_clear"

    # 2. Explicit positive / negated folders (e.g. without_mask, no_mask, good_light) MUST win
    #    before substring reason rules (otherwise "mask" matches "without_mask", "light" matches "good_light").
    if s in _GOOD_EXACT or s.startswith(_GOOD_PREFIXES):
        return True, "", "good"

    # 3. Specific bad-quality reason rules
    for keys, reason, cat in _REASON_RULES:
        if any(k in s for k in keys):
            return False, reason, cat

    # 4. Generic bad folder names
    if s in _BAD_GENERIC or s.startswith(_BAD_PREFIXES):
        return False, "other", "bad_other"
    return None


def _classify_folder_name(rel_parts: Sequence[str]) -> Optional[Tuple[bool, str, str]]:
    """Classify relative folder path from leaf upward so specific subfolders override parent groupings."""
    for seg in reversed(rel_parts):
        parsed = _classify_segment(seg)
        if parsed is not None:
            return parsed
    return None


def load_labeled_folder(root_dir: Path) -> List[LabeledSample]:
    """Infer accept/reject & expected gate reason directly from intuitive subfolder names."""
    samples: List[LabeledSample] = []
    for img_path in collect_images(root_dir):
        rel = img_path.relative_to(root_dir)
        dir_parts = rel.parts[:-1]
        if not dir_parts:
            continue
        parsed = _classify_folder_name(dir_parts)
        if parsed is None:
            continue
        accept, reason, category = parsed
        samples.append(LabeledSample(path=img_path, accept=accept, reason=reason, category=category))
    return samples


def load_labeled_csv(csv_path: Path) -> List[LabeledSample]:
    """Load `path,accept[,reason[,category]]` CSV."""
    samples: List[LabeledSample] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 2:
                continue
            raw_p = row[0].strip()
            raw_acc = row[1].strip().lower()
            if raw_acc in ("accept", "label", "pass"):
                continue
            p = Path(raw_p) if Path(raw_p).is_absolute() else (csv_path.parent / raw_p)
            if not p.exists():
                p = Path.cwd() / raw_p
            if not p.exists():
                continue
            accept = raw_acc in ("1", "true", "yes", "ok", "pass")
            reason = row[2].strip().lower() if len(row) >= 3 else ""
            category = row[3].strip().lower() if len(row) >= 4 else (reason or ("good" if accept else "bad"))
            samples.append(LabeledSample(path=p, accept=accept, reason=reason, category=category))
    return samples
