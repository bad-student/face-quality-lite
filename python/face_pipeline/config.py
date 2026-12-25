"""Configuration schema and YAML/JSON loader for FacePipeline."""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class ModelPathsConfig:
    yunet: str = "weights/yunet_320x320.onnx"
    blurlight: str = "weights/blurlight_112x112.onnx"
    arcface: Optional[str] = "weights/w600k_mbf.onnx"
    providers: List[str] = field(default_factory=lambda: ["CPUExecutionProvider"])


@dataclass
class DetectConfig:
    input_size: Tuple[int, int] = (320, 320)
    min_score: float = 0.50         # Below -> NO_FACE
    high_score: float = 0.72        # [min_score, high_score) enters Stage 2 for clear diagnostics
    nms_threshold: float = 0.40
    enable_auto_rotate: bool = False
    small_face_refine_px: float = 64.0
    small_face_expand: float = 1.8
    main_face_area_ratio: float = 3.0  # Largest/second >= ratio -> ignore background passersby
    min_face_width: float = 80.0
    min_face_height: float = 80.0


@dataclass
class GeometryConfig:
    max_roll: float = 25.0
    max_yaw: float = 20.0
    max_pitch: float = 20.0
    # Frontal h_upper/h_lower zero-point calibrated for YuNet (WIDER FACE 5-pt)
    pitch_zero_ratio: float = 1.42
    # Inner safe box inside 112x112 checked via inverse Umeyama matrix
    safe_box: Tuple[float, float, float, float] = (8.0, 8.0, 104.0, 106.0)


@dataclass
class QualityConfig:
    max_blur: float = 0.35
    min_light: float = 0.20
    max_light: float = 0.84
    max_occ_eye: float = 0.50
    max_occ_mouth: float = 0.50
    max_yinyang: float = 0.16
    yinyang_eps: float = 20.0
    use_skin_mask: bool = True
    min_skin_ratio: float = 0.35
    blurlight_apply_sigmoid: bool = True


@dataclass
class FeatureConfig:
    min_feature_norm: float = 0.0   # Calibrate on actual Stage 3 model; 0.0 disables norm gate


@dataclass
class PipelineConfig:
    models: ModelPathsConfig = field(default_factory=ModelPathsConfig)
    detect: DetectConfig = field(default_factory=DetectConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    feature: FeatureConfig = field(default_factory=FeatureConfig)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "PipelineConfig":
        valid_sections = {"models", "detect", "geometry", "quality", "feature"}
        for sec in raw:
            if sec not in valid_sections:
                warnings.warn(f"Unknown config section ignored: '{sec}'", UserWarning, stacklevel=2)

        def _build(dc_cls: type, section_name: str, data: Optional[Dict[str, Any]]) -> Any:
            if not data:
                return dc_cls()
            valid_names = {f.name for f in fields(dc_cls)}
            kwargs = {}
            for k, v in data.items():
                if k not in valid_names:
                    warnings.warn(
                        f"Unknown config key ignored: '{section_name}.{k}'",
                        UserWarning,
                        stacklevel=3,
                    )
                    continue
                if k in ("input_size", "safe_box") and isinstance(v, list):
                    v = tuple(v)
                kwargs[k] = v
            return dc_cls(**kwargs)

        return cls(
            models=_build(ModelPathsConfig, "models", raw.get("models")),
            detect=_build(DetectConfig, "detect", raw.get("detect")),
            geometry=_build(GeometryConfig, "geometry", raw.get("geometry")),
            quality=_build(QualityConfig, "quality", raw.get("quality")),
            feature=_build(FeatureConfig, "feature", raw.get("feature")),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> "PipelineConfig":
        p = Path(path).resolve()
        text = p.read_text(encoding="utf-8")
        if p.suffix.lower() == ".json":
            data = json.loads(text)
        else:
            try:
                import yaml  # type: ignore

                data = yaml.safe_load(text) or {}
            except ImportError:
                data = _parse_simple_yaml(text)

        cfg = cls.from_dict(data)
        cfg.models.yunet = _resolve_model_path(cfg.models.yunet, p) or cfg.models.yunet
        cfg.models.blurlight = _resolve_model_path(cfg.models.blurlight, p) or cfg.models.blurlight
        cfg.models.arcface = _resolve_model_path(cfg.models.arcface, p)
        return cfg


def _resolve_model_path(raw_path: Optional[str], config_file: Path) -> Optional[str]:
    """Resolve relative model paths against CWD, config dir, or config parent (repo root)."""
    if not raw_path:
        return raw_path
    p = Path(raw_path)
    if p.is_absolute() or p.exists():
        return raw_path
    for base in (config_file.parent, config_file.parent.parent):
        candidate = base / p
        if candidate.exists():
            return str(candidate)
    return raw_path


def _parse_scalar(val: str) -> Any:
    s = val.strip()
    if s in ("null", "Null", "NULL", "~", ""):
        return None
    if s in ("true", "True", "TRUE"):
        return True
    if s in ("false", "False", "FALSE"):
        return False
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(item) for item in inner.split(",")]
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s


def _parse_simple_yaml(text: str) -> Dict[str, Any]:
    """Minimal zero-dependency parser for 2-level YAML config files."""
    root: Dict[str, Any] = {}
    current_section: Optional[str] = None
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if ":" not in stripped:
            continue
        key, val = stripped.split(":", 1)
        key = key.strip()
        val = val.strip()
        if indent == 0:
            if val == "":
                root[key] = {}
                current_section = key
            else:
                root[key] = _parse_scalar(val)
                current_section = None
        elif current_section is not None:
            root[current_section][key] = _parse_scalar(val)
    return root
