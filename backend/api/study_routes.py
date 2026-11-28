"""
Study Lab API Routes
Provides non-invasive endpoints for:
1. /api/study-lab/telemetry - Channel decomposition, CIELAB metrics, clustering elbow curve, spatial masks, deterministic prompt
2. /api/study-lab/fidelity-compare - CIEDE2000 ΔE00 ratio-weighted palette drift and 0-100% Fidelity Gauge
"""

import os
from pathlib import Path
from fastapi import APIRouter, HTTPException
from PIL import Image

from backend.config import config
from backend.study_lab.schemas import (
    TelemetryRequest,
    TelemetryResponse,
    FidelityCompareRequest,
    FidelityCompareResponse,
)
from backend.study_lab.telemetry_extractor import study_lab_extractor

router = APIRouter(prefix="/api/study-lab", tags=["Visual Pipeline & Study Lab"])

def _resolve_image_path(filename: str) -> Path:
    """Safely locates an image across uploads, generated, and mirror folders."""
    import shutil
    clean_name = Path(filename).name

    # 1. Check primary directories
    for p in [config.uploads_dir / clean_name, config.generated_dir / clean_name, config.output_dir / clean_name]:
        if p.exists() and p.is_file():
            return p

    # 2. Check mirror and root folders
    home = Path(os.path.expanduser("~"))
    search_dirs = [
        config.base_dir / "outputs" / "uploads",
        config.base_dir / "outputs" / "generated",
        home / "Desktop" / "IMAGE TO TEXT CONVTER" / "outputs" / "uploads",
        home / "Desktop" / "IMAGE TO TEXT CONVTER" / "outputs" / "generated",
        home / "OneDrive" / "Desktop" / "IMAGE TO TEXT CONVTER" / "outputs" / "uploads",
        home / "OneDrive" / "Desktop" / "IMAGE TO TEXT CONVTER" / "outputs" / "generated",
        Path("C:/Hod mam project/outputs/uploads"),
        Path("C:/Hod mam project/outputs/generated"),
    ]
    for d in search_dirs:
        candidate = d / clean_name
        if candidate.exists() and candidate.is_file():
            target = config.uploads_dir / clean_name
            try:
                shutil.copy2(candidate, target)
                return target
            except Exception:
                return candidate

    raise HTTPException(status_code=404, detail=f"Image file '{clean_name}' not found on server.")

@router.post("/telemetry", response_model=TelemetryResponse)
async def get_study_lab_telemetry(req: TelemetryRequest):
    """
    Taps into the visual pipeline to extract detailed mathematical telemetry,
    monochrome channel previews, 3D RGB scatter data, CIELAB distributions,
    clustering elbow curve, spatial masks, and deterministic prompt segments.
    """
    path = _resolve_image_path(req.filename)
    try:
        with Image.open(path) as img:
            pil_img = img.convert("RGB")
            return study_lab_extractor.extract_full_telemetry(
                pil_img, filename=req.filename, n_clusters=req.n_clusters or 8
            )
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to extract Study Lab telemetry: {str(e)}"
        )

@router.post("/fidelity-compare", response_model=FidelityCompareResponse)
async def compare_study_lab_fidelity(req: FidelityCompareRequest):
    """
    Compares the original image with a reconstructed/generated image,
    calculating CIEDE2000 (ΔE00) ratio-weighted drift, optimal cluster pairings,
    and a 0-100% Fidelity Gauge score.
    """
    orig_path = _resolve_image_path(req.original_filename)
    gen_path = _resolve_image_path(req.generated_filename)

    try:
        with Image.open(orig_path) as orig_img, Image.open(gen_path) as gen_img:
            orig_pil = orig_img.convert("RGB")
            gen_pil = gen_img.convert("RGB")
            return study_lab_extractor.compare_fidelity(
                orig_pil,
                gen_pil,
                orig_filename=req.original_filename,
                gen_filename=req.generated_filename,
            )
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to compute palette fidelity comparison: {str(e)}"
        )
