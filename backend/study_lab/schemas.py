from pydantic import BaseModel, Field
from typing import Dict, Any, List, Optional

class TelemetryRequest(BaseModel):
    filename: str
    n_clusters: Optional[int] = 8

class ImageDimensions(BaseModel):
    width: int
    height: int
    aspect_ratio: str
    total_pixels: int
    bit_depth: int
    color_mode: str

class ScatterPoint3D(BaseModel):
    r: int
    g: int
    b: int
    weight: float

class ChannelDecomposition(BaseModel):
    dimensions: ImageDimensions
    red_channel_b64: str
    green_channel_b64: str
    blue_channel_b64: str
    scatter_points_3d: List[ScatterPoint3D]

class PixelSampleConversion(BaseModel):
    rgb: List[int]
    xyz: List[float]
    cielab: List[float]
    hex: str

class CIELABTelemetry(BaseModel):
    l_hist: List[float]
    a_hist: List[float]
    b_hist: List[float]
    l_bins: List[float]
    a_bins: List[float]
    b_bins: List[float]
    conversion_matrix_rgb_to_xyz: List[List[float]]
    equations: Dict[str, str]
    sample_pixel_conversions: List[PixelSampleConversion]

class ElbowPoint(BaseModel):
    k: int
    inertia: float

class ColorCentroid(BaseModel):
    hex: str
    rgb: List[int]
    cielab: List[float]
    percentage: float
    name: str
    group: str

class ClusteringTelemetry(BaseModel):
    elbow_curve: List[ElbowPoint]
    centroids: List[ColorCentroid]
    total_clusters: int

class SpatialColorMask(BaseModel):
    hex: str
    name: str
    percentage: float
    mask_b64: str
    overlay_b64: str

class SpatialMaskTelemetry(BaseModel):
    luminance_map_b64: str
    edge_gradient_b64: str
    spatial_color_masks: List[SpatialColorMask]

class PromptAttributionSegment(BaseModel):
    stage_id: str
    stage_label: str
    badge_color: str
    content: str

class DeterministicPrompt(BaseModel):
    full_prompt: str
    segments: List[PromptAttributionSegment]

class TelemetryResponse(BaseModel):
    filename: str
    channel_decomposition: ChannelDecomposition
    cielab_telemetry: CIELABTelemetry
    clustering_telemetry: ClusteringTelemetry
    spatial_masks: SpatialMaskTelemetry
    deterministic_prompt: DeterministicPrompt

class FidelityCompareRequest(BaseModel):
    original_filename: str
    generated_filename: str

class PaletteMatchEntry(BaseModel):
    orig_hex: str
    gen_hex: str
    delta_e: float
    weight: float

class FidelityCompareResponse(BaseModel):
    original_filename: str
    generated_filename: str
    delta_e00_drift: float
    fidelity_percentage: float
    original_palette: List[ColorCentroid]
    generated_palette: List[ColorCentroid]
    palette_matches: List[PaletteMatchEntry]
    interpretation: str
