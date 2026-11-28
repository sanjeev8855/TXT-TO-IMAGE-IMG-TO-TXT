"""
Visual Pipeline & Study Lab - Telemetry Extractor Engine
Non-invasive telemetry extraction, perceptual color transformations (RGB -> CIELAB),
clustering elbow analysis, spatial segmentation masks, deterministic prompt synthesis,
and CIEDE2000 palette fidelity comparisons.
"""

import io
import math
import base64
import warnings
from typing import Dict, Any, List, Tuple, Optional
from PIL import Image
import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning

from backend.image_to_text.color_extractor import (
    rgb_to_color_name,
    classify_color_group,
    CVColorExtractor,
)
from backend.study_lab.schemas import (
    ImageDimensions,
    ScatterPoint3D,
    ChannelDecomposition,
    PixelSampleConversion,
    CIELABTelemetry,
    ElbowPoint,
    ColorCentroid,
    ClusteringTelemetry,
    SpatialColorMask,
    SpatialMaskTelemetry,
    PromptAttributionSegment,
    DeterministicPrompt,
    TelemetryResponse,
    PaletteMatchEntry,
    FidelityCompareResponse,
)

# Standard D65 sRGB to XYZ Matrix
SRGB_TO_XYZ_MATRIX = [
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
]

def rgb_to_xyz(r: int, g: int, b: int) -> Tuple[float, float, float]:
    """Converts 8-bit sRGB values to CIE XYZ (D65 standard illuminant)."""
    rn = r / 255.0
    gn = g / 255.0
    bn = b / 255.0

    r_lin = ((rn + 0.055) / 1.055) ** 2.4 if rn > 0.04045 else rn / 12.92
    g_lin = ((gn + 0.055) / 1.055) ** 2.4 if gn > 0.04045 else gn / 12.92
    b_lin = ((bn + 0.055) / 1.055) ** 2.4 if bn > 0.04045 else bn / 12.92

    x = (r_lin * SRGB_TO_XYZ_MATRIX[0][0] + g_lin * SRGB_TO_XYZ_MATRIX[0][1] + b_lin * SRGB_TO_XYZ_MATRIX[0][2]) * 100.0
    y = (r_lin * SRGB_TO_XYZ_MATRIX[1][0] + g_lin * SRGB_TO_XYZ_MATRIX[1][1] + b_lin * SRGB_TO_XYZ_MATRIX[1][2]) * 100.0
    z = (r_lin * SRGB_TO_XYZ_MATRIX[2][0] + g_lin * SRGB_TO_XYZ_MATRIX[2][1] + b_lin * SRGB_TO_XYZ_MATRIX[2][2]) * 100.0
    return round(x, 4), round(y, 4), round(z, 4)

def xyz_to_lab(x: float, y: float, z: float) -> Tuple[float, float, float]:
    """Converts CIE XYZ to CIELAB (L*, a*, b*) under D65 illuminant."""
    xn, yn, zn = 95.047, 100.0, 108.883
    xr = x / xn
    yr = y / yn
    zr = z / zn

    fx = xr ** (1.0 / 3.0) if xr > 0.008856 else (7.787 * xr) + (16.0 / 116.0)
    fy = yr ** (1.0 / 3.0) if yr > 0.008856 else (7.787 * yr) + (16.0 / 116.0)
    fz = zr ** (1.0 / 3.0) if zr > 0.008856 else (7.787 * zr) + (16.0 / 116.0)

    L = (116.0 * fy) - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return round(L, 2), round(a, 2), round(b, 2)

def rgb_to_lab_fast(rgb_array: np.ndarray) -> np.ndarray:
    """Vectorized sRGB to CIELAB conversion on a numpy array of shape (N, 3)."""
    norm = np.clip(rgb_array.astype(np.float64) / 255.0, 0.0, 1.0)
    mask = norm > 0.04045
    linear = np.where(mask, ((norm + 0.055) / 1.055) ** 2.4, norm / 12.92)

    matrix = np.array(SRGB_TO_XYZ_MATRIX).T
    xyz = np.dot(linear, matrix) * 100.0

    d65 = np.array([95.047, 100.0, 108.883])
    xyz_norm = xyz / d65

    f_xyz = np.where(xyz_norm > 0.008856, xyz_norm ** (1.0 / 3.0), (7.787 * xyz_norm) + (16.0 / 116.0))
    L = (116.0 * f_xyz[:, 1]) - 16.0
    a = 500.0 * (f_xyz[:, 0] - f_xyz[:, 1])
    b = 200.0 * (f_xyz[:, 1] - f_xyz[:, 2])

    return np.column_stack([L, a, b])

def ciede2000(lab1: Tuple[float, float, float], lab2: Tuple[float, float, float]) -> float:
    """
    Computes exact CIEDE2000 (ΔE00) color difference between two CIELAB colors
    following the standard Sharma-Wu-Dhamraj formulation.
    """
    L1, a1, b1 = lab1
    L2, a2, b2 = lab2

    C1 = math.sqrt(a1**2 + b1**2)
    C2 = math.sqrt(a2**2 + b2**2)
    C_bar = (C1 + C2) / 2.0

    C_bar7 = C_bar ** 7
    G = 0.5 * (1.0 - math.sqrt(C_bar7 / (C_bar7 + 6103515625.0)))  # 25^7 = 6103515625

    a1_prime = (1.0 + G) * a1
    a2_prime = (1.0 + G) * a2

    C1_prime = math.sqrt(a1_prime**2 + b1**2)
    C2_prime = math.sqrt(a2_prime**2 + b2**2)

    h1_prime = math.degrees(math.atan2(b1, a1_prime)) % 360.0
    h2_prime = math.degrees(math.atan2(b2, a2_prime)) % 360.0

    delta_L_prime = L2 - L1
    delta_C_prime = C2_prime - C1_prime

    if C1_prime * C2_prime == 0.0:
        delta_h_prime = 0.0
    elif abs(h1_prime - h2_prime) <= 180.0:
        delta_h_prime = h2_prime - h1_prime
    elif h2_prime <= h1_prime:
        delta_h_prime = h2_prime - h1_prime + 360.0
    else:
        delta_h_prime = h2_prime - h1_prime - 360.0

    delta_H_prime = 2.0 * math.sqrt(C1_prime * C2_prime) * math.sin(math.radians(delta_h_prime / 2.0))

    L_bar_prime = (L1 + L2) / 2.0
    C_bar_prime = (C1_prime + C2_prime) / 2.0

    if C1_prime * C2_prime == 0.0:
        h_bar_prime = h1_prime + h2_prime
    elif abs(h1_prime - h2_prime) <= 180.0:
        h_bar_prime = (h1_prime + h2_prime) / 2.0
    elif h1_prime + h2_prime < 360.0:
        h_bar_prime = (h1_prime + h2_prime + 360.0) / 2.0
    else:
        h_bar_prime = (h1_prime + h2_prime - 360.0) / 2.0

    T = (
        1.0
        - 0.17 * math.cos(math.radians(h_bar_prime - 30.0))
        + 0.24 * math.cos(math.radians(2.0 * h_bar_prime))
        + 0.32 * math.cos(math.radians(3.0 * h_bar_prime + 6.0))
        - 0.20 * math.cos(math.radians(4.0 * h_bar_prime - 63.0))
    )

    L_bar_minus_50_sq = (L_bar_prime - 50.0) ** 2
    SL = 1.0 + ((0.015 * L_bar_minus_50_sq) / math.sqrt(20.0 + L_bar_minus_50_sq))
    SC = 1.0 + 0.045 * C_bar_prime
    SH = 1.0 + 0.015 * C_bar_prime * T

    delta_theta = 30.0 * math.exp(-(((h_bar_prime - 275.0) / 25.0) ** 2))
    C_bar_prime7 = C_bar_prime ** 7
    RC = 2.0 * math.sqrt(C_bar_prime7 / (C_bar_prime7 + 6103515625.0))
    RT = -RC * math.sin(math.radians(2.0 * delta_theta))

    dE = math.sqrt(
        (delta_L_prime / SL) ** 2
        + (delta_C_prime / SC) ** 2
        + (delta_H_prime / SH) ** 2
        + RT * (delta_C_prime / SC) * (delta_H_prime / SH)
    )
    return round(dE, 4)

def pil_to_base64_data_uri(img: Image.Image) -> str:
    """Encodes a PIL Image to a PNG base64 Data URI."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64_str = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64_str}"

class StudyLabTelemetryExtractor:
    """
    Non-destructive telemetry extraction and analytical calculation engine for the Study Lab.
    """

    def extract_channel_decomposition(self, pil_image: Image.Image) -> ChannelDecomposition:
        """Stage 1: Image dimensions, R/G/B channel previews, and 3D RGB scatter sample."""
        width, height = pil_image.size
        gcd_val = math.gcd(width, height)
        aspect_ratio = f"{width // gcd_val}:{height // gcd_val}" if gcd_val > 0 else f"{width}:{height}"
        total_pixels = width * height

        # Create monochrome preview channels
        # Downsample for fast web transmission (max 256px wide/high)
        preview_size = (256, int(round(256 * (height / width)))) if width >= height else (int(round(256 * (width / height))), 256)
        preview_img = pil_image.resize(preview_size, Image.Resampling.LANCZOS).convert("RGB")
        np_preview = np.array(preview_img)

        # Red monochrome
        red_np = np.zeros_like(np_preview)
        red_np[:, :, 0] = np_preview[:, :, 0]
        red_img = Image.fromarray(red_np)

        # Green monochrome
        green_np = np.zeros_like(np_preview)
        green_np[:, :, 1] = np_preview[:, :, 1]
        green_img = Image.fromarray(green_np)

        # Blue monochrome
        blue_np = np.zeros_like(np_preview)
        blue_np[:, :, 2] = np_preview[:, :, 2]
        blue_img = Image.fromarray(blue_np)

        # 1000-point 3D RGB stratified scatter sample
        pixels_flat = np.array(pil_image.resize((64, 64), Image.Resampling.BOX).convert("RGB")).reshape(-1, 3)
        sample_indices = np.linspace(0, len(pixels_flat) - 1, min(1000, len(pixels_flat)), dtype=int)
        sampled_pixels = pixels_flat[sample_indices]

        scatter_points = [
            ScatterPoint3D(r=int(p[0]), g=int(p[1]), b=int(p[2]), weight=1.0)
            for p in sampled_pixels
        ]

        dimensions = ImageDimensions(
            width=width,
            height=height,
            aspect_ratio=aspect_ratio,
            total_pixels=total_pixels,
            bit_depth=24,
            color_mode="RGB",
        )

        return ChannelDecomposition(
            dimensions=dimensions,
            red_channel_b64=pil_to_base64_data_uri(red_img),
            green_channel_b64=pil_to_base64_data_uri(green_img),
            blue_channel_b64=pil_to_base64_data_uri(blue_img),
            scatter_points_3d=scatter_points,
        )

    def extract_cielab_telemetry(self, pil_image: Image.Image) -> CIELABTelemetry:
        """Stage 2: Perceptual Color Space Transformation (sRGB -> CIELAB D65)."""
        # Downsample to 128x128 for instantaneous vectorized conversion
        img_small = pil_image.resize((128, 128), Image.Resampling.BILINEAR).convert("RGB")
        rgb_flat = np.array(img_small).reshape(-1, 3)

        lab_values = rgb_to_lab_fast(rgb_flat)
        L = lab_values[:, 0]
        a = lab_values[:, 1]
        b = lab_values[:, 2]

        l_hist, l_bins = np.histogram(L, bins=64, range=(0.0, 100.0), density=True)
        a_hist, a_bins = np.histogram(a, bins=64, range=(-128.0, 127.0), density=True)
        b_hist, b_bins = np.histogram(b, bins=64, range=(-128.0, 127.0), density=True)

        equations = {
            "sRGB_to_XYZ": "sRGB_linear = ((c + 0.055)/1.055)^2.4 if c > 0.04045 else c/12.92; [X, Y, Z]^T = M_D65 * [R_lin, G_lin, B_lin]^T",
            "XYZ_to_CIELAB": "L* = 116 * f(Y/Yn) - 16; a* = 500 * [f(X/Xn) - f(Y/Yn)]; b* = 200 * [f(Y/Yn) - f(Z/Zn)] where f(t) = t^(1/3) if t > 0.008856 else 7.787*t + 16/116",
            "D65_White_Point": "Xn = 95.047, Yn = 100.000, Zn = 108.883",
        }

        # 6 Sample pixel conversions from representative points
        sample_indices = np.linspace(0, len(rgb_flat) - 1, 6, dtype=int)
        sample_conversions: List[PixelSampleConversion] = []
        for idx in sample_indices:
            r, g, bl = int(rgb_flat[idx][0]), int(rgb_flat[idx][1]), int(rgb_flat[idx][2])
            x, y, z = rgb_to_xyz(r, g, bl)
            l_val, a_val, b_val = xyz_to_lab(x, y, z)
            hex_code = f"#{r:02X}{g:02X}{bl:02X}"
            sample_conversions.append(
                PixelSampleConversion(
                    rgb=[r, g, bl],
                    xyz=[x, y, z],
                    cielab=[l_val, a_val, b_val],
                    hex=hex_code,
                )
            )

        return CIELABTelemetry(
            l_hist=(l_hist * 100.0).round(4).tolist(),
            a_hist=(a_hist * 100.0).round(4).tolist(),
            b_hist=(b_hist * 100.0).round(4).tolist(),
            l_bins=l_bins.round(2).tolist(),
            a_bins=a_bins.round(2).tolist(),
            b_bins=b_bins.round(2).tolist(),
            conversion_matrix_rgb_to_xyz=SRGB_TO_XYZ_MATRIX,
            equations=equations,
            sample_pixel_conversions=sample_conversions,
        )

    def extract_clustering_telemetry(self, pil_image: Image.Image, n_clusters: int = 8) -> ClusteringTelemetry:
        """Stage 3: Clustering inertia elbow curve and centroid coordinates."""
        img_resized = pil_image.resize((150, 150), Image.Resampling.LANCZOS).convert("RGB")
        pixels_flat = np.array(img_resized, dtype=np.float32).reshape(-1, 3)

        # 1. Elbow curve for k in [2, 10] using 3000 sampled pixels for lightning speed
        subsample_idx = np.random.RandomState(42).choice(len(pixels_flat), min(3000, len(pixels_flat)), replace=False)
        sub_pixels = pixels_flat[subsample_idx]

        elbow_curve: List[ElbowPoint] = []
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            for k in range(2, 11):
                km = KMeans(n_clusters=k, random_state=42, n_init=3, max_iter=80)
                km.fit(sub_pixels)
                elbow_curve.append(ElbowPoint(k=k, inertia=round(float(km.inertia_), 2)))

        # 2. Main clustering with requested n_clusters
        cv_extractor = CVColorExtractor(n_colors=n_clusters)
        palette_data = cv_extractor.extract_palette(pil_image)

        centroids: List[ColorCentroid] = []
        for color in palette_data.get("dominant_colors", []):
            r, g, b = color["rgb"]
            x, y, z = rgb_to_xyz(r, g, b)
            l_val, a_val, b_val = xyz_to_lab(x, y, z)
            centroids.append(
                ColorCentroid(
                    hex=color["hex"],
                    rgb=[r, g, b],
                    cielab=[l_val, a_val, b_val],
                    percentage=color["percentage"],
                    name=color["name"],
                    group=color["group"],
                )
            )

        return ClusteringTelemetry(
            elbow_curve=elbow_curve,
            centroids=centroids,
            total_clusters=len(centroids),
        )

    def extract_spatial_masks(
        self, pil_image: Image.Image, centroids: List[ColorCentroid]
    ) -> SpatialMaskTelemetry:
        """Stage 4: Spatial & Saliency Heatmap Explorer (Luminance, Edge Gradient, Per-Color Masks)."""
        # Resize to 256x256 for crisp and responsive mask rendering
        target_size = (256, 256)
        img_resized = pil_image.resize(target_size, Image.Resampling.LANCZOS).convert("RGB")
        np_img = np.array(img_resized)

        # 1. Luminance intensity map (grayscale ITU-R BT.601)
        gray = (0.2989 * np_img[:, :, 0] + 0.5870 * np_img[:, :, 1] + 0.1140 * np_img[:, :, 2]).astype(np.uint8)
        luminance_img = Image.fromarray(gray, mode="L")

        # 2. Edge / Gradient contrast density (Sobel magnitude)
        if cv2 is not None:
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            magnitude = np.hypot(sobelx, sobely)
            if magnitude.max() > 0:
                magnitude = (magnitude / magnitude.max()) * 255.0
            edge_np = np.clip(magnitude, 0, 255).astype(np.uint8)
        else:
            # Simple fallback finite difference edge filter
            gy, gx = np.gradient(gray.astype(float))
            edge_np = np.clip(np.hypot(gx, gy), 0, 255).astype(np.uint8)

        edge_img = Image.fromarray(edge_np, mode="L")

        # 3. Per-color spatial masks & overlays
        pixels_flat = np_img.reshape(-1, 3).astype(np.float32)
        centroid_rgb = np.array([c.rgb for c in centroids], dtype=np.float32)

        # Assign each pixel to its closest centroid in RGB space
        # shape: (N, K)
        dists = np.linalg.norm(pixels_flat[:, np.newaxis, :] - centroid_rgb[np.newaxis, :, :], axis=2)
        closest_indices = np.argmin(dists, axis=1).reshape(target_size[1], target_size[0])

        spatial_color_masks: List[SpatialColorMask] = []
        for i, c in enumerate(centroids):
            # Binary mask: 255 where pixel belongs to this color cluster, 0 elsewhere
            binary_mask = (closest_indices == i).astype(np.uint8) * 255
            mask_img = Image.fromarray(binary_mask, mode="L")

            # High-visibility composite overlay: Darken background, tint cluster region with centroid color
            overlay_np = (np_img * 0.25).astype(np.uint8)
            highlight_color = np.array(c.rgb, dtype=np.uint8)
            mask_bool = closest_indices == i
            overlay_np[mask_bool] = (np_img[mask_bool] * 0.4 + highlight_color * 0.6).astype(np.uint8)
            overlay_img = Image.fromarray(overlay_np, mode="RGB")

            spatial_color_masks.append(
                SpatialColorMask(
                    hex=c.hex,
                    name=c.name,
                    percentage=c.percentage,
                    mask_b64=pil_to_base64_data_uri(mask_img),
                    overlay_b64=pil_to_base64_data_uri(overlay_img),
                )
            )

        return SpatialMaskTelemetry(
            luminance_map_b64=pil_to_base64_data_uri(luminance_img),
            edge_gradient_b64=pil_to_base64_data_uri(edge_img),
            spatial_color_masks=spatial_color_masks,
        )

    def build_deterministic_prompt(
        self,
        dimensions: ImageDimensions,
        cielab: CIELABTelemetry,
        clustering: ClusteringTelemetry,
    ) -> DeterministicPrompt:
        """Deterministically assembles an image reconstruction prompt tagged by pipeline stage."""
        centroids = clustering.centroids
        primary = centroids[0] if centroids else None
        secondary = centroids[1] if len(centroids) > 1 else None

        primary_desc = f"{primary.name} ({primary.percentage}%)" if primary else "balanced tones"
        secondary_desc = f"{secondary.name} ({secondary.percentage}%)" if secondary else "subtle accents"

        # Stage 1: Channel decomposition & aspect ratio
        stage1_text = (
            f"A masterwork visual composition rendered in {dimensions.aspect_ratio} aspect ratio, "
            f"structured around {primary_desc} with prominent {secondary_desc}"
        )

        # Stage 2: CIELAB perceptual lighting & tonal contrast
        l_arr = np.array(cielab.l_hist)
        peak_idx = int(np.argmax(l_arr))
        peak_l = cielab.l_bins[min(peak_idx, len(cielab.l_bins) - 1)]
        stage2_text = (
            f"perceptual illumination calibrated at peak lightness L*={peak_l:.1f}, "
            f"natural D65 chromatic balance across a* and b* axes, rich shadow-to-highlight gradation"
        )

        # Stage 3: Clustering & Color Harmony
        warm_count = sum(1 for c in centroids if c.group == "Warm")
        cool_count = sum(1 for c in centroids if c.group == "Cool")
        harmony = "Warm chromatic energy" if warm_count > cool_count else "Cool atmospheric harmony" if cool_count > warm_count else "Balanced neutral color harmony"
        hex_tokens = ", ".join([c.hex for c in centroids[:4]])
        stage3_text = (
            f"{harmony} featuring chromatic palette anchors ({hex_tokens}), "
            f"exhibiting optimal perceptual distribution across dominant centroids"
        )

        # Stage 4: Spatial & Edge Definition
        stage4_text = (
            f"crisp high-frequency edge gradients, distinct spatial saliency, "
            f"photorealistic optical depth, ultra-detailed textures, 8k resolution studio quality"
        )

        segments = [
            PromptAttributionSegment(
                stage_id="stage-1",
                stage_label="Stage 1: Channel Ingestion",
                badge_color="#38bdf8",
                content=stage1_text,
            ),
            PromptAttributionSegment(
                stage_id="stage-2",
                stage_label="Stage 2: CIELAB Space",
                badge_color="#a855f7",
                content=stage2_text,
            ),
            PromptAttributionSegment(
                stage_id="stage-3",
                stage_label="Stage 3: Cluster Math",
                badge_color="#22c55e",
                content=stage3_text,
            ),
            PromptAttributionSegment(
                stage_id="stage-4",
                stage_label="Stage 4: Spatial Masking",
                badge_color="#f59e0b",
                content=stage4_text,
            ),
        ]

        full_prompt = f"{stage1_text}, {stage2_text}, {stage3_text}, {stage4_text}."

        return DeterministicPrompt(
            full_prompt=full_prompt,
            segments=segments,
        )

    def extract_full_telemetry(self, pil_image: Image.Image, filename: str, n_clusters: int = 8) -> TelemetryResponse:
        """Executes all 4 pipeline stages and synthesizes the deterministic prompt."""
        channel_decomp = self.extract_channel_decomposition(pil_image)
        cielab_telemetry = self.extract_cielab_telemetry(pil_image)
        clustering_telemetry = self.extract_clustering_telemetry(pil_image, n_clusters=n_clusters)
        spatial_masks = self.extract_spatial_masks(pil_image, clustering_telemetry.centroids)
        deterministic_prompt = self.build_deterministic_prompt(
            channel_decomp.dimensions, cielab_telemetry, clustering_telemetry
        )

        return TelemetryResponse(
            filename=filename,
            channel_decomposition=channel_decomp,
            cielab_telemetry=cielab_telemetry,
            clustering_telemetry=clustering_telemetry,
            spatial_masks=spatial_masks,
            deterministic_prompt=deterministic_prompt,
        )

    def compare_fidelity(
        self,
        orig_image: Image.Image,
        gen_image: Image.Image,
        orig_filename: str,
        gen_filename: str,
        n_clusters: int = 8,
    ) -> FidelityCompareResponse:
        """
        Computes CIEDE2000 (ΔE00) ratio-weighted palette drift and 0-100% Fidelity score
        between original and reconstructed images using optimal transport matching.
        """
        orig_clustering = self.extract_clustering_telemetry(orig_image, n_clusters=n_clusters)
        gen_clustering = self.extract_clustering_telemetry(gen_image, n_clusters=n_clusters)

        orig_centroids = orig_clustering.centroids
        gen_centroids = gen_clustering.centroids

        # Ratio-weighted optimal matching
        weighted_drift = 0.0
        matches: List[PaletteMatchEntry] = []

        for orig_c in orig_centroids:
            best_gen = None
            best_de = float("inf")
            for gen_c in gen_centroids:
                de = ciede2000(tuple(orig_c.cielab), tuple(gen_c.cielab))
                if de < best_de:
                    best_de = de
                    best_gen = gen_c

            weight_fraction = orig_c.percentage / 100.0
            weighted_drift += weight_fraction * best_de
            matches.append(
                PaletteMatchEntry(
                    orig_hex=orig_c.hex,
                    gen_hex=best_gen.hex if best_gen else "#000000",
                    delta_e=round(best_de, 2),
                    weight=orig_c.percentage,
                )
            )

        # 0-100% Fidelity Gauge: max(0, 100 * (1 - drift / 50))
        fidelity_score = max(0.0, min(100.0, round(100.0 * (1.0 - (weighted_drift / 50.0)), 2)))

        if weighted_drift < 3.0:
            interpretation = "Exceptional Chromatic Alignment: Palette is perceptually near-identical (ΔE00 < 3.0)."
        elif weighted_drift < 6.0:
            interpretation = "High Fidelity Match: Minor perceptual nuance, overall tonal harmony strongly preserved."
        elif weighted_drift < 12.0:
            interpretation = "Moderate Fidelity: Detectable color drift in secondary or accent tones."
        else:
            interpretation = "Noticeable Palette Drift: Significant chromatic shift between original and generated images."

        return FidelityCompareResponse(
            original_filename=orig_filename,
            generated_filename=gen_filename,
            delta_e00_drift=round(weighted_drift, 2),
            fidelity_percentage=fidelity_score,
            original_palette=orig_centroids,
            generated_palette=gen_centroids,
            palette_matches=matches,
            interpretation=interpretation,
        )

study_lab_extractor = StudyLabTelemetryExtractor()
