# Project Safety, Additive Architecture, and Verification Rules

## 1. Protect Existing Functionality
- **Non-Destructive Guarantee:** Never rewrite, delete, or alter working pipelines, existing image uploads, VLM feature extraction, vector RAG retrieval, prompt construction, diffusion generators, forensic detection, heatmaps, or deployment configurations unless explicitly instructed to fix a specific bug in them.
- **Visual & Interactive Mechanics:** Preserve the 3D WebGL Earth globe, deep oceanic blue palette, 360° mouse drag, shooting star / starlight effects, galaxy authentication screens, and neon parchment loading animations.

## 2. Additive Architecture Only
- **Isolated Modules:** Build all new features as isolated, modular components, hooks, or read-only telemetry wrappers (e.g., `backend/study_lab/`, `frontend/study_lab.js`, `frontend/study_lab.css`).
- **Backward-Compatible Contracts:** Never break or alter existing API schemas, return keys, or route paths. New endpoints must reside under dedicated route prefixes (e.g., `/api/study-lab/*`).
- **Graceful Fallbacks:** If optional packages or heavy computation modules fail, always provide safe fallbacks so core studio workflows remain operational.

## 3. Plan Before Editing
- Always generate a structured Implementation Plan artifact detailing new files versus minimal touchpoints in existing files.
- Wait for user confirmation and approval before modifying working application files.

## 4. Post-Build Browser Verification Checklist
After any UI or pipeline change, start the local server and verify:
1. **Server Health:** Verify server responds with `HTTP 200` on `http://127.0.0.1:8000/`.
2. **Core Ingestion & Analysis:** Upload a test image in Image-to-Text; verify VLM extraction, color ratios, and neon parchment scroll loader execute cleanly with zero console/network errors.
3. **Telemetry & Visual Lab:**
   - Verify all 4 telemetry stages render with non-zero dimensions:
     - Stage 1: R/G/B monochrome channels and interactive 3D RGB scatter plot (rotatable with mouse).
     - Stage 2: $L^*, a^*, b^*$ perceptual histograms and "Under the Hood Math & Matrices" collapsible drawer.
     - Stage 3: KMeans inertia / elbow curve and centroid coordinate tables.
     - Stage 4: Luminance map, edge gradient contrast map, and clickable per-color spatial masks.
4. **Reconstruction & Fidelity Gauge:**
   - Verify deterministic prompt synthesis populates stage-attributed badges.
   - Trigger image reconstruction and confirm the Before/After split slider functions smoothly.
   - Confirm CIEDE2000 ($\Delta E_{00}$) Earth Mover's Distance palette drift score and 0–100% Fidelity Gauge calculate accurately.
5. **Study Notes & Multi-Page PDF Export:**
   - Enter test observations in the per-stage study notebook.
   - Click "Export Full Report (PDF)" and verify a clean, multi-page, non-clipped PDF document downloads with snapshots, tables, and notes.
6. **Mirror Synchronization:**
   - Copy all updated files to mirror workspace `C:\Hod mam project` and verify clean git status across both repos.
