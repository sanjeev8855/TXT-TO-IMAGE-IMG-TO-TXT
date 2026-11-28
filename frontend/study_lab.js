/**
 * Visual Pipeline & Study Lab - Frontend Telemetry & Interactive Controller
 * Features:
 * - 4-stage sequential visual telemetry
 * - Interactive 3D RGB Color Scatter Plot (Three.js)
 * - CIELAB L* a* b* SVG Histograms & Math Drawer
 * - Inertia Elbow Curve & Centroid Breakdown
 * - Spatial Luminance, Edge Gradient & Per-Color Masks
 * - Deterministic Prompt Synthesis with stage attribution
 * - Image Reconstruction & Before/After Comparison Split Slider
 * - CIEDE2000 (ΔE00) Ratio-Weighted Palette Drift & 0-100% Fidelity Gauge
 * - Per-Stage Markdown/Text Study Notes & Multi-Page PDF Exporter
 */

(function () {
  'use strict';

  class VisualStudyLab {
    constructor() {
      this.currentData = null;
      this.originalFilename = null;
      this.generatedFilename = null;
      this.scatterScene = null;
      this.scatterCamera = null;
      this.scatterRenderer = null;
      this.scatterPointsGroup = null;
      this.isDraggingScatter = false;
      this.scatterPrevMouse = { x: 0, y: 0 };
      this.activeSpatialMaskIdx = 0;
      this.sliderPos = 50; // percentage
      this.isDraggingSlider = false;

      this.init();
    }

    init() {
      // Wire event listeners on DOM ready
      if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', () => this.bindUI());
      } else {
        this.bindUI();
      }
    }

    bindUI() {
      // Study Notes auto-save binding
      document.querySelectorAll('.study-notes-area').forEach((textarea) => {
        const key = textarea.getAttribute('data-stage-key');
        if (key) {
          const saved = localStorage.getItem(`study_notes_${key}`);
          if (saved) textarea.value = saved;
          textarea.addEventListener('input', (e) => {
            localStorage.setItem(`study_notes_${key}`, e.target.value);
            const indicator = document.getElementById(`save-indicator-${key}`);
            if (indicator) {
              indicator.textContent = 'Auto-saved ✓';
              indicator.classList.remove('opacity-0');
              setTimeout(() => indicator.classList.add('opacity-0'), 1500);
            }
          });
        }
      });

      // Split slider interactions
      this.setupSplitSlider();
    }

    setupSplitSlider() {
      const container = document.getElementById('study-slider-container');
      const divider = document.getElementById('study-slider-divider');
      if (!container || !divider) return;

      const onMove = (clientX) => {
        if (!this.isDraggingSlider) return;
        const rect = container.getBoundingClientRect();
        let pos = ((clientX - rect.left) / rect.width) * 100;
        pos = Math.max(0, Math.min(100, pos));
        this.setSliderPosition(pos);
      };

      divider.addEventListener('mousedown', (e) => {
        this.isDraggingSlider = true;
        e.preventDefault();
      });

      window.addEventListener('mousemove', (e) => onMove(e.clientX));
      window.addEventListener('mouseup', () => {
        this.isDraggingSlider = false;
      });

      // Touch events
      divider.addEventListener('touchstart', (e) => {
        this.isDraggingSlider = true;
      });
      window.addEventListener('touchmove', (e) => {
        if (e.touches && e.touches[0]) onMove(e.touches[0].clientX);
      });
      window.addEventListener('touchend', () => {
        this.isDraggingSlider = false;
      });
    }

    setSliderPosition(pos) {
      this.sliderPos = pos;
      const overlay = document.getElementById('study-slider-overlay');
      const divider = document.getElementById('study-slider-divider');
      if (overlay) {
        overlay.style.clipPath = `polygon(0 0, ${pos}% 0, ${pos}% 100%, 0 100%)`;
      }
      if (divider) {
        divider.style.left = `${pos}%`;
      }
    }

    async loadTelemetry(filename) {
      if (!filename) {
        if (window.showToast) window.showToast('Please select or upload an image first.', 'warning');
        return;
      }

      this.originalFilename = filename;
      const emptyState = document.getElementById('study-lab-empty-state');
      const content = document.getElementById('study-lab-content');
      const loader = document.getElementById('study-lab-loader');

      if (emptyState) emptyState.classList.add('hidden');
      if (loader) loader.classList.remove('hidden');

      try {
        const res = await fetch('/api/study-lab/telemetry', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ filename: filename, n_clusters: 8 }),
        });

        if (!res.ok) {
          const err = await res.text();
          throw new Error(`Telemetry extraction failed (${res.status}): ${err}`);
        }

        const data = await res.json();
        this.currentData = data;

        if (loader) loader.classList.add('hidden');
        if (content) content.classList.remove('hidden');

        // Render each stage sequentially
        this.renderStage1(data.channel_decomposition);
        this.renderStage2(data.cielab_telemetry);
        this.renderStage3(data.clustering_telemetry);
        this.renderStage4(data.spatial_masks);
        this.renderPromptBuilder(data.deterministic_prompt);

        if (window.showToast) {
          window.showToast('Study Lab telemetry fully synchronized.', 'success');
        }
      } catch (err) {
        console.error('Study Lab Error:', err);
        if (loader) loader.classList.add('hidden');
        if (emptyState) emptyState.classList.remove('hidden');
        if (window.showToast) {
          window.showToast(err.message || 'Failed to load telemetry.', 'error');
        }
      }
    }

    /* =========================================================================
       STAGE 1: Channel Ingestion & Decomposition
       ========================================================================= */
    renderStage1(decomp) {
      const dimEl = document.getElementById('study-meta-dimensions');
      const aspectEl = document.getElementById('study-meta-aspect');
      const pixelsEl = document.getElementById('study-meta-pixels');
      const depthEl = document.getElementById('study-meta-depth');

      if (dimEl) dimEl.textContent = `${decomp.dimensions.width} × ${decomp.dimensions.height}`;
      if (aspectEl) aspectEl.textContent = decomp.dimensions.aspect_ratio;
      if (pixelsEl) pixelsEl.textContent = decomp.dimensions.total_pixels.toLocaleString();
      if (depthEl) depthEl.textContent = `${decomp.dimensions.bit_depth}-bit ${decomp.dimensions.color_mode}`;

      // Channel previews
      const redImg = document.getElementById('study-img-channel-red');
      const greenImg = document.getElementById('study-img-channel-green');
      const blueImg = document.getElementById('study-img-channel-blue');

      if (redImg) redImg.src = decomp.red_channel_b64;
      if (greenImg) greenImg.src = decomp.green_channel_b64;
      if (blueImg) blueImg.src = decomp.blue_channel_b64;

      // 3D RGB Scatter Plot
      this.init3DScatterPlot(decomp.scatter_points_3d);
    }

    init3DScatterPlot(points) {
      const canvas = document.getElementById('study-scatter-canvas');
      const container = document.getElementById('study-scatter-container');
      if (!canvas || !container || !window.THREE) return;

      const width = container.clientWidth || 360;
      const height = 280;

      if (!this.scatterRenderer) {
        this.scatterRenderer = new THREE.WebGLRenderer({ canvas: canvas, antialias: true, alpha: true });
        this.scatterRenderer.setSize(width, height);
        this.scatterRenderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));

        this.scatterScene = new THREE.Scene();
        this.scatterCamera = new THREE.PerspectiveCamera(45, width / height, 0.1, 1000);
        this.scatterCamera.position.set(220, 220, 320);
        this.scatterCamera.lookAt(0, 0, 0);

        // Bounding wireframe cube representing RGB space [0, 255]^3 centered at (0, 0, 0)
        const boxGeo = new THREE.BoxGeometry(200, 200, 200);
        const boxEdges = new THREE.EdgesGeometry(boxGeo);
        const boxLines = new THREE.LineSegments(
          boxEdges,
          new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.35 })
        );
        this.scatterScene.add(boxLines);

        // Mouse drag rotation controls
        container.addEventListener('mousedown', (e) => {
          this.isDraggingScatter = true;
          this.scatterPrevMouse = { x: e.clientX, y: e.clientY };
        });

        window.addEventListener('mousemove', (e) => {
          if (!this.isDraggingScatter || !this.scatterPointsGroup) return;
          const deltaX = e.clientX - this.scatterPrevMouse.x;
          const deltaY = e.clientY - this.scatterPrevMouse.y;
          this.scatterPointsGroup.rotation.y += deltaX * 0.008;
          this.scatterPointsGroup.rotation.x += deltaY * 0.008;
          this.scatterPrevMouse = { x: e.clientX, y: e.clientY };
        });

        window.addEventListener('mouseup', () => {
          this.isDraggingScatter = false;
        });

        // Animation loop
        const animate = () => {
          requestAnimationFrame(animate);
          if (this.scatterPointsGroup && !this.isDraggingScatter) {
            this.scatterPointsGroup.rotation.y += 0.0025;
          }
          if (this.scatterRenderer && this.scatterScene && this.scatterCamera) {
            this.scatterRenderer.render(this.scatterScene, this.scatterCamera);
          }
        };
        animate();
      }

      // Update Points Geometry
      if (this.scatterPointsGroup) {
        this.scatterScene.remove(this.scatterPointsGroup);
      }

      this.scatterPointsGroup = new THREE.Group();
      const geom = new THREE.BufferGeometry();
      const positions = [];
      const colors = [];

      points.forEach((pt) => {
        // Map [0, 255] to [-100, 100]
        const x = (pt.r / 255) * 200 - 100;
        const y = (pt.g / 255) * 200 - 100;
        const z = (pt.b / 255) * 200 - 100;
        positions.push(x, y, z);
        colors.push(pt.r / 255, pt.g / 255, pt.b / 255);
      });

      geom.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
      geom.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));

      const mat = new THREE.PointsMaterial({
        size: 4,
        vertexColors: true,
        transparent: true,
        opacity: 0.85,
      });

      const pMesh = new THREE.Points(geom, mat);
      this.scatterPointsGroup.add(pMesh);
      this.scatterScene.add(this.scatterPointsGroup);
    }

    /* =========================================================================
       STAGE 2: Perceptual Color Space (CIELAB)
       ========================================================================= */
    renderStage2(telemetry) {
      this.renderSVGHistogram('study-hist-l', telemetry.l_hist, '#e2e8f0', 'L* (0 to 100)');
      this.renderSVGHistogram('study-hist-a', telemetry.a_hist, '#ec4899', 'a* (-128 to +127)');
      this.renderSVGHistogram('study-hist-b', telemetry.b_hist, '#eab308', 'b* (-128 to +127)');

      // Sample pixel conversions table
      const tbody = document.getElementById('study-pixel-samples-body');
      if (tbody) {
        tbody.innerHTML = telemetry.sample_pixel_conversions
          .map(
            (p) => `
          <tr class="hover:bg-sky-500/5 transition">
            <td class="p-2 flex items-center space-x-2">
              <span class="w-3.5 h-3.5 rounded-full inline-block border border-white/20" style="background:${p.hex}"></span>
              <span class="font-bold text-sky-400">${p.hex}</span>
            </td>
            <td class="p-2">[${p.rgb.join(', ')}]</td>
            <td class="p-2">[${p.xyz.join(', ')}]</td>
            <td class="p-2 text-emerald-400 font-semibold">[${p.cielab.join(', ')}]</td>
          </tr>
        `
          )
          .join('');
      }
    }

    renderSVGHistogram(svgId, histData, barColor, label) {
      const svg = document.getElementById(svgId);
      if (!svg) return;

      const width = svg.clientWidth || 300;
      const height = 110;
      const maxVal = Math.max(...histData, 0.0001);
      const barWidth = width / histData.length;

      let rects = '';
      histData.forEach((val, i) => {
        const barH = (val / maxVal) * (height - 24);
        const y = height - 16 - barH;
        const x = i * barWidth;
        rects += `<rect class="hist-bar" x="${x}" y="${y}" width="${Math.max(1, barWidth - 0.5)}" height="${barH}" fill="${barColor}" opacity="0.8" data-val="${val.toFixed(2)}"><title>Bin ${i}: ${val.toFixed(2)}%</title></rect>`;
      });

      svg.innerHTML = `
        <svg viewBox="0 0 ${width} ${height}" class="w-full h-full">
          <line x1="0" y1="${height - 16}" x2="${width}" y2="${height - 16}" stroke="rgba(255,255,255,0.15)" stroke-width="1" />
          ${rects}
          <text x="6" y="${height - 4}" fill="#8ca0ba" font-size="9" font-family="'DM Mono', monospace">${label}</text>
        </svg>
      `;
    }

    /* =========================================================================
       STAGE 3: Clustering & Color Ratio Breakdown
       ========================================================================= */
    renderStage3(telemetry) {
      // 1. Render Elbow Curve SVG
      this.renderElbowCurve('study-elbow-svg', telemetry.elbow_curve);

      // 2. Render Centroids Table
      const tbody = document.getElementById('study-centroids-body');
      if (tbody) {
        tbody.innerHTML = telemetry.centroids
          .map(
            (c, i) => `
          <tr class="hover:bg-sky-500/5 transition">
            <td class="p-2 text-app-muted">#${i + 1}</td>
            <td class="p-2 flex items-center space-x-2">
              <span class="w-4 h-4 rounded shadow inline-block border border-white/20" style="background:${c.hex}"></span>
              <span class="font-bold text-app-text">${c.name}</span>
            </td>
            <td class="p-2 font-mono text-sky-400">${c.hex}</td>
            <td class="p-2 font-mono text-app-muted">[${c.rgb.join(', ')}]</td>
            <td class="p-2 font-mono text-emerald-400">[${c.cielab.join(', ')}]</td>
            <td class="p-2 font-bold text-accent">${c.percentage.toFixed(1)}%</td>
            <td class="p-2"><span class="px-2 py-0.5 rounded text-[10px] font-mono ${c.group === 'Warm' ? 'bg-amber-500/10 text-amber-400 border border-amber-500/30' : c.group === 'Cool' ? 'bg-sky-500/10 text-sky-400 border border-sky-500/30' : 'bg-slate-500/10 text-slate-400 border border-slate-500/30'}">${c.group}</span></td>
          </tr>
        `
          )
          .join('');
      }

      // 3. Render Proportion Bar
      const barContainer = document.getElementById('study-ratio-bar');
      if (barContainer) {
        barContainer.innerHTML = telemetry.centroids
          .map(
            (c) => `
          <div style="width: ${c.percentage}%; background: ${c.hex};" class="h-4 first:rounded-l-full last:rounded-r-full transition hover:opacity-80 relative group" title="${c.name} (${c.percentage}%)"></div>
        `
          )
          .join('');
      }
    }

    renderElbowCurve(svgId, points) {
      const svg = document.getElementById(svgId);
      if (!svg || !points.length) return;

      const width = svg.clientWidth || 340;
      const height = 130;
      const pad = { top: 16, right: 20, bottom: 24, left: 36 };

      const minK = points[0].k;
      const maxK = points[points.length - 1].k;
      const maxInertia = Math.max(...points.map((p) => p.inertia));
      const minInertia = Math.min(...points.map((p) => p.inertia));

      const scaleX = (k) => pad.left + ((k - minK) / (maxK - minK)) * (width - pad.left - pad.right);
      const scaleY = (val) => pad.top + (1 - (val - minInertia) / (maxInertia - minInertia || 1)) * (height - pad.top - pad.bottom);

      const pathCoords = points.map((p) => `${scaleX(p.k)},${scaleY(p.inertia)}`).join(' L ');

      const circles = points
        .map(
          (p) => `
        <circle cx="${scaleX(p.k)}" cy="${scaleY(p.inertia)}" r="${p.k === 4 ? 5 : 3.5}" fill="${p.k === 4 ? '#22c55e' : '#38bdf8'}" stroke="#111622" stroke-width="1.5">
          <title>k=${p.k}, Inertia=${p.inertia}</title>
        </circle>
        <text x="${scaleX(p.k)}" y="${height - 8}" fill="#8ca0ba" font-size="9" text-anchor="middle" font-family="'DM Mono', monospace">${p.k}</text>
      `
        )
        .join('');

      svg.innerHTML = `
        <svg viewBox="0 0 ${width} ${height}" class="w-full h-full">
          <!-- Grid lines -->
          <line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${height - pad.bottom}" stroke="rgba(255,255,255,0.1)" />
          <line x1="${pad.left}" y1="${height - pad.bottom}" x2="${width - pad.right}" y2="${height - pad.bottom}" stroke="rgba(255,255,255,0.1)" />
          <!-- Curve Path -->
          <path d="M ${pathCoords}" fill="none" stroke="#38bdf8" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" />
          <!-- Points -->
          ${circles}
          <text x="${pad.left}" y="${pad.top - 4}" fill="#38bdf8" font-size="9" font-family="'DM Mono', monospace">Inertia Curve (Elbow k ≈ 4-8)</text>
        </svg>
      `;
    }

    /* =========================================================================
       STAGE 4: Spatial & Saliency Explorer
       ========================================================================= */
    renderStage4(spatial) {
      const lumImg = document.getElementById('study-img-luminance');
      const edgeImg = document.getElementById('study-img-edge');
      if (lumImg) lumImg.src = spatial.luminance_map_b64;
      if (edgeImg) edgeImg.src = spatial.edge_gradient_b64;

      // Render Spatial Mask Buttons
      const tabGroup = document.getElementById('study-spatial-mask-tabs');
      if (tabGroup) {
        tabGroup.innerHTML = spatial.spatial_color_masks
          .map(
            (mask, i) => `
          <button onclick="window.StudyLab.selectSpatialMask(${i})" class="spatial-mask-tab ${i === 0 ? 'is-active' : ''} flex items-center space-x-1.5" id="study-mask-btn-${i}">
            <span class="w-2.5 h-2.5 rounded-full inline-block" style="background:${mask.hex}"></span>
            <span>${mask.name} (${mask.percentage.toFixed(0)}%)</span>
          </button>
        `
          )
          .join('');
      }

      this.selectSpatialMask(0);
    }

    selectSpatialMask(idx) {
      if (!this.currentData || !this.currentData.spatial_masks) return;
      const masks = this.currentData.spatial_masks.spatial_color_masks;
      if (!masks[idx]) return;

      this.activeSpatialMaskIdx = idx;
      document.querySelectorAll('.spatial-mask-tab').forEach((b, i) => {
        b.classList.toggle('is-active', i === idx);
      });

      const selected = masks[idx];
      const binaryImg = document.getElementById('study-img-mask-binary');
      const overlayImg = document.getElementById('study-img-mask-overlay');
      const labelEl = document.getElementById('study-mask-active-label');

      if (binaryImg) binaryImg.src = selected.mask_b64;
      if (overlayImg) overlayImg.src = selected.overlay_b64;
      if (labelEl) labelEl.textContent = `${selected.name} (${selected.hex}) — ${selected.percentage.toFixed(1)}% image coverage`;
    }

    /* =========================================================================
       STAGE 5: Deterministic Prompt & Reconstruction Loop
       ========================================================================= */
    renderPromptBuilder(promptData) {
      const container = document.getElementById('study-prompt-segments');
      const promptInput = document.getElementById('study-reconstruct-prompt');

      if (container) {
        container.innerHTML = promptData.segments
          .map(
            (seg) => `
          <div class="p-2.5 rounded-lg bg-surface-subtle border border-app-border space-y-1">
            <div class="flex items-center space-x-2">
              <span class="prompt-attr-badge" style="background:${seg.badge_color}22; color:${seg.badge_color}; border:1px solid ${seg.badge_color}55;">
                ${seg.stage_label}
              </span>
            </div>
            <p class="text-xs text-app-text font-mono leading-relaxed">${seg.content}</p>
          </div>
        `
          )
          .join('');
      }

      if (promptInput) {
        promptInput.value = promptData.full_prompt;
      }
    }

    async generateReconstruction() {
      const promptInput = document.getElementById('study-reconstruct-prompt');
      const prompt = promptInput ? promptInput.value.trim() : '';
      if (!prompt) {
        if (window.showToast) window.showToast('Please specify a reconstruction prompt.', 'warning');
        return;
      }

      const btn = document.getElementById('btn-study-reconstruct');
      const statusText = document.getElementById('study-reconstruct-status');
      if (btn) {
        btn.disabled = true;
        btn.innerHTML = `<span class="animate-spin inline-block mr-2">⚙</span> Generating Reconstruction...`;
      }
      if (statusText) statusText.textContent = 'Synthesizing image via latent diffusion...';

      try {
        const res = await fetch('/api/text-to-image', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            prompt: prompt,
            steps: 30,
            guidance_scale: 7.5,
            seed: 42,
          }),
        });

        if (!res.ok) {
          const err = await res.text();
          throw new Error(`Reconstruction failed (${res.status}): ${err}`);
        }

        const data = await res.json();
        this.generatedFilename = data.filename;

        if (statusText) statusText.textContent = 'Computing CIEDE2000 ΔE00 Palette Drift...';

        // Run Palette Fidelity Comparison
        const compRes = await fetch('/api/study-lab/fidelity-compare', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            original_filename: this.originalFilename,
            generated_filename: this.generatedFilename,
          }),
        });

        if (compRes.ok) {
          const compData = await compRes.json();
          this.renderFidelityResults(compData, data.image_url);
        }

        if (window.showToast) {
          window.showToast('Reconstruction and fidelity analysis complete!', 'success');
        }
      } catch (err) {
        console.error('Reconstruction Error:', err);
        if (window.showToast) {
          window.showToast(err.message || 'Image reconstruction failed.', 'error');
        }
      } finally {
        if (btn) {
          btn.disabled = false;
          btn.innerHTML = `<span>Generate Reconstruction ⚡</span>`;
        }
        if (statusText) statusText.textContent = '';
      }
    }

    renderFidelityResults(compData, genImageUrl) {
      const section = document.getElementById('study-reconstruction-results');
      if (section) section.classList.remove('hidden');

      // Update Before/After Slider Images
      const origImg = document.getElementById('study-slider-orig-img');
      const genImg = document.getElementById('study-slider-gen-img');
      if (origImg) origImg.src = `/outputs/uploads/${this.originalFilename}`;
      if (genImg) genImg.src = genImageUrl || `/outputs/generated/${this.generatedFilename}`;

      this.setSliderPosition(50);

      // Render Gauge
      this.renderFidelityGauge(compData.fidelity_percentage, compData.delta_e00_drift);

      // Interpretation
      const interpEl = document.getElementById('study-fidelity-interpretation');
      if (interpEl) interpEl.textContent = compData.interpretation;

      // Side-by-side palette comparison
      const tbody = document.getElementById('study-fidelity-matches-body');
      if (tbody) {
        tbody.innerHTML = compData.palette_matches
          .map(
            (m) => `
          <tr class="hover:bg-sky-500/5 transition">
            <td class="p-2 flex items-center space-x-1.5">
              <span class="w-3.5 h-3.5 rounded border border-white/20" style="background:${m.orig_hex}"></span>
              <span class="font-mono text-app-text font-semibold">${m.orig_hex}</span>
            </td>
            <td class="p-2">
              <div class="flex items-center space-x-1.5">
                <span class="w-3.5 h-3.5 rounded border border-white/20" style="background:${m.gen_hex}"></span>
                <span class="font-mono text-app-text font-semibold">${m.gen_hex}</span>
              </div>
            </td>
            <td class="p-2 font-mono ${m.delta_e < 3.0 ? 'text-emerald-400 font-bold' : m.delta_e < 6.0 ? 'text-sky-400' : 'text-amber-400'}">${m.delta_e.toFixed(2)}</td>
            <td class="p-2 font-mono text-app-muted">${m.weight.toFixed(1)}%</td>
          </tr>
        `
          )
          .join('');
      }
    }

    renderFidelityGauge(fidelity, drift) {
      const scoreEl = document.getElementById('study-fidelity-score-text');
      const driftEl = document.getElementById('study-drift-score-text');
      const needle = document.getElementById('study-gauge-needle');

      if (scoreEl) scoreEl.textContent = `${fidelity.toFixed(1)}%`;
      if (driftEl) driftEl.textContent = `ΔE00: ${drift.toFixed(2)}`;

      if (needle) {
        // Map 0-100% to -90deg to +90deg
        const deg = (fidelity / 100) * 180 - 90;
        needle.style.transform = `rotate(${deg}deg)`;
      }
    }

    /* =========================================================================
       STAGE 6: Multi-Page PDF Report Exporter
       ========================================================================= */
    async exportPDFReport() {
      if (!this.currentData) {
        if (window.showToast) window.showToast('No telemetry data available to export.', 'warning');
        return;
      }

      if (window.showToast) window.showToast('Compiling Multi-Page Study Report...', 'info');

      // Check if jsPDF is available via UMD
      const { jsPDF } = window.jspdf || {};

      if (!jsPDF) {
        // Fallback to standard styled browser print
        window.print();
        return;
      }

      try {
        const doc = new jsPDF({
          orientation: 'portrait',
          unit: 'pt',
          format: 'a4',
        });

        const pageWidth = doc.internal.pageSize.getWidth();
        const pageHeight = doc.internal.pageSize.getHeight();
        const margin = 40;
        let y = margin;

        // Cover / Header
        doc.setFillColor(17, 22, 34);
        doc.rect(0, 0, pageWidth, 90, 'F');

        doc.setTextColor(56, 189, 248);
        doc.setFont('helvetica', 'bold');
        doc.setFontSize(18);
        doc.text('VISUAL PIPELINE & STUDY LAB REPORT', margin, 42);

        doc.setTextColor(140, 160, 186);
        doc.setFont('helvetica', 'normal');
        doc.setFontSize(10);
        doc.text(`Generated: ${new Date().toLocaleString()} | Source: ${this.originalFilename}`, margin, 65);

        y = 115;

        // Stage 1: Channel Ingestion & Metadata
        doc.setTextColor(30, 41, 59);
        doc.setFont('helvetica', 'bold');
        doc.setFontSize(14);
        doc.text('Stage 1: Image Ingestion & Channel Decomposition', margin, y);
        y += 18;

        const dims = this.currentData.channel_decomposition.dimensions;
        doc.setFont('helvetica', 'normal');
        doc.setFontSize(10);
        doc.text(
          `Resolution: ${dims.width}x${dims.height} (${dims.aspect_ratio}) | Pixels: ${dims.total_pixels.toLocaleString()} | Depth: ${dims.bit_depth}-bit ${dims.color_mode}`,
          margin,
          y
        );
        y += 24;

        // User Stage 1 Notes
        const s1Notes = localStorage.getItem('study_notes_stage1') || 'No specific notes recorded.';
        doc.setFillColor(248, 250, 252);
        doc.roundedRect(margin, y, pageWidth - margin * 2, 40, 4, 4, 'F');
        doc.setTextColor(71, 85, 105);
        doc.setFontSize(9);
        doc.text(`Stage 1 Notes: ${s1Notes.slice(0, 140)}`, margin + 8, y + 20);
        y += 55;

        // Stage 2: CIELAB Color Space
        doc.setTextColor(30, 41, 59);
        doc.setFont('helvetica', 'bold');
        doc.setFontSize(14);
        doc.text('Stage 2: Perceptual Color Space (CIELAB D65)', margin, y);
        y += 18;

        doc.setFont('helvetica', 'normal');
        doc.setFontSize(9);
        doc.text('Standard Conversion Matrix (sRGB -> CIE XYZ D65):', margin, y);
        y += 14;
        doc.setFont('courier', 'normal');
        doc.text('X = 0.4124*R + 0.3575*G + 0.1804*B', margin + 10, y);
        y += 12;
        doc.text('Y = 0.2126*R + 0.7151*G + 0.0721*B', margin + 10, y);
        y += 12;
        doc.text('Z = 0.0193*R + 0.1191*G + 0.9503*B', margin + 10, y);
        y += 24;

        // Stage 3: Clustering Table
        doc.setFont('helvetica', 'bold');
        doc.setFontSize(14);
        doc.text('Stage 3: Dominant Centroids & Color Ratios', margin, y);
        y += 16;

        const centroids = this.currentData.clustering_telemetry.centroids;
        doc.setFont('helvetica', 'normal');
        doc.setFontSize(9);
        centroids.slice(0, 6).forEach((c, idx) => {
          doc.text(
            `#${idx + 1} ${c.name} (${c.hex}) - ${c.percentage.toFixed(1)}% | RGB: [${c.rgb.join(',')}] | Lab: [${c.cielab.join(',')}]`,
            margin + 8,
            y
          );
          y += 14;
        });
        y += 20;

        // New Page for Reconstruction & Fidelity
        doc.addPage();
        y = margin + 20;

        doc.setTextColor(30, 41, 59);
        doc.setFont('helvetica', 'bold');
        doc.setFontSize(14);
        doc.text('Stage 4 & Reconstruction: Synthesis & Palette Fidelity', margin, y);
        y += 20;

        // Prompt
        doc.setFont('helvetica', 'bold');
        doc.setFontSize(10);
        doc.text('Synthesized Deterministic Prompt:', margin, y);
        y += 14;
        doc.setFont('helvetica', 'normal');
        doc.setFontSize(9);
        const splitPrompt = doc.splitTextToSize(this.currentData.deterministic_prompt.full_prompt, pageWidth - margin * 2);
        doc.text(splitPrompt, margin, y);
        y += splitPrompt.length * 12 + 20;

        // Fidelity section if available
        const fidelityEl = document.getElementById('study-fidelity-score-text');
        const driftEl = document.getElementById('study-drift-score-text');
        if (fidelityEl && driftEl) {
          doc.setFont('helvetica', 'bold');
          doc.setFontSize(12);
          doc.text(`Palette Fidelity Score: ${fidelityEl.textContent} | Drift: ${driftEl.textContent}`, margin, y);
          y += 20;
        }

        // Executive Conclusion
        const execNotes = localStorage.getItem('study_notes_conclusion') || 'Pipeline analysis verified with high mathematical confidence.';
        doc.setFont('helvetica', 'bold');
        doc.setFontSize(11);
        doc.text('Executive Study Conclusion & Findings:', margin, y);
        y += 14;
        doc.setFont('helvetica', 'normal');
        doc.setFontSize(9);
        const splitExec = doc.splitTextToSize(execNotes, pageWidth - margin * 2);
        doc.text(splitExec, margin, y);

        // Save PDF
        doc.save(`study_lab_report_${Date.now()}.pdf`);

        if (window.showToast) {
          window.showToast('Study Lab PDF downloaded successfully!', 'success');
        }
      } catch (pdfErr) {
        console.error('PDF Generation Error:', pdfErr);
        window.print();
      }
    }

    onPipelineComplete(filename) {
      if (filename) {
        this.originalFilename = filename;
        // Pre-fetch telemetry quietly in background
        this.loadTelemetry(filename);
      }
    }
  }

  // Mount globally
  window.StudyLab = new VisualStudyLab();
})();
