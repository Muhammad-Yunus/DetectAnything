<div align="center">

# DetectAnything

**Zero-shot vision autodistillation, dataset curation, smart augmentation, and end-to-end YOLO training platform.**

Turn raw unlabeled images into production-ready YOLOv11 / YOLOv8 / YOLOv5 models using Grounding DINO + SAM 2.1 — with automatic CUDA/MPS GPU acceleration, CPU ONNX fallback, S3 object storage, and an interactive annotation studio.

<p>
  <img src="https://img.shields.io/badge/React-19-61DAFB?style=for-the-badge&logo=react&logoColor=111827" alt="React 19" />
  <img src="https://img.shields.io/badge/TypeScript-ESM-3178C6?style=for-the-badge&logo=typescript&logoColor=white" alt="TypeScript" />
  <img src="https://img.shields.io/badge/Express-4.x-1E293B?style=for-the-badge&logo=express&logoColor=white" alt="Express" />
  <img src="https://img.shields.io/badge/PostgreSQL-Drizzle_ORM-4169E1?style=for-the-badge&logo=postgresql&logoColor=white" alt="PostgreSQL + Drizzle" />
  <img src="https://img.shields.io/badge/Storage-RustFS_S3-EA580C?style=for-the-badge&logo=amazons3&logoColor=white" alt="RustFS S3" />
  <img src="https://img.shields.io/badge/Vision-Grounding_DINO_+_SAM_2.1-6927FF?style=for-the-badge" alt="Grounding DINO + SAM 2.1" />
  <img src="https://img.shields.io/badge/Train-Ultralytics_YOLOv11-0EA5A4?style=for-the-badge" alt="Ultralytics YOLO" />
  <img src="https://img.shields.io/badge/Runtime-CUDA_%7C_MPS_%7C_ONNX-16A34A?style=for-the-badge" alt="CUDA MPS ONNX" />
</p>

<p>
  <strong>Try in Google Colab</strong><br />
  <a href="https://colab.research.google.com/github/Muhammad-Yunus/DetectAnything/blob/main/notebook/DetectAnything_Colab_Runtime.ipynb" target="_blank"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>
</p>

</div>

---

## Interface & Workflow Preview

<p align="center">
  <img src="docs/Screenshot_2026-12-05_210753_251558fa.png" alt="DetectAnything Project Overview and Autodistill Knowledge Transfer Graph" width="100%" />
  <br />
  <sub><b>Project Overview & Autodistill Knowledge Transfer Graph</b> — Define your teacher foundation model (Grounding DINO / SAM) and distill labels into edge-ready YOLO architectures.</sub>
</p>

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="docs/Screenshot_2026-12-05_210759_c876976d.png" alt="Chunked Upload & Thumbnail Grid" width="100%" />
      <br />
      <sub><b>Upload Data</b><br />256 KB chunked uploads to RustFS S3 with fast WebP thumbnail previews & auto train/valid/test split</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="docs/Screenshot_2026-12-05_210807_ad6a5821.png" alt="Autodistill & Annotate Grid" width="100%" />
      <br />
      <sub><b>Autodistill & Annotate Batch</b><br />Zero-shot Grounding DINO + SAM labeling with aspect-matched polygon overlays</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="docs/Screenshot_2026-12-05_210824_b303ba16.png" alt="Interactive Annotation Canvas" width="100%" />
      <br />
      <sub><b>Manual Annotation Studio</b><br />Full-resolution interactive canvas to inspect, draw, and refine bounding boxes & polygon masks</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="docs/Screenshot_2026-12-05_210833_53a636c6.png" alt="Dataset Health Check" width="100%" />
      <br />
      <sub><b>Dataset Health Check</b><br />Real-time class balance, megapixel distribution, dimension insights & split explorer</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="docs/Screenshot_2026-12-05_210846_0a355986.png" alt="Versions & Smart Training" width="100%" />
      <br />
      <sub><b>Versions & Smart Training</b><br />Auto-applied preprocessing & smart augmentation defaults with full add, remove, and edit controls</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="docs/Screenshot_2026-12-05_210853_1bfcb25a.png" alt="Preprocessing Options Catalog Modal" width="100%" />
      <br />
      <sub><b>Preprocessing Options Catalog</b><br />Add & configure Auto-Orient, Resize, Contrast, Tile, Static Crop, Isolate Objects, Grayscale, Filter Null & Modify Classes</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="docs/Screenshot_2026-12-05_210912_af25e128.png" alt="Augmentation Options Catalog Modal" width="100%" />
      <br />
      <sub><b>Augmentation Options Catalog</b><br />Image-level & bounding-box-level augmentations with live before/after parameter preview modals</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="docs/Screenshot_2026-12-05_210906_20aedcc8.png" alt="Generate Version & Train Target YOLO" width="100%" />
      <br />
      <sub><b>Generate Version & Train Target YOLO</b><br />Snapshot custom dataset versions in RustFS S3 and launch YOLOv11 / YOLOv8 / YOLOv5 training</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="docs/Screenshot_2026-12-05_210913_93edf383.png" alt="Live Training Report" width="100%" />
      <br />
      <sub><b>Training Report</b><br />Real-time mAP@50 (93.4%), Precision, Recall, Box/Class/Seg loss curves & per-class metrics</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="docs/Screenshot_2026-12-05_210914_b9bc901a.png" alt="Export & Live Test Sandbox" width="100%" />
      <br />
      <sub><b>Export & Live Model Test Sandbox</b><br />Download YOLOv11 ZIP bundles and run live inference on trained `.pt` weights</sub>
    </td>
  </tr>
</table>

---

## Companion Inference & Streaming Ecosystem

Pair your exported DetectAnything YOLO models with these companion repositories for visual inference orchestration and real-time video pipelines:

| Repository | Role | Description |
| :--- | :--- | :--- |
| [**VisionFlow**](https://github.com/Muhammad-Yunus/VisionFlow) | **YOLO Inference Workflow Builder** | Node-based visual workflow builder for YOLO model inference (similar to Roboflow Workflows) — chain detection, filtering, business logic, and output actions using trained `.pt` weights. |
| [**Gstreamer-Studio**](https://github.com/Muhammad-Yunus/Gstreamer-Studio) | **GStreamer Video Pipeline Studio** | Visual GStreamer pipeline designer for hardware-accelerated RTSP/camera ingestion, frame routing, and low-latency edge video analytics. |

---

## Project Structure

```text
detectanything/
├── docs/                              # Documentation screenshots & media assets
├── notebook/
│   └── DetectAnything_Colab_Runtime.ipynb  # One-click Google Colab GPU setup & ngrok tunnel notebook
├── python/                            # GPU & Ultralytics Python workers (CUDA / MPS / CPU)
│   ├── vision_gpu_worker.py           # Persistent Grounding DINO + SAM 2.1 daemon & model preparer
│   ├── train_yolo_worker.py           # Real Ultralytics YOLO trainer streaming epoch JSON metrics
│   └── yolo_infer_worker.py           # Inference runner using trained .pt weights from RustFS
├── scripts/
│   └── setup_gpu.sh                   # Cross-platform Python GPU dependency installer
├── src/
│   ├── components/                    # Modular React 19 UI views
│   │   ├── AnnotateView.tsx           # Zero-shot batch autodistill & approval workflow
│   │   ├── AuthView.tsx               # Session authentication UI
│   │   ├── DatasetHealthView.tsx      # Class balance, dimension & size analytics
│   │   ├── ExportDeployView.tsx       # YOLO ZIP bundle download & live test sandbox
│   │   ├── ManualEditorModal.tsx      # Canvas bounding-box & polygon editor + AI detect
│   │   ├── PipelinePreviewModals.tsx  # Preprocessing/augmentation catalog & before/after preview modals
│   │   ├── ProjectOverview.tsx        # Knowledge transfer graph & prompt configuration
│   │   ├── ProjectsHome.tsx           # Project workspace dashboard
│   │   ├── RuntimeModelsView.tsx      # In-app runtime config, model downloader & self-test UI
│   │   ├── TrainingReportView.tsx     # mAP, Precision, Recall & Loss charts
│   │   ├── UploadView.tsx             # 256 KB chunked upload queue to RustFS S3
│   │   └── VersionsTrainView.tsx      # Automated Sharp preprocessing & YOLO training trigger
│   ├── db/
│   │   ├── index.ts                   # Lazy PostgreSQL pg.Pool & Drizzle ORM client
│   │   └── schema.ts                  # Relational tables (users, sessions, projects, images, runs)
│   ├── lib/
│   │   ├── api.ts                     # Safe HTTP fetch wrapper & Bearer token sync
│   │   └── pipelineCatalog.ts         # Full preprocessing & augmentation option catalog + formatters
│   ├── server/
│   │   ├── auth.ts                    # scrypt password hashing & HttpOnly cookie/Bearer sessions
│   │   ├── autodistill.ts             # Vision routing (External API -> Python GPU -> CPU ONNX) & setup jobs
│   │   ├── hardware.ts                # Cross-platform GPU/VRAM/Python probe & SAM auto-selection
│   │   ├── pipeline.ts                # Sharp dataset versioning, YOLOv11/8/5 export & training runner
│   │   ├── runtimeConfig.ts           # Persistent .runtime-config.json manager
│   │   ├── storage.ts                 # RustFS S3 client with local .rustfs-local fallback
│   │   └── visionWorker.ts            # Isolated ONNX CPU worker + BFS connected-component mask cleanup
│   ├── App.tsx                        # Main workspace shell & rail navigation
│   ├── index.css                      # Tailwind CSS v4 entry
│   ├── main.tsx                       # React entrypoint
│   └── types.ts                       # Shared TypeScript interfaces
├── server.ts                          # Express API server + Vite dev middleware / static prod host
├── requirements-gpu.txt               # PyTorch, Transformers, Ultralytics & OpenCV dependencies
├── drizzle.config.ts                  # Drizzle Kit schema configuration
├── vite.config.ts                     # Vite + React + Tailwind v4 build config
├── package.json                       # Node scripts & dependencies
└── .env.example                       # Environment variable template
```

---

## App System Architecture

DetectAnything uses a **tiered hybrid architecture** so the web UI stays fast and responsive even when processing heavy computer vision models:

```mermaid
flowchart TB
    subgraph Client["Browser SPA (React 19 + Vite + Tailwind v4)"]
        UI[Workspace UI & Canvas Editor]
        RT[Vision Runtime & Self-Test UI]
    end

    subgraph Server["API & Orchestration Tier (Express + TypeScript)"]
        API[server.ts REST API]
        AUTH[Auth & Session Guard]
        PIPE[Sharp Preprocessor & YOLO Bundle Exporter]
        HW[Hardware Probe & Runtime Config]
        JOB[Async Pip / Model Prepare Queue]
    end

    subgraph Vision["Zero-LLM Vision & Training Execution"]
        EXT[Optional Remote GPU API<br/>VISION_API_URL]
        PYD[Persistent Python GPU Daemon<br/>Grounding DINO Base + SAM 2.1]
        YOLO[Ultralytics YOLO Trainer & .pt Infer]
        ONNX[CPU Fallback Worker<br/>ONNX GDINO Tiny + SlimSAM]
    end

    subgraph Data["Persistence & Object Storage"]
        PG[(PostgreSQL<br/>Drizzle ORM)]
        S3[(RustFS S3 Storage<br/>or .rustfs-local)]
    end

    UI -->|Chunked Upload / Autodistill / Train| API
    RT -->|Configure / Prepare / Self-Test| API
    API --> AUTH --> PG
    API --> PIPE --> S3
    API --> HW
    API --> JOB
    API -->|1. If VISION_API_URL set| EXT
    API -->|2. If CUDA/MPS ready| PYD
    API -->|3. CPU Fallback| ONNX
    PIPE -->|Train / Live Test .pt| YOLO
    YOLO <-->|Load Dataset / Save best.pt| S3
```

### Key Architectural Decisions
- **Task-Aware Vision Routing (Zero LLM)**:
  - **Object Detection** projects execute **Grounding DINO only** for fast bounding boxes without unnecessary mask overhead.
  - **Instance Segmentation** projects support **SAM 3** (`facebook/sam3` / `sam3.pt` Promptable Concept Segmentation in FP16 ~4 GB VRAM, easily fitting on Colab T4 & ≥ 6 GB GPUs) or pair **Grounding DINO** box prompts with **SAM 2.1** (`sam2.1_l.pt` on ≥ 4 GB VRAM / MPS, `sam2.1_b.pt` on < 4 GB VRAM) and **SlimSAM ONNX** on CPU, refined via BFS connected-components contour filtering.
- **Persistent Python GPU Daemon**: `python/vision_gpu_worker.py --daemon` keeps model weights warm in VRAM across batches so consecutive images process without cold-start reloads.
- **Non-Blocking Setup & Chunking**: `pip install` and HuggingFace/Ultralytics model downloads run as background jobs polled via `/api/vision/setup-status`, and batch autodistill adapts chunk size (`6` on GPU, `1` on CPU) to avoid reverse-proxy 504 timeouts.
- **S3-Native Dataset Storage**: Raw frames, preprocessed/augmented versions, dataset manifests, exported YOLO ZIPs, and trained `best.pt` checkpoints are stored in **RustFS S3** (falling back seamlessly to `.rustfs-local/` if no remote endpoint is configured).

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | React 19, TypeScript, Tailwind CSS v4, Lucide Icons, Motion, Vite 8 |
| **Backend & Media** | Node.js 22+, Express 4, `tsx`, Sharp (EXIF orient, resize, contrast, augmentation), Archiver |
| **Database & Auth** | PostgreSQL, Drizzle ORM (`drizzle-orm` / `pg`), `scrypt` password hashing, HttpOnly Cookie + Bearer sessions |
| **Object Storage** | AWS SDK S3 Client (`@aws-sdk/client-s3`) targeting RustFS S3-compatible buckets |
| **Vision (GPU / Training)** | Python 3.10+, PyTorch, HuggingFace `transformers` (`Grounding DINO`), Ultralytics (`SAM 2.1`, `YOLOv11` / `YOLOv8` / `YOLOv5`), OpenCV |
| **Vision (CPU Fallback)** | `@huggingface/transformers` ONNX Runtime (`grounding-dino-tiny-ONNX`, `slimsam-77-uniform`) |

---

## How to Build

### 1. Prerequisites
- **Node.js** `>= 20` (recommended `22.x`) and `npm` (or `bun`)
- **PostgreSQL** database instance
- **RustFS / S3-compatible** object storage *(optional — defaults to `.rustfs-local/` if unset)*
- **Python 3.10+** with CUDA/MPS PyTorch *(optional — enables GPU Autodistill & real Ultralytics YOLO training; without it, CPU ONNX fallback runs automatically)*

### 2. Install Dependencies
```bash
# 1. Install Node.js dependencies
npm install

# 2. (Optional) Install Python GPU vision & YOLO training dependencies
npm run setup:gpu
# Or manually:
# pip install -r requirements-gpu.txt
```

### 3. Configure Environment Variables
Copy the template and fill in your PostgreSQL and RustFS credentials:
```bash
cp .env.example .env
```

Key environment variables in `.env`:
```env
# PostgreSQL
DB_HOST=your-postgres-host
DB_PORT=5432
DB_NAME=postgres
DB_USER=postgres
DB_PASSWORD=your-password
DB_SSL=true

# RustFS S3 Storage (optional; uses .rustfs-local/ if empty)
RUSTFS_ENDPOINT=http://your-rustfs-endpoint:9000
RUSTFS_ACCESS_KEY=your-access-key
RUSTFS_SECRET_KEY=your-secret-key
RUSTFS_BUCKET=detectanything
RUSTFS_REGION=us-east-1

# GPU Vision & Training (also editable inside the app UI)
PYTHON_BIN=
VISION_DEVICE=auto
GDINO_MODEL=IDEA-Research/grounding-dino-base
SAM_MODEL=
```

### 4. Verify & Build
```bash
# Type-check TypeScript
npm run lint

# Build production frontend bundle into dist/
npm run build
```

### 5. Run in Development
```bash
npm run dev
```
The Express + Vite dev server starts on **`http://0.0.0.0:3000`**.

Once logged in, open **Vision Runtime & Models** (CPU icon on the left sidebar) to:
- Inspect detected GPU / VRAM / Python environment
- Install GPU dependencies or download Grounding DINO & SAM weights with live logs
- Run the **Model Verification Self-Test** directly on sample or uploaded images

---

## How to Deploy

### Option A — Linux GPU Server or Local NVIDIA PC (Production)
1. Ensure NVIDIA drivers + PyTorch CUDA + `requirements-gpu.txt` are installed in Python (or a `.venv` inside the project root).
2. Set production environment variables in `.env` (including `NODE_ENV=production` and `PORT=3000`).
3. Build and start:
   ```bash
   npm install
   npm run build
   NODE_ENV=production npm start
   ```
   *(Server `server.ts` automatically creates database tables on first boot, serves the built `dist/` SPA, and manages the persistent Python GPU daemon.)*

### Option B — Google Colab (Free/Pro T4, L4, or A100 GPU)
Launch the ready-to-run notebook directly via the **Open In Colab** badge above (`notebook/DetectAnything_Colab_Runtime.ipynb`), or run manually:
1. Clone the repository into Colab, install Node.js 22 + `npm install --legacy-peer-deps`, and install `pip install -r requirements-gpu.txt`.
2. Add your PostgreSQL & RustFS `.env` values in `/content/DetectAnything/.env`.
3. Build the frontend (`npm run build`), start the production server on port `3000` (`NODE_ENV=production npm start`), and expose it via `pyngrok` or `cloudflared`.
4. Open **Vision Runtime & Models** in the UI to verify `CUDA` is active, choose **SAM 3** (`facebook/sam3` / `sam3.pt` + optional `HF_TOKEN`) or **Grounding DINO Base + SAM 2.1 Large**, prepare weights, and run GPU autodistillation + Ultralytics YOLO training.

### Option C — CPU Web Host + Remote GPU Worker
If your web frontend/API is hosted on a CPU-only container (e.g. Cloud Run / VPS), you can still offload heavy autodistillation by hosting a remote vision endpoint and setting:
```env
VISION_API_URL=https://your-gpu-worker.example.com/autodistill
VISION_API_TOKEN=your-bearer-token
```
These values can also be configured dynamically in **Vision Runtime & Models** without restarting or editing `.env`.
