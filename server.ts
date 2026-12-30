import 'dotenv/config';
import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import http from 'node:http';
import crypto from 'node:crypto';
import express from 'express';
import sharp from 'sharp';
import { WebSocketServer, type WebSocket } from 'ws';
import { createServer as createViteServer } from 'vite';
import { eq, and, desc, asc, inArray } from 'drizzle-orm';
import {
  db,
  getPool,
  isDatabaseConfigured,
  verifyDatabaseConnection,
} from './src/db/index.ts';
import {
  users,
  projects,
  batches,
  images,
  annotations,
  datasetVersions,
  trainingRuns,
  trainingEpochs,
  type ProjectClassDef,
  type PolygonPoint,
} from './src/db/schema.ts';
import {
  hashPassword,
  verifyPassword,
  createSession,
  revokeSession,
  setSessionCookie,
  clearSessionCookie,
  resolveSessionUser,
  resolveSessionFromCredentials,
  requireAuth,
  type AuthenticatedRequest,
} from './src/server/auth.ts';
import {
  putStorageObject,
  getStorageObject,
  deleteStorageObject,
  getStorageConfigSummary,
  isStorageNotFoundError,
} from './src/server/storage.ts';
import {
  runAutodistillOnImage,
  runAutodistillBatch,
  getVisionEngineStatus,
  prepareVisionModels,
  getVisionSetupState,
  startPipInstallJob,
  startVisionPrepareJob,
  resetGpuVisionRuntime,
} from './src/server/autodistill.ts';
import { detectHardwareCapabilities } from './src/server/hardware.ts';
import {
  loadRuntimeConfigOnBoot,
  getPublicRuntimeConfig,
  updateRuntimeConfig,
} from './src/server/runtimeConfig.ts';
import { checkHuggingFaceGatedAccess } from './src/server/hfAccess.ts';
import {
  startRtspStreamSession,
  getRtspLatestFrame,
  stopRtspStreamSession,
} from './src/server/rtspStream.ts';
import {
  buildSmartPipelinePlan,
  resolvePipelinePlan,
  runSmartTrainingPipeline,
  createDatasetZipStream,
  exportProjectTrainedOnnx,
  buildDataYaml,
  runTrainedYoloInference,
  recoverOrphanedTrainingRuns,
  handleTrainingShutdown,
  terminateTrainingRun,
  resumeTrainingRun,
  isTrainingRunActive,
  hasLocalTrainingCheckpoint,
} from './src/server/pipeline.ts';

sharp.cache(false);

const PORT = Number(process.env.PORT || 3000);
const UPLOAD_TEMP_ROOT = path.resolve(os.tmpdir(), 'detectanything-chunks');
const THUMBNAIL_MAX_EDGE = 360;
const inflightThumbnailJobs = new Map<string, Promise<Buffer>>();

async function generateThumbnailWebp(fullBuffer: Buffer): Promise<{
  buffer: Buffer;
  orientedWidth: number;
  orientedHeight: number;
}> {
  const rawMeta = await sharp(fullBuffer).metadata();
  const swapOrientation = Boolean(rawMeta.orientation && rawMeta.orientation >= 5);
  const orientedWidth =
    (swapOrientation ? rawMeta.height : rawMeta.width) || 640;
  const orientedHeight =
    (swapOrientation ? rawMeta.width : rawMeta.height) || 640;

  const buffer = await sharp(fullBuffer)
    .rotate()
    .resize(THUMBNAIL_MAX_EDGE, THUMBNAIL_MAX_EDGE, {
      fit: 'inside',
      withoutEnlargement: true,
    })
    .webp({ quality: 82 })
    .toBuffer();

  return { buffer, orientedWidth, orientedHeight };
}

const DEFAULT_PALETTE = [
  '#D4FF00',
  '#38BDF8',
  '#A855F7',
  '#F97316',
  '#10B981',
  '#F43F5E',
];

function slugify(input: string): string {
  return (
    input
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/(^-|-$)/g, '') || 'project'
  );
}

function sanitizeFilename(name: string): string {
  const base = path.basename(name || 'image.jpg').replace(/[^a-zA-Z0-9._()-]/g, '_');
  return base.slice(0, 120) || 'image.jpg';
}

function isValidUuid(value: string): boolean {
  return /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(value);
}

interface PendingUploadMeta {
  uploadId: string;
  userId: string;
  projectId: string;
  batchId: string;
  filename: string;
  mimeType: string;
  totalSize: number;
  totalChunks: number;
}

const pendingUploads = new Map<string, PendingUploadMeta>();

async function verifyProjectOwnership(projectId: string, userId: string) {
  if (!isValidUuid(projectId)) return null;
  const rows = await db
    .select()
    .from(projects)
    .where(and(eq(projects.id, projectId), eq(projects.userId, userId)))
    .limit(1);
  return rows[0] || null;
}

async function ensureTablesIfConnected(): Promise<void> {
  if (!isDatabaseConfigured()) return;
  const pool = getPool();
  await pool.query(`
    CREATE TABLE IF NOT EXISTS da_users (
      id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
      email text NOT NULL UNIQUE,
      name text NOT NULL,
      password_hash text NOT NULL,
      created_at timestamptz NOT NULL DEFAULT now()
    );
    CREATE TABLE IF NOT EXISTS da_sessions (
      id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
      user_id uuid NOT NULL REFERENCES da_users(id) ON DELETE CASCADE,
      token_hash text NOT NULL UNIQUE,
      expires_at timestamptz NOT NULL,
      created_at timestamptz NOT NULL DEFAULT now()
    );
    CREATE TABLE IF NOT EXISTS da_projects (
      id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
      user_id uuid NOT NULL REFERENCES da_users(id) ON DELETE CASCADE,
      name text NOT NULL,
      slug text NOT NULL,
      task_type text NOT NULL,
      base_model text NOT NULL,
      target_model text NOT NULL,
      classes jsonb NOT NULL DEFAULT '[]'::jsonb,
      created_at timestamptz NOT NULL DEFAULT now(),
      updated_at timestamptz NOT NULL DEFAULT now()
    );
    CREATE TABLE IF NOT EXISTS da_batches (
      id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
      project_id uuid NOT NULL REFERENCES da_projects(id) ON DELETE CASCADE,
      name text NOT NULL,
      status text NOT NULL DEFAULT 'ready',
      created_at timestamptz NOT NULL DEFAULT now()
    );
    CREATE TABLE IF NOT EXISTS da_images (
      id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
      project_id uuid NOT NULL REFERENCES da_projects(id) ON DELETE CASCADE,
      batch_id uuid REFERENCES da_batches(id) ON DELETE SET NULL,
      filename text NOT NULL,
      mime_type text NOT NULL,
      size_bytes integer NOT NULL,
      width integer NOT NULL,
      height integer NOT NULL,
      storage_key text NOT NULL,
      storage_bucket text NOT NULL,
      storage_backend text NOT NULL,
      thumbnail_key text,
      status text NOT NULL DEFAULT 'unannotated',
      split text NOT NULL DEFAULT 'train',
      labeled_by text NOT NULL DEFAULT 'manual',
      created_at timestamptz NOT NULL DEFAULT now()
    );
    ALTER TABLE da_images ADD COLUMN IF NOT EXISTS thumbnail_key text;
    CREATE TABLE IF NOT EXISTS da_annotations (
      id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
      image_id uuid NOT NULL REFERENCES da_images(id) ON DELETE CASCADE,
      project_id uuid NOT NULL REFERENCES da_projects(id) ON DELETE CASCADE,
      class_name text NOT NULL,
      class_id integer NOT NULL DEFAULT 0,
      type text NOT NULL DEFAULT 'polygon',
      x real NOT NULL,
      y real NOT NULL,
      w real NOT NULL,
      h real NOT NULL,
      points jsonb NOT NULL DEFAULT '[]'::jsonb,
      confidence real NOT NULL DEFAULT 1.0,
      source text NOT NULL DEFAULT 'autodistill',
      created_at timestamptz NOT NULL DEFAULT now()
    );
    CREATE TABLE IF NOT EXISTS da_dataset_versions (
      id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
      project_id uuid NOT NULL REFERENCES da_projects(id) ON DELETE CASCADE,
      version_number integer NOT NULL,
      name text NOT NULL,
      train_count integer NOT NULL,
      valid_count integer NOT NULL,
      test_count integer NOT NULL,
      total_augmented_images integer NOT NULL,
      preprocessing_config jsonb NOT NULL DEFAULT '[]'::jsonb,
      augmentation_config jsonb NOT NULL DEFAULT '[]'::jsonb,
      manifest_key text,
      created_at timestamptz NOT NULL DEFAULT now()
    );
    CREATE TABLE IF NOT EXISTS da_training_runs (
      id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
      project_id uuid NOT NULL REFERENCES da_projects(id) ON DELETE CASCADE,
      version_id uuid NOT NULL REFERENCES da_dataset_versions(id) ON DELETE CASCADE,
      target_model text NOT NULL,
      base_model text NOT NULL,
      task_type text NOT NULL,
      status text NOT NULL DEFAULT 'queued',
      failure_type text,
      current_epoch integer NOT NULL DEFAULT 0,
      total_epochs integer NOT NULL DEFAULT 50,
      map50 real NOT NULL DEFAULT 0,
      precision real NOT NULL DEFAULT 0,
      recall real NOT NULL DEFAULT 0,
      box_loss real NOT NULL DEFAULT 0,
      class_loss real NOT NULL DEFAULT 0,
      object_loss real NOT NULL DEFAULT 0,
      weights_key text,
      checkpoint_key text,
      checkpoint_epoch integer NOT NULL DEFAULT 0,
      log_text text NOT NULL DEFAULT '',
      error_message text,
      started_at timestamptz NOT NULL DEFAULT now(),
      completed_at timestamptz
    );
    ALTER TABLE da_training_runs ADD COLUMN IF NOT EXISTS failure_type text;
    ALTER TABLE da_training_runs ADD COLUMN IF NOT EXISTS checkpoint_key text;
    ALTER TABLE da_training_runs ADD COLUMN IF NOT EXISTS checkpoint_epoch integer NOT NULL DEFAULT 0;
    ALTER TABLE da_training_runs ADD COLUMN IF NOT EXISTS log_text text NOT NULL DEFAULT '';
    CREATE TABLE IF NOT EXISTS da_training_epochs (
      id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
      run_id uuid NOT NULL REFERENCES da_training_runs(id) ON DELETE CASCADE,
      epoch integer NOT NULL,
      map50 real NOT NULL,
      precision real NOT NULL,
      recall real NOT NULL,
      box_loss real NOT NULL,
      class_loss real NOT NULL,
      object_loss real NOT NULL
    );
  `);
}

async function startServer() {
  await loadRuntimeConfigOnBoot();
  await fs.mkdir(UPLOAD_TEMP_ROOT, { recursive: true });
  const dbStatus = await verifyDatabaseConnection();
  if (dbStatus.ok) {
    await ensureTablesIfConnected().catch((err) =>
      console.warn('[DB] Schema ensure warning:', err instanceof Error ? err.message : err)
    );
    await recoverOrphanedTrainingRuns().catch((err) =>
      console.warn('[Pipeline] Orphan recovery failed:', err instanceof Error ? err.message : err)
    );
    console.log('[DB] Connected to PostgreSQL via Drizzle ORM');
  } else {
    console.warn('[DB] PostgreSQL not connected on startup:', dbStatus.error);
  }

  const app = express();
  app.set('trust proxy', 1);

  app.use(express.json({ limit: '25mb' }));

  // ==========================================
  // HEALTH & SYSTEM CONFIG
  // ==========================================
  app.get('/api/health', async (_req, res) => {
    const [status, visionEngine] = await Promise.all([
      verifyDatabaseConnection(),
      getVisionEngineStatus(),
    ]);
    res.json({
      ok: true,
      databaseConfigured: status.configured,
      databaseConnected: status.ok,
      databaseError: status.error || null,
      database: 'postgresql',
      storage: getStorageConfigSummary(),
      visionEngine,
    });
  });

  app.get('/api/vision/status', requireAuth, async (_req, res) => {
    const visionEngine = await getVisionEngineStatus();
    res.json(visionEngine);
  });

  app.get('/api/vision/runtime', requireAuth, async (req, res) => {
    try {
      const refresh = req.query.refresh === '1' || req.query.refresh === 'true';
      const hardware = await detectHardwareCapabilities(refresh);
      const status = await getVisionEngineStatus();
      res.json({
        config: getPublicRuntimeConfig(),
        status,
        setup: getVisionSetupState(),
        hardware,
      });
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Failed to inspect vision runtime',
      });
    }
  });

  app.put('/api/vision/runtime', requireAuth, async (req, res) => {
    try {
      const config = await updateRuntimeConfig({
        pythonBin: req.body?.pythonBin,
        visionDevice: req.body?.visionDevice,
        gdinoModel: req.body?.gdinoModel,
        samModel: req.body?.samModel,
        visionApiUrl: req.body?.visionApiUrl,
        visionApiToken: req.body?.visionApiToken,
        clearVisionApiToken: Boolean(req.body?.clearVisionApiToken),
        hfToken: req.body?.hfToken,
        clearHfToken: Boolean(req.body?.clearHfToken),
      });
      resetGpuVisionRuntime();
      const hardware = await detectHardwareCapabilities(true);
      const status = await getVisionEngineStatus();
      res.json({ ok: true, config, status, hardware });
    } catch (err) {
      res.status(400).json({
        error: err instanceof Error ? err.message : 'Invalid runtime configuration',
      });
    }
  });

  app.post('/api/vision/hf-access', requireAuth, async (req, res) => {
    try {
      const overrideToken =
        typeof req.body?.hfToken === 'string' ? req.body.hfToken : undefined;
      const result = await checkHuggingFaceGatedAccess(overrideToken);
      res.json(result);
    } catch (err) {
      res.status(500).json({
        error:
          err instanceof Error
            ? err.message
            : 'Failed to verify Hugging Face gated repo access',
      });
    }
  });

  app.post('/api/vision/install-deps', requireAuth, async (_req, res) => {
    try {
      const setup = await startPipInstallJob();
      res.json({ ok: true, setup });
    } catch (err) {
      res.status(400).json({
        error: err instanceof Error ? err.message : 'Failed to start GPU dependency installation',
      });
    }
  });

  app.get('/api/vision/setup-status', requireAuth, async (_req, res) => {
    const [status, setup] = await Promise.all([
      getVisionEngineStatus(),
      Promise.resolve(getVisionSetupState()),
    ]);
    res.json({ setup, status });
  });

  app.post('/api/vision/prepare', requireAuth, async (req, res) => {
    try {
      const needSam = req.body?.needSam !== false;
      const target =
        req.body?.target === 'gpu' || req.body?.target === 'onnx'
          ? req.body.target
          : 'auto';

      if (req.body?.async === true) {
        const setup = await startVisionPrepareJob({ needSam, target });
        res.json({ ok: true, async: true, setup });
        return;
      }

      const result = await prepareVisionModels(needSam);
      res.json(result);
    } catch (err) {
      console.error('Vision model prepare error:', err);
      res.status(500).json({
        error:
          err instanceof Error
            ? err.message
            : 'Failed to prepare Grounding DINO / SAM vision weights',
      });
    }
  });

  app.post(
    '/api/vision/self-test',
    requireAuth,
    async (req: AuthenticatedRequest, res) => {
      try {
        const taskType =
          req.body?.taskType === 'instance-segmentation'
            ? 'instance-segmentation'
            : 'object-detection';
        const prompt = String(req.body?.prompt || 'object').trim() || 'object';
        const thresholdRaw = Number(req.body?.threshold);
        const threshold = Number.isFinite(thresholdRaw)
          ? Math.max(0.12, Math.min(0.85, thresholdRaw))
          : 0.25;

        let imageBuffer: Buffer | null = null;
        let mimeType = String(req.body?.mimeType || 'image/jpeg');
        let imageSourceLabel = 'Uploaded test image';

        const base64Raw = String(req.body?.imageBase64 || '').trim();
        if (base64Raw) {
          const clean = base64Raw.includes(',') ? base64Raw.split(',')[1] : base64Raw;
          imageBuffer = Buffer.from(clean, 'base64');
        } else {
          // Try using user's most recent uploaded image first for realistic testing
          const userProjs = await db
            .select({ id: projects.id })
            .from(projects)
            .where(eq(projects.userId, req.user!.id));
          if (userProjs.length > 0) {
            const projIds = userProjs.map((p) => p.id);
            const [sampleImg] = await db
              .select()
              .from(images)
              .where(inArray(images.projectId, projIds))
              .orderBy(desc(images.createdAt))
              .limit(1);
            if (sampleImg) {
              try {
                imageBuffer = await getStorageObject(
                  sampleImg.storageKey,
                  sampleImg.storageBucket,
                  sampleImg.storageBackend
                );
                mimeType = sampleImg.mimeType || 'image/jpeg';
                imageSourceLabel = `Project image (${sampleImg.filename})`;
              } catch {
                imageBuffer = null;
              }
            }
          }
        }

        if (!imageBuffer) {
          // Generate clean synthetic sample scene with distinct objects
          const svgScene = `<svg width="640" height="420" xmlns="http://www.w3.org/2000/svg">
            <rect width="640" height="420" fill="#E2E8F0"/>
            <rect x="0" y="290" width="640" height="130" fill="#CBD5E1"/>
            <circle cx="195" cy="210" r="85" fill="#DC2626"/>
            <rect x="188" y="102" width="14" height="32" rx="4" fill="#15803D"/>
            <rect x="370" y="150" width="165" height="145" rx="14" fill="#2563EB"/>
          </svg>`;
          imageBuffer = await sharp(Buffer.from(svgScene))
            .jpeg({ quality: 92 })
            .toBuffer();
          mimeType = 'image/jpeg';
          imageSourceLabel = 'Built-in synthetic test scene';
        }

        const normalizedPreview = await sharp(imageBuffer)
          .rotate()
          .resize(960, 960, { fit: 'inside', withoutEnlargement: true })
          .jpeg({ quality: 90 })
          .toBuffer();

        const startMs = Date.now();
        const batchRes = await runAutodistillBatch({
          images: [
            {
              imageId: 'self-test',
              imageBuffer: normalizedPreview,
              mimeType: 'image/jpeg',
            },
          ],
          classes: [
            {
              id: 'self-test-cls',
              name: prompt,
              prompt,
              color: '#D4FF00',
            },
          ],
          taskType,
          baseModel:
            taskType === 'instance-segmentation'
              ? 'Grounding DINO + SAM'
              : 'Grounding DINO',
          threshold,
        });

        const first = batchRes[0];
        const status = await getVisionEngineStatus();

        res.json({
          ok: true,
          engine: first?.engine || status.engine,
          mode: status.mode,
          device: status.device,
          taskType,
          prompt,
          imageSource: imageSourceLabel,
          latencyMs: Date.now() - startMs,
          detections: first?.detections || [],
          previewBase64: `data:image/jpeg;base64,${normalizedPreview.toString('base64')}`,
        });
      } catch (err) {
        console.error('Vision self-test error:', err);
        res.status(500).json({
          error:
            err instanceof Error ? err.message : 'Vision model self-test failed',
        });
      }
    }
  );

  app.use('/api', (req, res, next) => {
    if (req.path === '/health') {
      next();
      return;
    }
    if (!isDatabaseConfigured()) {
      res.status(503).json({
        error:
          'PostgreSQL is not configured yet. Please add DB_HOST, DB_PORT, DB_NAME, DB_USER, and DB_PASSWORD in Settings > Secrets.',
      });
      return;
    }
    next();
  });

  // ==========================================
  // AUTHENTICATION ROUTES
  // ==========================================
  app.post('/api/auth/register', async (req, res) => {
    try {
      const email = String(req.body?.email || '').trim().toLowerCase();
      const name = String(req.body?.name || '').trim();
      const password = String(req.body?.password || '');

      if (!email || !email.includes('@')) {
        res.status(400).json({ error: 'Valid email address is required.' });
        return;
      }
      if (!name || name.length < 2) {
        res.status(400).json({ error: 'Display name must be at least 2 characters.' });
        return;
      }
      if (password.length < 8) {
        res.status(400).json({ error: 'Password must be at least 8 characters.' });
        return;
      }

      const existing = await db
        .select({ id: users.id })
        .from(users)
        .where(eq(users.email, email))
        .limit(1);
      if (existing.length > 0) {
        res.status(409).json({ error: 'An account with this email already exists.' });
        return;
      }

      const passwordHash = await hashPassword(password);
      const [created] = await db
        .insert(users)
        .values({ email, name, passwordHash })
        .returning({ id: users.id, email: users.email, name: users.name });

      const { rawToken, expiresAt } = await createSession(created.id);
      setSessionCookie(res, rawToken, expiresAt);

      res.status(201).json({ token: rawToken, user: created });
    } catch (err) {
      console.error('Register error:', err);
      res.status(500).json({ error: 'Failed to create account.' });
    }
  });

  app.post('/api/auth/login', async (req, res) => {
    try {
      const email = String(req.body?.email || '').trim().toLowerCase();
      const password = String(req.body?.password || '');

      if (!email || !password) {
        res.status(400).json({ error: 'Email and password are required.' });
        return;
      }

      const [found] = await db
        .select()
        .from(users)
        .where(eq(users.email, email))
        .limit(1);

      if (!found || !(await verifyPassword(password, found.passwordHash))) {
        res.status(401).json({ error: 'Invalid email or password.' });
        return;
      }

      const { rawToken, expiresAt } = await createSession(found.id);
      setSessionCookie(res, rawToken, expiresAt);

      res.json({
        token: rawToken,
        user: { id: found.id, email: found.email, name: found.name },
      });
    } catch (err) {
      console.error('Login error:', err);
      res.status(500).json({ error: 'Sign in failed.' });
    }
  });

  app.post('/api/auth/logout', async (req, res) => {
    const { token } = await resolveSessionUser(req);
    if (token) {
      await revokeSession(token);
    }
    clearSessionCookie(res);
    res.json({ ok: true });
  });

  app.get('/api/auth/me', async (req, res) => {
    const { user, token } = await resolveSessionUser(req);
    if (!user) {
      res.status(401).json({ error: 'Not authenticated' });
      return;
    }
    res.json({ user, token });
  });

  // ==========================================
  // PROJECTS CRUD
  // ==========================================
  app.get('/api/projects', requireAuth, async (req: AuthenticatedRequest, res) => {
    try {
      const userId = req.user!.id;
      const userProjects = await db
        .select()
        .from(projects)
        .where(eq(projects.userId, userId))
        .orderBy(desc(projects.updatedAt));

      const enriched = await Promise.all(
        userProjects.map(async (proj) => {
          const projImages = await db
            .select({ id: images.id, status: images.status })
            .from(images)
            .where(eq(images.projectId, proj.id))
            .orderBy(desc(images.createdAt));

          const projAnns = await db
            .select({ id: annotations.id })
            .from(annotations)
            .where(eq(annotations.projectId, proj.id));

          const runs = await db
            .select()
            .from(trainingRuns)
            .where(eq(trainingRuns.projectId, proj.id))
            .orderBy(desc(trainingRuns.startedAt))
            .limit(1);

          return {
            ...proj,
            imageCount: projImages.length,
            approvedCount: projImages.filter((i) => i.status === 'approved').length,
            annotationCount: projAnns.length,
            thumbnailImageId: projImages[0]?.id || null,
            latestRun: runs[0] || null,
          };
        })
      );

      res.json({
        projects: enriched,
        storage: getStorageConfigSummary(),
      });
    } catch (err) {
      console.error('List projects error:', err);
      res.status(500).json({ error: 'Failed to load projects' });
    }
  });

  app.post('/api/projects', requireAuth, async (req: AuthenticatedRequest, res) => {
    try {
      const userId = req.user!.id;
      const name = String(req.body?.name || '').trim();
      const taskType =
        req.body?.taskType === 'object-detection'
          ? 'object-detection'
          : 'instance-segmentation';
      const baseModel = String(req.body?.baseModel || 'SAM 3').trim();
      const targetModel = String(req.body?.targetModel || 'YOLOv11n').trim();
      const rawClasses = Array.isArray(req.body?.classes) ? req.body.classes : [];

      if (!name || name.length < 2) {
        res.status(400).json({ error: 'Project name is required.' });
        return;
      }

      const classes: ProjectClassDef[] = rawClasses
        .filter((c: { name?: string }) => c && String(c.name || '').trim())
        .map((c: { name: string; prompt?: string; color?: string }, idx: number) => ({
          id: crypto.randomUUID(),
          name: String(c.name).trim(),
          prompt: String(c.prompt || c.name).trim(),
          color: c.color || DEFAULT_PALETTE[idx % DEFAULT_PALETTE.length],
        }));

      if (classes.length === 0) {
        res.status(400).json({ error: 'Provide at least one object class to detect.' });
        return;
      }

      const slug = `${slugify(name)}-${crypto.randomBytes(2).toString('hex')}`;
      const [created] = await db
        .insert(projects)
        .values({
          userId,
          name,
          slug,
          taskType,
          baseModel,
          targetModel,
          classes,
        })
        .returning();

      res.status(201).json({ project: created });
    } catch (err) {
      console.error('Create project error:', err);
      res.status(500).json({ error: 'Failed to create project' });
    }
  });

  app.get('/api/projects/:projectId', requireAuth, async (req: AuthenticatedRequest, res) => {
    try {
      const proj = await verifyProjectOwnership(
        String(req.params.projectId),
        req.user!.id
      );
      if (!proj) {
        res.status(404).json({ error: 'Project not found' });
        return;
      }

      const [projBatches, projImages, projAnnotations, projVersions, projRuns] =
        await Promise.all([
          db
            .select()
            .from(batches)
            .where(eq(batches.projectId, proj.id))
            .orderBy(desc(batches.createdAt)),
          db
            .select()
            .from(images)
            .where(eq(images.projectId, proj.id))
            .orderBy(asc(images.createdAt), asc(images.id)),
          db
            .select()
            .from(annotations)
            .where(eq(annotations.projectId, proj.id))
            .orderBy(asc(annotations.createdAt)),
          db
            .select()
            .from(datasetVersions)
            .where(eq(datasetVersions.projectId, proj.id))
            .orderBy(desc(datasetVersions.versionNumber)),
          db
            .select()
            .from(trainingRuns)
            .where(eq(trainingRuns.projectId, proj.id))
            .orderBy(desc(trainingRuns.startedAt)),
        ]);

      const widths = projImages.map((i) => i.width).sort((a, b) => a - b);
      const heights = projImages.map((i) => i.height).sort((a, b) => a - b);
      const medianWidth = widths.length ? widths[Math.floor(widths.length / 2)] : 640;
      const medianHeight = heights.length ? heights[Math.floor(heights.length / 2)] : 640;

      const smartPlan = buildSmartPipelinePlan({
        imageCount: projImages.filter((i) => i.status !== 'rejected').length,
        medianWidth,
        medianHeight,
        taskType: proj.taskType,
      });

      res.json({
        project: proj,
        batches: projBatches,
        images: projImages,
        annotations: projAnnotations,
        versions: projVersions,
        trainingRuns: projRuns,
        smartPlan,
        storage: getStorageConfigSummary(),
      });
    } catch (err) {
      console.error('Get project error:', err);
      res.status(500).json({ error: 'Failed to load project workspace' });
    }
  });

  app.patch('/api/projects/:projectId', requireAuth, async (req: AuthenticatedRequest, res) => {
    try {
      const proj = await verifyProjectOwnership(
        String(req.params.projectId),
        req.user!.id
      );
      if (!proj) {
        res.status(404).json({ error: 'Project not found' });
        return;
      }

      const updates: Partial<typeof projects.$inferInsert> = {
        updatedAt: new Date(),
      };
      if (typeof req.body?.name === 'string' && req.body.name.trim()) {
        updates.name = req.body.name.trim();
      }
      if (
        req.body?.taskType === 'object-detection' ||
        req.body?.taskType === 'instance-segmentation'
      ) {
        updates.taskType = req.body.taskType;
      }
      if (typeof req.body?.baseModel === 'string' && req.body.baseModel.trim()) {
        updates.baseModel = req.body.baseModel.trim();
      }
      if (typeof req.body?.targetModel === 'string' && req.body.targetModel.trim()) {
        updates.targetModel = req.body.targetModel.trim();
      }
      if (Array.isArray(req.body?.classes)) {
        const cleanClasses: ProjectClassDef[] = req.body.classes
          .filter((c: { name?: string }) => c && String(c.name || '').trim())
          .map((c: { id?: string; name: string; prompt?: string; color?: string }, idx: number) => ({
            id: c.id || crypto.randomUUID(),
            name: String(c.name).trim(),
            prompt: String(c.prompt || c.name).trim(),
            color: c.color || DEFAULT_PALETTE[idx % DEFAULT_PALETTE.length],
          }));
        if (cleanClasses.length > 0) {
          updates.classes = cleanClasses;
        }
      }

      const [updated] = await db
        .update(projects)
        .set(updates)
        .where(eq(projects.id, proj.id))
        .returning();

      res.json({ project: updated });
    } catch (err) {
      console.error('Update project error:', err);
      res.status(500).json({ error: 'Failed to update project' });
    }
  });

  app.delete('/api/projects/:projectId', requireAuth, async (req: AuthenticatedRequest, res) => {
    try {
      const proj = await verifyProjectOwnership(
        String(req.params.projectId),
        req.user!.id
      );
      if (!proj) {
        res.status(404).json({ error: 'Project not found' });
        return;
      }

      const projImages = await db
        .select()
        .from(images)
        .where(eq(images.projectId, proj.id));
      for (const img of projImages) {
        await deleteStorageObject(img.storageKey, img.storageBucket, img.storageBackend);
        if (img.thumbnailKey) {
          await deleteStorageObject(img.thumbnailKey, img.storageBucket, img.storageBackend).catch(
            () => {}
          );
        }
      }

      await db.delete(projects).where(eq(projects.id, proj.id));
      res.json({ ok: true });
    } catch (err) {
      console.error('Delete project error:', err);
      res.status(500).json({ error: 'Failed to delete project' });
    }
  });

  // ==========================================
  // CHUNKED PER-IMAGE UPLOAD TO RUSTFS
  // ==========================================
  app.post(
    '/api/projects/:projectId/uploads/init',
    requireAuth,
    async (req: AuthenticatedRequest, res) => {
      try {
        const proj = await verifyProjectOwnership(
          String(req.params.projectId),
          req.user!.id
        );
        if (!proj) {
          res.status(404).json({ error: 'Project not found' });
          return;
        }

        const filename = sanitizeFilename(String(req.body?.filename || 'image.jpg'));
        const mimeType = String(req.body?.mimeType || 'image/jpeg');
        const totalSize = Number(req.body?.totalSize || 0);
        const totalChunks = Math.max(1, Number(req.body?.totalChunks || 1));
        const batchName = String(req.body?.batchName || '').trim();
        let batchId = typeof req.body?.batchId === 'string' ? req.body.batchId : '';

        if (!mimeType.startsWith('image/')) {
          res.status(400).json({ error: 'Only image files are allowed.' });
          return;
        }
        if (totalSize <= 0 || totalSize > 30 * 1024 * 1024) {
          res.status(400).json({ error: 'Image file size must be between 1 byte and 30 MB.' });
          return;
        }

        if (!batchId || !isValidUuid(batchId)) {
          const nowLabel = new Date().toLocaleString('en-US', {
            month: '2-digit',
            day: '2-digit',
            year: '2-digit',
            hour: 'numeric',
            minute: '2-digit',
          });
          const [createdBatch] = await db
            .insert(batches)
            .values({
              projectId: proj.id,
              name: batchName || `Uploaded on ${nowLabel}`,
              status: 'ready',
            })
            .returning();
          batchId = createdBatch.id;
        }

        const uploadId = crypto.randomUUID();
        const uploadDir = path.resolve(UPLOAD_TEMP_ROOT, uploadId);
        if (!uploadDir.startsWith(UPLOAD_TEMP_ROOT + path.sep)) {
          res.status(400).json({ error: 'Invalid upload identifier' });
          return;
        }
        await fs.mkdir(uploadDir, { recursive: true });

        pendingUploads.set(uploadId, {
          uploadId,
          userId: req.user!.id,
          projectId: proj.id,
          batchId,
          filename,
          mimeType,
          totalSize,
          totalChunks,
        });

        res.json({ uploadId, batchId });
      } catch (err) {
        console.error('Upload init error:', err);
        res.status(500).json({ error: 'Failed to initialize chunked upload' });
      }
    }
  );

  app.post(
    '/api/uploads/:uploadId/chunk',
    requireAuth,
    express.raw({ type: 'application/octet-stream', limit: '5mb' }),
    async (req: AuthenticatedRequest, res) => {
      try {
        const uploadId = String(req.params.uploadId);
        if (!isValidUuid(uploadId)) {
          res.status(400).json({ error: 'Invalid uploadId' });
          return;
        }
        const meta = pendingUploads.get(uploadId);
        if (!meta || meta.userId !== req.user!.id) {
          res.status(404).json({ error: 'Upload session not found' });
          return;
        }

        const chunkIndex = Number(req.headers['x-chunk-index']);
        if (
          !Number.isInteger(chunkIndex) ||
          chunkIndex < 0 ||
          chunkIndex >= meta.totalChunks
        ) {
          res.status(400).json({ error: 'Invalid chunk index' });
          return;
        }

        const chunkBuf = Buffer.isBuffer(req.body)
          ? req.body
          : Buffer.from(String(req.body?.data || ''), 'base64');

        const uploadDir = path.resolve(UPLOAD_TEMP_ROOT, uploadId);
        const chunkPath = path.resolve(uploadDir, `chunk_${chunkIndex}`);
        if (!chunkPath.startsWith(uploadDir + path.sep)) {
          res.status(400).json({ error: 'Invalid chunk path' });
          return;
        }

        await fs.writeFile(chunkPath, chunkBuf);
        res.json({ ok: true, chunkIndex });
      } catch (err) {
        console.error('Upload chunk error:', err);
        res.status(500).json({ error: 'Failed to store image chunk' });
      }
    }
  );

  app.post(
    '/api/uploads/:uploadId/complete',
    requireAuth,
    async (req: AuthenticatedRequest, res) => {
      const uploadId = String(req.params.uploadId);
      if (!isValidUuid(uploadId)) {
        res.status(400).json({ error: 'Invalid uploadId' });
        return;
      }
      const meta = pendingUploads.get(uploadId);
      if (!meta || meta.userId !== req.user!.id) {
        res.status(404).json({ error: 'Upload session not found' });
        return;
      }

      const uploadDir = path.resolve(UPLOAD_TEMP_ROOT, uploadId);
      try {
        const buffers: Buffer[] = [];
        for (let i = 0; i < meta.totalChunks; i++) {
          const chunkPath = path.resolve(uploadDir, `chunk_${i}`);
          if (!chunkPath.startsWith(uploadDir + path.sep)) {
            throw new Error('Invalid chunk path');
          }
          buffers.push(await fs.readFile(chunkPath));
        }

        const fullBuffer = Buffer.concat(buffers);
        let width = 640;
        let height = 640;
        let thumbBuffer: Buffer | null = null;
        try {
          const thumbResult = await generateThumbnailWebp(fullBuffer);
          width = thumbResult.orientedWidth;
          height = thumbResult.orientedHeight;
          thumbBuffer = thumbResult.buffer;
        } catch (thumbErr) {
          console.warn('Thumbnail generation fallback:', thumbErr);
          const fallbackMeta = await sharp(fullBuffer).metadata().catch(() => null);
          const swap = Boolean(fallbackMeta?.orientation && fallbackMeta.orientation >= 5);
          width = (swap ? fallbackMeta?.height : fallbackMeta?.width) || 640;
          height = (swap ? fallbackMeta?.width : fallbackMeta?.height) || 640;
        }

        const existingImages = await db
          .select({ id: images.id })
          .from(images)
          .where(eq(images.projectId, meta.projectId));

        const idx = existingImages.length;
        const mod = idx % 10;
        const split = mod < 7 ? 'train' : mod < 9 ? 'valid' : 'test';

        const imageId = crypto.randomUUID();
        const storageKey = `projects/${meta.projectId}/raw/${imageId}_${meta.filename}`;
        const stored = await putStorageObject(storageKey, fullBuffer, meta.mimeType);

        let thumbnailKey: string | null = null;
        if (thumbBuffer) {
          const targetThumbKey = `projects/${meta.projectId}/thumbnails/${imageId}.webp`;
          const storedThumb = await putStorageObject(
            targetThumbKey,
            thumbBuffer,
            'image/webp'
          ).catch((err) => {
            console.warn('Thumbnail upload warning:', err);
            return null;
          });
          if (storedThumb) {
            thumbnailKey = storedThumb.key;
          }
        }

        const [createdImage] = await db
          .insert(images)
          .values({
            id: imageId,
            projectId: meta.projectId,
            batchId: meta.batchId,
            filename: meta.filename,
            mimeType: meta.mimeType,
            sizeBytes: fullBuffer.length,
            width,
            height,
            storageKey: stored.key,
            storageBucket: stored.bucket,
            storageBackend: stored.backend,
            thumbnailKey,
            status: 'unannotated',
            split,
            labeledBy: 'manual',
          })
          .returning();

        await db
          .update(projects)
          .set({ updatedAt: new Date() })
          .where(eq(projects.id, meta.projectId));

        res.status(201).json({ image: createdImage });
      } catch (err) {
        console.error('Upload complete error:', err);
        res.status(500).json({
          error:
            err instanceof Error
              ? err.message
              : 'Failed to assemble uploaded image',
        });
      } finally {
        pendingUploads.delete(uploadId);
        await fs.rm(uploadDir, { recursive: true, force: true }).catch(() => {});
      }
    }
  );

  app.get('/api/images/:imageId/file', requireAuth, async (req: AuthenticatedRequest, res) => {
    try {
      const imageId = String(req.params.imageId);
      if (!isValidUuid(imageId)) {
        res.status(400).json({ error: 'Invalid image ID' });
        return;
      }

      const [img] = await db
        .select()
        .from(images)
        .where(eq(images.id, imageId))
        .limit(1);
      if (!img) {
        res.status(404).json({ error: 'Image not found' });
        return;
      }

      const proj = await verifyProjectOwnership(img.projectId, req.user!.id);
      if (!proj) {
        res.status(403).json({ error: 'Forbidden' });
        return;
      }

      const buf = await getStorageObject(img.storageKey, img.storageBucket, img.storageBackend);
      res.setHeader('Content-Type', img.mimeType || 'image/jpeg');
      res.setHeader('Cache-Control', 'private, max-age=3600');
      res.send(buf);
    } catch (err) {
      if (isStorageNotFoundError(err)) {
        res.status(404).json({ error: 'Image file could not be loaded from storage' });
        return;
      }
      console.error('Serve image error:', err);
      res.status(500).json({ error: 'Failed to load image file from storage' });
    }
  });

  app.get('/api/images/:imageId/thumbnail', requireAuth, async (req: AuthenticatedRequest, res) => {
    try {
      const imageId = String(req.params.imageId);
      if (!isValidUuid(imageId)) {
        res.status(400).json({ error: 'Invalid image ID' });
        return;
      }

      const [img] = await db
        .select()
        .from(images)
        .where(eq(images.id, imageId))
        .limit(1);
      if (!img) {
        res.status(404).json({ error: 'Image not found' });
        return;
      }

      const proj = await verifyProjectOwnership(img.projectId, req.user!.id);
      if (!proj) {
        res.status(403).json({ error: 'Forbidden' });
        return;
      }

      if (img.thumbnailKey) {
        try {
          const cachedThumb = await getStorageObject(
            img.thumbnailKey,
            img.storageBucket,
            img.storageBackend
          );
          res.setHeader('Content-Type', 'image/webp');
          res.setHeader('Cache-Control', 'private, max-age=86400');
          res.send(cachedThumb);
          return;
        } catch {
          // Thumbnail missing in storage; lazily regenerate below.
        }
      }

      let job = inflightThumbnailJobs.get(imageId);
      if (!job) {
        job = (async () => {
          const fullBuf = await getStorageObject(
            img.storageKey,
            img.storageBucket,
            img.storageBackend
          );
          const { buffer, orientedWidth, orientedHeight } =
            await generateThumbnailWebp(fullBuf);
          const targetThumbKey = `projects/${img.projectId}/thumbnails/${img.id}.webp`;
          const storedThumb = await putStorageObject(
            targetThumbKey,
            buffer,
            'image/webp'
          ).catch(() => null);
          if (storedThumb) {
            await db
              .update(images)
              .set({
                thumbnailKey: storedThumb.key,
                width: orientedWidth,
                height: orientedHeight,
              })
              .where(eq(images.id, img.id))
              .catch(() => {});
          }
          return buffer;
        })().finally(() => {
          inflightThumbnailJobs.delete(imageId);
        });
        inflightThumbnailJobs.set(imageId, job);
      }

      const thumbBuf = await job;
      res.setHeader('Content-Type', 'image/webp');
      res.setHeader('Cache-Control', 'private, max-age=86400');
      res.send(thumbBuf);
    } catch (err) {
      if (isStorageNotFoundError(err)) {
        res.status(404).json({ error: 'Image thumbnail could not be loaded from storage' });
        return;
      }
      console.error('Serve image thumbnail error:', err);
      res.status(500).json({ error: 'Failed to load image thumbnail from storage' });
    }
  });

  app.delete('/api/images/:imageId', requireAuth, async (req: AuthenticatedRequest, res) => {
    try {
      const imageId = String(req.params.imageId);
      if (!isValidUuid(imageId)) {
        res.status(400).json({ error: 'Invalid image ID' });
        return;
      }

      const [img] = await db
        .select()
        .from(images)
        .where(eq(images.id, imageId))
        .limit(1);
      if (!img) {
        res.status(404).json({ error: 'Image not found' });
        return;
      }

      const proj = await verifyProjectOwnership(img.projectId, req.user!.id);
      if (!proj) {
        res.status(403).json({ error: 'Forbidden' });
        return;
      }

      await deleteStorageObject(img.storageKey, img.storageBucket, img.storageBackend);
      if (img.thumbnailKey) {
        await deleteStorageObject(img.thumbnailKey, img.storageBucket, img.storageBackend).catch(
          () => {}
        );
      }
      await db.delete(images).where(eq(images.id, img.id));
      res.json({ ok: true });
    } catch (err) {
      console.error('Delete image error:', err);
      res.status(500).json({ error: 'Failed to delete image' });
    }
  });

  // ==========================================
  // AUTODISTILL & MANUAL ANNOTATION ROUTES
  // ==========================================
  app.post(
    '/api/projects/:projectId/autodistill',
    requireAuth,
    async (req: AuthenticatedRequest, res) => {
      try {
        const proj = await verifyProjectOwnership(
          String(req.params.projectId),
          req.user!.id
        );
        if (!proj) {
          res.status(404).json({ error: 'Project not found' });
          return;
        }

        const requestedImageIds: string[] = Array.isArray(req.body?.imageIds)
          ? req.body.imageIds.filter((id: string) => isValidUuid(id))
          : [];
        const autoApprove = Boolean(req.body?.autoApprove);
        const forceReprocess = Boolean(req.body?.forceReprocess);
        // Default skipProcessed to true unless caller explicitly requests forceReprocess or skipProcessed: false
        const skipProcessed =
          forceReprocess
            ? false
            : typeof req.body?.skipProcessed === 'boolean'
            ? req.body.skipProcessed
            : true;
        const overrideClasses = Array.isArray(req.body?.classes)
          ? (req.body.classes as ProjectClassDef[])
          : proj.classes;

        if (overrideClasses.length === 0) {
          res.status(400).json({ error: 'Add at least one class & prompt before running Autodistill.' });
          return;
        }

        // Persist updated class prompts if provided
        if (Array.isArray(req.body?.classes) && overrideClasses.length > 0) {
          await db
            .update(projects)
            .set({ classes: overrideClasses, updatedAt: new Date() })
            .where(eq(projects.id, proj.id));
        }

        let targetImages = await db
          .select()
          .from(images)
          .where(eq(images.projectId, proj.id))
          .orderBy(asc(images.createdAt), asc(images.id));

        if (requestedImageIds.length > 0) {
          const reqSet = new Set(requestedImageIds);
          targetImages = targetImages.filter((i) => reqSet.has(i.id));
        }

        if (targetImages.length === 0) {
          res.status(400).json({ error: 'No images found to auto-label.' });
          return;
        }

        const skippedIds: string[] = [];
        if (skipProcessed) {
          const targetIds = targetImages.map((i) => i.id);
          const existingAnns = await db
            .select({ imageId: annotations.imageId })
            .from(annotations)
            .where(
              and(
                eq(annotations.projectId, proj.id),
                inArray(annotations.imageId, targetIds)
              )
            );
          const annotatedSet = new Set(existingAnns.map((a) => a.imageId));
          targetImages = targetImages.filter((img) => {
            const alreadyProcessed =
              img.status !== 'unannotated' || annotatedSet.has(img.id);
            if (alreadyProcessed) {
              skippedIds.push(img.id);
              return false;
            }
            return true;
          });
        }

        if (targetImages.length === 0) {
          res.json({
            ok: true,
            skipped: skippedIds.length,
            skippedIds,
            results: [],
            message: 'All selected images are already processed.',
          });
          return;
        }

        const loadedImages: Array<{
          row: (typeof targetImages)[number];
          buffer: Buffer;
        }> = [];
        for (const img of targetImages) {
          try {
            const buf = await getStorageObject(
              img.storageKey,
              img.storageBucket,
              img.storageBackend
            );
            loadedImages.push({ row: img, buffer: buf });
          } catch (loadErr) {
            if (isStorageNotFoundError(loadErr)) {
              res.status(404).json({
                error: `Source image "${img.filename}" is missing from storage (${img.storageBackend}). Please re-upload it or delete missing images first.`,
              });
              return;
            }
            throw loadErr;
          }
        }

        const thresholdRaw = Number(req.body?.threshold);
        const threshold = Number.isFinite(thresholdRaw)
          ? Math.max(0.12, Math.min(0.85, thresholdRaw))
          : 0.28;

        const batchOutputs = await runAutodistillBatch({
          images: loadedImages.map((item) => ({
            imageId: item.row.id,
            imageBuffer: item.buffer,
            mimeType: item.row.mimeType,
          })),
          classes: overrideClasses,
          taskType: proj.taskType,
          baseModel: proj.baseModel,
          threshold,
        });

        const outputById = new Map(
          batchOutputs.map((o) => [o.imageId, o.detections])
        );
        const engineUsed =
          batchOutputs[0]?.engine ||
          (proj.taskType === 'object-detection'
            ? 'Grounding DINO (ONNX)'
            : 'Grounding DINO + SlimSAM (ONNX)');
        const results: Array<{ imageId: string; filename: string; detections: number }> = [];

        for (const { row: img } of loadedImages) {
          const detections = outputById.get(img.id) || [];

          // Replace previous annotations only when re-processing is allowed or image has none
          await db
            .delete(annotations)
            .where(eq(annotations.imageId, img.id));

          if (detections.length > 0) {
            await db.insert(annotations).values(
              detections.map((d) => ({
                imageId: img.id,
                projectId: proj.id,
                className: d.className,
                classId: d.classId,
                type: proj.taskType === 'instance-segmentation' ? 'polygon' : 'bbox',
                x: d.x,
                y: d.y,
                w: d.w,
                h: d.h,
                points: d.points,
                confidence: d.confidence,
                source: 'autodistill',
              }))
            );
          }

          await db
            .update(images)
            .set({
              status: autoApprove ? 'approved' : 'todo',
              labeledBy: 'autodistill',
            })
            .where(eq(images.id, img.id));

          results.push({
            imageId: img.id,
            filename: img.filename,
            detections: detections.length,
          });
        }

        res.json({
          ok: true,
          engine: engineUsed,
          skipped: skippedIds.length,
          skippedIds,
          results,
        });
      } catch (err) {
        console.error('Autodistill batch error:', err);
        res.status(500).json({
          error:
            err instanceof Error
              ? err.message
              : 'Autodistill inference failed',
        });
      }
    }
  );

  app.post(
    '/api/images/:imageId/autodistill',
    requireAuth,
    async (req: AuthenticatedRequest, res) => {
      try {
        const imageId = String(req.params.imageId);
        if (!isValidUuid(imageId)) {
          res.status(400).json({ error: 'Invalid image ID' });
          return;
        }
        const [img] = await db
          .select()
          .from(images)
          .where(eq(images.id, imageId))
          .limit(1);
        if (!img) {
          res.status(404).json({ error: 'Image not found' });
          return;
        }
        const proj = await verifyProjectOwnership(img.projectId, req.user!.id);
        if (!proj) {
          res.status(403).json({ error: 'Forbidden' });
          return;
        }

        const thresholdRaw = Number(req.body?.threshold);
        const threshold = Number.isFinite(thresholdRaw)
          ? Math.max(0.12, Math.min(0.85, thresholdRaw))
          : 0.28;

        let buf: Buffer;
        try {
          buf = await getStorageObject(img.storageKey, img.storageBucket, img.storageBackend);
        } catch (loadErr) {
          if (isStorageNotFoundError(loadErr)) {
            res.status(404).json({
              error: `Source image "${img.filename}" is missing from storage (${img.storageBackend}). Please re-upload it first.`,
            });
            return;
          }
          throw loadErr;
        }
        const detections = await runAutodistillOnImage({
          imageBuffer: buf,
          mimeType: img.mimeType,
          classes: proj.classes,
          taskType: proj.taskType,
          baseModel: proj.baseModel,
          threshold,
        });

        await db.delete(annotations).where(eq(annotations.imageId, img.id));
        let inserted: Array<typeof annotations.$inferSelect> = [];
        if (detections.length > 0) {
          inserted = await db
            .insert(annotations)
            .values(
              detections.map((d) => ({
                imageId: img.id,
                projectId: proj.id,
                className: d.className,
                classId: d.classId,
                type: proj.taskType === 'instance-segmentation' ? 'polygon' : 'bbox',
                x: d.x,
                y: d.y,
                w: d.w,
                h: d.h,
                points: d.points,
                confidence: d.confidence,
                source: 'autodistill',
              }))
            )
            .returning();
        }

        await db
          .update(images)
          .set({ labeledBy: 'autodistill', status: img.status === 'unannotated' ? 'todo' : img.status })
          .where(eq(images.id, img.id));

        res.json({ annotations: inserted });
      } catch (err) {
        console.error('Single image autodistill error:', err);
        res.status(500).json({
          error: err instanceof Error ? err.message : 'AI object detection failed',
        });
      }
    }
  );

  app.put(
    '/api/images/:imageId/annotations',
    requireAuth,
    async (req: AuthenticatedRequest, res) => {
      try {
        const imageId = String(req.params.imageId);
        if (!isValidUuid(imageId)) {
          res.status(400).json({ error: 'Invalid image ID' });
          return;
        }
        const [img] = await db
          .select()
          .from(images)
          .where(eq(images.id, imageId))
          .limit(1);
        if (!img) {
          res.status(404).json({ error: 'Image not found' });
          return;
        }
        const proj = await verifyProjectOwnership(img.projectId, req.user!.id);
        if (!proj) {
          res.status(403).json({ error: 'Forbidden' });
          return;
        }

        const incoming = Array.isArray(req.body?.annotations) ? req.body.annotations : [];
        const newStatus =
          typeof req.body?.status === 'string' &&
          ['unannotated', 'todo', 'approved', 'rejected'].includes(req.body.status)
            ? req.body.status
            : img.status;

        await db.delete(annotations).where(eq(annotations.imageId, img.id));

        let saved: Array<typeof annotations.$inferSelect> = [];
        if (incoming.length > 0) {
          const rowsToInsert = incoming.map(
            (a: {
              className: string;
              classId?: number;
              type?: string;
              x: number;
              y: number;
              w: number;
              h: number;
              points?: PolygonPoint[];
              confidence?: number;
              source?: string;
            }) => {
              const clsIdx = proj.classes.findIndex((c) => c.name === a.className);
              return {
                imageId: img.id,
                projectId: proj.id,
                className: a.className || proj.classes[0]?.name || 'object',
                classId: clsIdx >= 0 ? clsIdx : Number(a.classId || 0),
                type: a.type === 'bbox' ? 'bbox' : 'polygon',
                x: Math.max(0, Math.min(1, Number(a.x || 0))),
                y: Math.max(0, Math.min(1, Number(a.y || 0))),
                w: Math.max(0.005, Math.min(1, Number(a.w || 0.05))),
                h: Math.max(0.005, Math.min(1, Number(a.h || 0.05))),
                points: Array.isArray(a.points) ? a.points : [],
                confidence: Number(a.confidence ?? 1.0),
                source: a.source === 'autodistill' ? 'autodistill' : 'manual',
              };
            }
          );
          saved = await db.insert(annotations).values(rowsToInsert).returning();
        }

        const [updatedImg] = await db
          .update(images)
          .set({ status: newStatus })
          .where(eq(images.id, img.id))
          .returning();

        res.json({ image: updatedImg, annotations: saved });
      } catch (err) {
        console.error('Save annotations error:', err);
        res.status(500).json({ error: 'Failed to save manual annotations' });
      }
    }
  );

  app.patch(
    '/api/images/:imageId/status',
    requireAuth,
    async (req: AuthenticatedRequest, res) => {
      try {
        const imageId = String(req.params.imageId);
        if (!isValidUuid(imageId)) {
          res.status(400).json({ error: 'Invalid image ID' });
          return;
        }
        const [img] = await db
          .select()
          .from(images)
          .where(eq(images.id, imageId))
          .limit(1);
        if (!img) {
          res.status(404).json({ error: 'Image not found' });
          return;
        }
        const proj = await verifyProjectOwnership(img.projectId, req.user!.id);
        if (!proj) {
          res.status(403).json({ error: 'Forbidden' });
          return;
        }

        const updates: Partial<typeof images.$inferInsert> = {};
        if (
          typeof req.body?.status === 'string' &&
          ['unannotated', 'todo', 'approved', 'rejected'].includes(req.body.status)
        ) {
          updates.status = req.body.status;
        }
        if (
          typeof req.body?.split === 'string' &&
          ['train', 'valid', 'test'].includes(req.body.split)
        ) {
          updates.split = req.body.split;
        }

        const [updated] = await db
          .update(images)
          .set(updates)
          .where(eq(images.id, img.id))
          .returning();

        res.json({ image: updated });
      } catch (err) {
        console.error('Update image status error:', err);
        res.status(500).json({ error: 'Failed to update image status' });
      }
    }
  );

  app.post(
    '/api/projects/:projectId/images/bulk-status',
    requireAuth,
    async (req: AuthenticatedRequest, res) => {
      try {
        const proj = await verifyProjectOwnership(
          String(req.params.projectId),
          req.user!.id
        );
        if (!proj) {
          res.status(404).json({ error: 'Project not found' });
          return;
        }

        const status = String(req.body?.status || '');
        if (!['unannotated', 'todo', 'approved', 'rejected'].includes(status)) {
          res.status(400).json({ error: 'Invalid status' });
          return;
        }

        const ids: string[] = Array.isArray(req.body?.imageIds)
          ? req.body.imageIds.filter((id: string) => isValidUuid(id))
          : [];

        if (ids.length > 0) {
          await db
            .update(images)
            .set({ status })
            .where(and(eq(images.projectId, proj.id), inArray(images.id, ids)));
        } else {
          await db
            .update(images)
            .set({ status })
            .where(eq(images.projectId, proj.id));
        }

        res.json({ ok: true });
      } catch (err) {
        console.error('Bulk status error:', err);
        res.status(500).json({ error: 'Bulk update failed' });
      }
    }
  );

  app.post(
    '/api/projects/:projectId/images/bulk-delete',
    requireAuth,
    async (req: AuthenticatedRequest, res) => {
      try {
        const proj = await verifyProjectOwnership(
          String(req.params.projectId),
          req.user!.id
        );
        if (!proj) {
          res.status(404).json({ error: 'Project not found' });
          return;
        }

        const deleteAll = Boolean(req.body?.deleteAll);
        const ids: string[] = Array.isArray(req.body?.imageIds)
          ? req.body.imageIds.filter((id: string) => isValidUuid(id))
          : [];

        if (!deleteAll && ids.length === 0) {
          res.status(400).json({ error: 'Select at least one image to delete' });
          return;
        }

        const toDelete = deleteAll
          ? await db
              .select()
              .from(images)
              .where(eq(images.projectId, proj.id))
          : await db
              .select()
              .from(images)
              .where(and(eq(images.projectId, proj.id), inArray(images.id, ids)));

        // Remove storage files in small parallel batches; ignore already-missing objects
        const STORAGE_BATCH = 6;
        for (let i = 0; i < toDelete.length; i += STORAGE_BATCH) {
          const slice = toDelete.slice(i, i + STORAGE_BATCH);
          await Promise.all(
            slice.map(async (img) => {
              await deleteStorageObject(
                img.storageKey,
                img.storageBucket,
                img.storageBackend
              ).catch(() => {});
              if (img.thumbnailKey) {
                await deleteStorageObject(
                  img.thumbnailKey,
                  img.storageBucket,
                  img.storageBackend
                ).catch(() => {});
              }
            })
          );
        }

        if (toDelete.length > 0) {
          const deleteIds = toDelete.map((img) => img.id);
          await db
            .delete(images)
            .where(and(eq(images.projectId, proj.id), inArray(images.id, deleteIds)));
        }

        res.json({ ok: true, deleted: toDelete.length });
      } catch (err) {
        console.error('Bulk delete images error:', err);
        res.status(500).json({ error: 'Failed to delete images' });
      }
    }
  );

  app.post(
    '/api/projects/:projectId/images/bulk-clear-annotations',
    requireAuth,
    async (req: AuthenticatedRequest, res) => {
      try {
        const proj = await verifyProjectOwnership(
          String(req.params.projectId),
          req.user!.id
        );
        if (!proj) {
          res.status(404).json({ error: 'Project not found' });
          return;
        }

        const clearAll = Boolean(req.body?.clearAll);
        const ids: string[] = Array.isArray(req.body?.imageIds)
          ? req.body.imageIds.filter((id: string) => isValidUuid(id))
          : [];

        if (!clearAll && ids.length === 0) {
          res.status(400).json({ error: 'Select at least one image to reset' });
          return;
        }

        if (clearAll) {
          await db
            .delete(annotations)
            .where(eq(annotations.projectId, proj.id));
          const updated = await db
            .update(images)
            .set({ status: 'unannotated', labeledBy: 'manual' })
            .where(eq(images.projectId, proj.id))
            .returning({ id: images.id });
          res.json({ ok: true, reset: updated.length });
          return;
        }

        await db
          .delete(annotations)
          .where(
            and(eq(annotations.projectId, proj.id), inArray(annotations.imageId, ids))
          );
        const updated = await db
          .update(images)
          .set({ status: 'unannotated', labeledBy: 'manual' })
          .where(and(eq(images.projectId, proj.id), inArray(images.id, ids)))
          .returning({ id: images.id });

        res.json({ ok: true, reset: updated.length });
      } catch (err) {
        console.error('Bulk clear annotations error:', err);
        res.status(500).json({ error: 'Failed to clear annotations' });
      }
    }
  );

  // ==========================================
  // DATASET HEALTH CHECK
  // ==========================================
  app.get(
    '/api/projects/:projectId/health',
    requireAuth,
    async (req: AuthenticatedRequest, res) => {
      try {
        const proj = await verifyProjectOwnership(
          String(req.params.projectId),
          req.user!.id
        );
        if (!proj) {
          res.status(404).json({ error: 'Project not found' });
          return;
        }

        const projImages = await db
          .select()
          .from(images)
          .where(eq(images.projectId, proj.id));
        const projAnns = await db
          .select()
          .from(annotations)
          .where(eq(annotations.projectId, proj.id));

        const annsPerImg = new Map<string, number>();
        const classCounts = new Map<string, number>();
        for (const cls of proj.classes) {
          classCounts.set(cls.name, 0);
        }
        for (const ann of projAnns) {
          annsPerImg.set(ann.imageId, (annsPerImg.get(ann.imageId) || 0) + 1);
          classCounts.set(ann.className, (classCounts.get(ann.className) || 0) + 1);
        }

        const missingAnnotations = projImages.filter(
          (i) => (annsPerImg.get(i.id) || 0) === 0
        ).length;
        const mps = projImages.map((i) => (i.width * i.height) / 1_000_000);
        const avgMp = mps.length
          ? mps.reduce((sum, v) => sum + v, 0) / mps.length
          : 0;
        const minMp = mps.length ? Math.min(...mps) : 0;
        const maxMp = mps.length ? Math.max(...mps) : 0;

        const widths = projImages.map((i) => i.width).sort((a, b) => a - b);
        const heights = projImages.map((i) => i.height).sort((a, b) => a - b);
        const medianWidth = widths.length ? widths[Math.floor(widths.length / 2)] : 0;
        const medianHeight = heights.length ? heights[Math.floor(heights.length / 2)] : 0;

        const sizeDistribution = { small: 0, medium: 0, large: 0, jumbo: 0 };
        for (const img of projImages) {
          const maxDim = Math.max(img.width, img.height);
          if (maxDim < 400) sizeDistribution.small++;
          else if (maxDim < 800) sizeDistribution.medium++;
          else if (maxDim <= 1024) sizeDistribution.large++;
          else sizeDistribution.jumbo++;
        }

        const classBalance = Array.from(classCounts.entries())
          .map(([name, count]) => ({ name, count }))
          .sort((a, b) => b.count - a.count);

        res.json({
          totalImages: projImages.length,
          totalAnnotations: projAnns.length,
          avgPerImage: projImages.length
            ? Number((projAnns.length / projImages.length).toFixed(1))
            : 0,
          missingAnnotations,
          nullExamples: projImages.filter((i) => i.status === 'rejected').length,
          avgMegapixels: Number(avgMp.toFixed(2)),
          minMegapixels: Number(minMp.toFixed(2)),
          maxMegapixels: Number(maxMp.toFixed(2)),
          medianWidth,
          medianHeight,
          classBalance,
          sizeDistribution,
          dimensions: projImages.slice(0, 100).map((i) => ({
            id: i.id,
            filename: i.filename,
            width: i.width,
            height: i.height,
          })),
        });
      } catch (err) {
        console.error('Health check error:', err);
        res.status(500).json({ error: 'Failed to compute dataset health check' });
      }
    }
  );

  // ==========================================
  // SMART VERSIONING & TRAINING PIPELINE
  // ==========================================
  app.post(
    '/api/projects/:projectId/train',
    requireAuth,
    async (req: AuthenticatedRequest, res) => {
      try {
        const proj = await verifyProjectOwnership(
          String(req.params.projectId),
          req.user!.id
        );
        if (!proj) {
          res.status(404).json({ error: 'Project not found' });
          return;
        }

        const targetModel = String(req.body?.targetModel || proj.targetModel).trim();
        const totalEpochs = Math.max(
          20,
          Math.min(180, Number(req.body?.epochs || 50))
        );

        const projImages = await db
          .select()
          .from(images)
          .where(eq(images.projectId, proj.id));
        const usableImages = projImages.filter((i) => i.status !== 'rejected');

        if (usableImages.length === 0) {
          res.status(400).json({ error: 'Upload at least 1 image before training.' });
          return;
        }

        if (targetModel !== proj.targetModel) {
          await db
            .update(projects)
            .set({ targetModel, updatedAt: new Date() })
            .where(eq(projects.id, proj.id));
        }

        const existingVersions = await db
          .select()
          .from(datasetVersions)
          .where(eq(datasetVersions.projectId, proj.id));
        const versionNumber =
          existingVersions.reduce((max, v) => Math.max(max, v.versionNumber), 0) + 1;

        const widths = usableImages.map((i) => i.width).sort((a, b) => a - b);
        const heights = usableImages.map((i) => i.height).sort((a, b) => a - b);
        const medianWidth = widths[Math.floor(widths.length / 2)] || 640;
        const medianHeight = heights[Math.floor(heights.length / 2)] || 640;

        const canOverrideToBox =
          proj.taskType === 'instance-segmentation' &&
          proj.baseModel.toLowerCase().trim() !== 'grounding dino';
        const trainTaskType =
          canOverrideToBox && req.body?.trainTaskType === 'object-detection'
            ? 'object-detection'
            : proj.taskType;

        const plan = resolvePipelinePlan({
          imageCount: usableImages.length,
          medianWidth,
          medianHeight,
          taskType: trainTaskType,
          preprocessingOverride: req.body?.preprocessing,
          augmentationOverride: req.body?.augmentation,
          multiplierOverride: req.body?.multiplier,
        });

        // Compute effective split counts factoring Filter Null and Tile if enabled
        const filterNullEnabled = plan.preprocessing.some(
          (p) => p.id === 'filter-null' && p.enabled !== false
        );
        const tilePrep = plan.preprocessing.find(
          (p) => p.id === 'tile' && p.enabled !== false
        );
        const tileFactor = tilePrep
          ? Math.max(1, Number(tilePrep.params?.tileRows ?? 2)) *
            Math.max(1, Number(tilePrep.params?.tileCols ?? 2))
          : 1;

        let filteredImages = usableImages;
        if (filterNullEnabled) {
          const projAnns = await db
            .select({ imageId: annotations.imageId })
            .from(annotations)
            .where(eq(annotations.projectId, proj.id));
          const annotatedSet = new Set(projAnns.map((a) => a.imageId));
          filteredImages = usableImages.filter((i) => annotatedSet.has(i.id));
          if (filteredImages.length === 0) {
            res.status(400).json({
              error: 'Filter Null removed all images because none have annotations yet.',
            });
            return;
          }
        }

        const trainCount = filteredImages.filter((i) => i.split === 'train').length * tileFactor;
        const validCount = filteredImages.filter((i) => i.split === 'valid').length * tileFactor;
        const testCount = filteredImages.filter((i) => i.split === 'test').length * tileFactor;
        const totalAugmentedImages =
          trainCount * plan.multiplier + validCount + testCount;

        const requestedName =
          typeof req.body?.versionName === 'string' && req.body.versionName.trim()
            ? req.body.versionName.trim().slice(0, 64)
            : '';
        const versionLabel =
          requestedName || new Date().toISOString().slice(0, 16).replace('T', ' ');

        const batchRaw = Number(req.body?.batchSize);
        const batchSize =
          Number.isFinite(batchRaw) && batchRaw > 0
            ? Math.max(1, Math.min(64, Math.round(batchRaw)))
            : 0;
        const imgszRaw = Number(req.body?.imgsz);
        const imgsz =
          Number.isFinite(imgszRaw) && imgszRaw >= 256
            ? Math.max(256, Math.min(1280, Math.round(imgszRaw)))
            : undefined;

        const [version] = await db
          .insert(datasetVersions)
          .values({
            projectId: proj.id,
            versionNumber,
            name: versionLabel,
            trainCount,
            validCount,
            testCount,
            totalAugmentedImages,
            preprocessingConfig: plan.preprocessing,
            augmentationConfig: plan.augmentation,
          })
          .returning();

        const [run] = await db
          .insert(trainingRuns)
          .values({
            projectId: proj.id,
            versionId: version.id,
            targetModel,
            baseModel: proj.baseModel,
            taskType: trainTaskType,
            status: 'queued',
            currentEpoch: 0,
            totalEpochs,
          })
          .returning();

        // Start async real Sharp preprocessing + RustFS artifact write + training loop
        void runSmartTrainingPipeline({
          projectId: proj.id,
          versionId: version.id,
          runId: run.id,
          imgsz,
          batchSize,
        });

        res.status(201).json({ version, trainingRun: run });
      } catch (err) {
        console.error('Start training error:', err);
        res.status(500).json({ error: 'Failed to start training pipeline' });
      }
    }
  );

  app.get(
    '/api/training-runs/:runId',
    requireAuth,
    async (req: AuthenticatedRequest, res) => {
      try {
        const runId = String(req.params.runId);
        if (!isValidUuid(runId)) {
          res.status(400).json({ error: 'Invalid training run ID' });
          return;
        }
        const [run] = await db
          .select()
          .from(trainingRuns)
          .where(eq(trainingRuns.id, runId))
          .limit(1);
        if (!run) {
          res.status(404).json({ error: 'Training run not found' });
          return;
        }

        const proj = await verifyProjectOwnership(run.projectId, req.user!.id);
        if (!proj) {
          res.status(403).json({ error: 'Forbidden' });
          return;
        }

        const epochs = await db
          .select()
          .from(trainingEpochs)
          .where(eq(trainingEpochs.runId, run.id))
          .orderBy(asc(trainingEpochs.epoch));

        const isActive = isTrainingRunActive(run.id);
        const hasLocalCheckpoint = await hasLocalTrainingCheckpoint(run.id);
        const canResume =
          !isActive &&
          run.status !== 'completed' &&
          run.currentEpoch < run.totalEpochs &&
          (Boolean(run.checkpointKey) || hasLocalCheckpoint || run.status === 'failed' || run.status === 'terminated');

        res.json({
          trainingRun: {
            ...run,
            isActive,
            hasLocalCheckpoint,
            canResume,
          },
          epochs,
        });
      } catch (err) {
        console.error('Get training run error:', err);
        res.status(500).json({ error: 'Failed to load training report' });
      }
    }
  );

  app.post(
    '/api/training-runs/:runId/terminate',
    requireAuth,
    async (req: AuthenticatedRequest, res) => {
      try {
        const runId = String(req.params.runId);
        if (!isValidUuid(runId)) {
          res.status(400).json({ error: 'Invalid training run ID' });
          return;
        }
        const [run] = await db
          .select()
          .from(trainingRuns)
          .where(eq(trainingRuns.id, runId))
          .limit(1);
        if (!run) {
          res.status(404).json({ error: 'Training run not found' });
          return;
        }
        const proj = await verifyProjectOwnership(run.projectId, req.user!.id);
        if (!proj) {
          res.status(403).json({ error: 'Forbidden' });
          return;
        }

        const result = await terminateTrainingRun(run.id);
        const [updated] = await db
          .select()
          .from(trainingRuns)
          .where(eq(trainingRuns.id, run.id))
          .limit(1);

        res.json({
          ...result,
          trainingRun: updated
            ? {
                ...updated,
                isActive: isTrainingRunActive(updated.id),
                hasLocalCheckpoint: await hasLocalTrainingCheckpoint(updated.id),
              }
            : null,
        });
      } catch (err) {
        console.error('Terminate training error:', err);
        res.status(500).json({
          error: err instanceof Error ? err.message : 'Failed to terminate training',
        });
      }
    }
  );

  app.post(
    '/api/training-runs/:runId/resume',
    requireAuth,
    async (req: AuthenticatedRequest, res) => {
      try {
        const runId = String(req.params.runId);
        if (!isValidUuid(runId)) {
          res.status(400).json({ error: 'Invalid training run ID' });
          return;
        }
        const [run] = await db
          .select()
          .from(trainingRuns)
          .where(eq(trainingRuns.id, runId))
          .limit(1);
        if (!run) {
          res.status(404).json({ error: 'Training run not found' });
          return;
        }
        const proj = await verifyProjectOwnership(run.projectId, req.user!.id);
        if (!proj) {
          res.status(403).json({ error: 'Forbidden' });
          return;
        }
        if (isTrainingRunActive(run.id)) {
          res.status(409).json({ error: 'Training run is already active.' });
          return;
        }
        if (run.status === 'completed') {
          res.status(400).json({ error: 'Training run is already completed.' });
          return;
        }

        await resumeTrainingRun({
          projectId: run.projectId,
          versionId: run.versionId,
          runId: run.id,
        });

        const [updated] = await db
          .select()
          .from(trainingRuns)
          .where(eq(trainingRuns.id, run.id))
          .limit(1);

        res.status(202).json({
          ok: true,
          trainingRun: updated
            ? {
                ...updated,
                isActive: true,
              }
            : null,
        });
      } catch (err) {
        console.error('Resume training error:', err);
        res.status(500).json({
          error: err instanceof Error ? err.message : 'Failed to resume training',
        });
      }
    }
  );

  // ==========================================
  // EXPORT & LIVE INFERENCE TEST
  // ==========================================
  app.get(
    '/api/projects/:projectId/export',
    requireAuth,
    async (req: AuthenticatedRequest, res) => {
      try {
        const proj = await verifyProjectOwnership(
          String(req.params.projectId),
          req.user!.id
        );
        if (!proj) {
          res.status(404).json({ error: 'Project not found' });
          return;
        }

        const format = String(req.query?.format || proj.targetModel || 'YOLOv11');
        const versionId =
          typeof req.query?.versionId === 'string' ? req.query.versionId : undefined;
        const scope = req.query?.scope === 'weights' ? 'weights' : 'full';

        const { archive, filename } = await createDatasetZipStream({
          projectId: proj.id,
          versionId,
          format,
          scope,
        });

        res.setHeader('Content-Type', 'application/zip');
        res.setHeader('Access-Control-Expose-Headers', 'Content-Disposition');
        res.setHeader('Content-Disposition', `attachment; filename="${filename}"`);
        archive.pipe(res);
      } catch (err) {
        console.error('Export dataset error:', err);
        res.status(500).json({ error: 'Failed to export dataset ZIP bundle' });
      }
    }
  );

  app.get(
    '/api/projects/:projectId/export-onnx',
    requireAuth,
    async (req: AuthenticatedRequest, res) => {
      try {
        const proj = await verifyProjectOwnership(
          String(req.params.projectId),
          req.user!.id
        );
        if (!proj) {
          res.status(404).json({ error: 'Project not found' });
          return;
        }

        const rawImgsz = Number(req.query?.imgsz);
        const imgsz = Number.isFinite(rawImgsz)
          ? Math.max(256, Math.min(1280, Math.round(rawImgsz)))
          : 640;
        const versionId =
          typeof req.query?.versionId === 'string' && isValidUuid(req.query.versionId)
            ? req.query.versionId
            : undefined;

        const { buffer, filename } = await exportProjectTrainedOnnx({
          projectId: proj.id,
          imgsz,
          versionId,
        });

        res.setHeader('Content-Type', 'application/octet-stream');
        res.setHeader('Access-Control-Expose-Headers', 'Content-Disposition');
        res.setHeader('Content-Disposition', `attachment; filename="${filename}"`);
        res.send(buffer);
      } catch (err) {
        const msg =
          err instanceof Error ? err.message : 'Failed to convert model to ONNX';
        const status = /not available yet|Install onnx|required/i.test(msg)
          ? 400
          : 500;
        res.status(status).json({ error: msg });
      }
    }
  );

  app.get(
    '/api/projects/:projectId/yaml',
    requireAuth,
    async (req: AuthenticatedRequest, res) => {
      const proj = await verifyProjectOwnership(
        String(req.params.projectId),
        req.user!.id
      );
      if (!proj) {
        res.status(404).json({ error: 'Project not found' });
        return;
      }
      res.type('text/yaml').send(buildDataYaml(proj.slug, proj.classes));
    }
  );

  async function runSandboxInferenceForProject(params: {
    proj: typeof projects.$inferSelect;
    imageBuffer: Buffer;
    mimeType: string;
    conf: number;
    device: 'auto' | 'cpu' | 'gpu';
    imgsz?: number;
    skipSharp?: boolean;
  }) {
    const startMs = Date.now();

    let trainedResult: Awaited<ReturnType<typeof runTrainedYoloInference>> = null;
    try {
      trainedResult = await runTrainedYoloInference({
        projectId: params.proj.id,
        imageBuffer: params.imageBuffer,
        conf: params.conf,
        device: params.device,
        imgsz: params.imgsz,
        skipSharp: params.skipSharp,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (params.device === 'gpu' && /GPU inference requested/i.test(msg)) {
        throw err;
      }
      console.warn('[TestInference] Trained .pt fallback warning:', msg);
    }

    if (trainedResult) {
      return {
        detections: trainedResult.detections,
        inferenceMs: Date.now() - startMs,
        targetModel: trainedResult.targetModel,
        device: trainedResult.device,
        modelSource: `Trained ${trainedResult.targetModel} weights (.pt · ${trainedResult.device.toUpperCase()})`,
      };
    }

    const batchRes = await runAutodistillBatch({
      images: [
        {
          imageId: crypto.randomUUID(),
          imageBuffer: params.imageBuffer,
          mimeType: params.mimeType,
        },
      ],
      classes: params.proj.classes,
      taskType: params.proj.taskType,
      baseModel: params.proj.baseModel,
      threshold: params.conf,
      device: params.device,
    });
    const first = batchRes[0];
    const engineLabel = first?.engine || `${params.proj.baseModel} zero-shot preview`;
    const resolvedDev =
      engineLabel.includes('(CUDA)')
        ? 'cuda'
        : engineLabel.includes('(MPS)')
        ? 'mps'
        : 'cpu';

    return {
      detections: first?.detections || [],
      inferenceMs: Date.now() - startMs,
      targetModel: params.proj.targetModel,
      device: resolvedDev,
      modelSource: `${engineLabel} zero-shot`,
    };
  }

  app.post(
    '/api/projects/:projectId/test-inference',
    requireAuth,
    async (req: AuthenticatedRequest, res) => {
      try {
        const proj = await verifyProjectOwnership(
          String(req.params.projectId),
          req.user!.id
        );
        if (!proj) {
          res.status(404).json({ error: 'Project not found' });
          return;
        }

        const base64Image = String(req.body?.imageBase64 || '');
        const mimeType = String(req.body?.mimeType || 'image/jpeg');
        if (!base64Image) {
          res.status(400).json({ error: 'Test image payload is required.' });
          return;
        }

        const rawConf = Number(req.body?.conf);
        const conf = Number.isFinite(rawConf)
          ? Math.max(0.1, Math.min(0.9, rawConf))
          : 0.25;
        const device: 'auto' | 'cpu' | 'gpu' =
          req.body?.device === 'cpu' || req.body?.device === 'gpu'
            ? req.body.device
            : 'auto';

        const rawImgsz = Number(req.body?.imgsz);
        const imgsz = Number.isFinite(rawImgsz)
          ? Math.max(256, Math.min(1280, Math.round(rawImgsz)))
          : 640;

        const cleanBase64 = base64Image.includes(',')
          ? base64Image.split(',')[1]
          : base64Image;
        const buf = Buffer.from(cleanBase64, 'base64');

        const result = await runSandboxInferenceForProject({
          proj,
          imageBuffer: buf,
          mimeType,
          conf,
          device,
          imgsz,
          skipSharp: mimeType === 'image/jpeg',
        });
        res.json(result);
      } catch (err) {
        console.error('Test inference error:', err);
        res.status(500).json({
          error: err instanceof Error ? err.message : 'Inference test failed',
        });
      }
    }
  );

  app.post(
    '/api/projects/:projectId/rtsp/start',
    requireAuth,
    async (req: AuthenticatedRequest, res) => {
      try {
        const proj = await verifyProjectOwnership(
          String(req.params.projectId),
          req.user!.id
        );
        if (!proj) {
          res.status(404).json({ error: 'Project not found' });
          return;
        }

        const streamUrl = String(req.body?.rtspUrl || '');
        const transport = req.body?.transport === 'udp' ? 'udp' : 'tcp';
        const fps = Number(req.body?.fps || 6);

        const session = await startRtspStreamSession({
          userId: req.user!.id,
          projectId: proj.id,
          streamUrl,
          transport,
          fps,
        });
        res.json(session);
      } catch (err) {
        res.status(400).json({
          error:
            err instanceof Error
              ? err.message
              : 'Failed to connect to RTSP stream',
        });
      }
    }
  );

  app.post(
    '/api/projects/:projectId/rtsp/infer-frame',
    requireAuth,
    async (req: AuthenticatedRequest, res) => {
      try {
        const proj = await verifyProjectOwnership(
          String(req.params.projectId),
          req.user!.id
        );
        if (!proj) {
          res.status(404).json({ error: 'Project not found' });
          return;
        }

        const sessionId = String(req.body?.sessionId || '').trim();
        if (!sessionId) {
          res.status(400).json({ error: 'RTSP sessionId is required.' });
          return;
        }

        const rawConf = Number(req.body?.conf);
        const conf = Number.isFinite(rawConf)
          ? Math.max(0.1, Math.min(0.9, rawConf))
          : 0.25;
        const device: 'auto' | 'cpu' | 'gpu' =
          req.body?.device === 'cpu' || req.body?.device === 'gpu'
            ? req.body.device
            : 'auto';

        const frame = getRtspLatestFrame({
          sessionId,
          userId: req.user!.id,
          projectId: proj.id,
        });

        const rawImgsz = Number(req.body?.imgsz);
        const imgsz = Number.isFinite(rawImgsz)
          ? Math.max(256, Math.min(1280, Math.round(rawImgsz)))
          : 640;

        const inferRes = await runSandboxInferenceForProject({
          proj,
          imageBuffer: frame.frameBuffer,
          mimeType: 'image/jpeg',
          conf,
          device,
          imgsz,
          skipSharp: true,
        });

        res.json({
          ...inferRes,
          frameSeq: frame.frameSeq,
          maskedUrl: frame.maskedUrl,
          frameBase64: `data:image/jpeg;base64,${frame.frameBuffer.toString('base64')}`,
        });
      } catch (err) {
        res.status(400).json({
          error:
            err instanceof Error
              ? err.message
              : 'RTSP frame inference failed',
        });
      }
    }
  );

  app.post(
    '/api/projects/:projectId/rtsp/stop',
    requireAuth,
    async (req: AuthenticatedRequest, res) => {
      const proj = await verifyProjectOwnership(
        String(req.params.projectId),
        req.user!.id
      );
      if (!proj) {
        res.status(404).json({ error: 'Project not found' });
        return;
      }
      const sessionId =
        typeof req.body?.sessionId === 'string' ? req.body.sessionId : undefined;
      const stopped = stopRtspStreamSession({
        sessionId,
        userId: req.user!.id,
        projectId: proj.id,
      });
      res.json({ ok: true, stopped });
    }
  );

  // ==========================================
  // VITE MIDDLEWARE (DEV) OR STATIC DIST (PROD)
  // ==========================================
  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.resolve(distPath, 'index.html'));
    });
  }

  const httpServer = http.createServer(app);
  const wss = new WebSocketServer({ noServer: true, maxPayload: 8 * 1024 * 1024 });

  httpServer.on('upgrade', async (req, socket, head) => {
    try {
      const parsed = new URL(req.url || '/', 'http://localhost');
      if (parsed.pathname !== '/ws/live-infer') {
        return;
      }

      const projectId = String(parsed.searchParams.get('projectId') || '').trim();
      const qToken = parsed.searchParams.get('token');
      const user = await resolveSessionFromCredentials(req.headers.cookie, qToken);
      if (!user) {
        socket.write('HTTP/1.1 401 Unauthorized\r\n\r\n');
        socket.destroy();
        return;
      }
      const proj = projectId
        ? await verifyProjectOwnership(projectId, user.id)
        : null;
      if (!proj) {
        socket.write('HTTP/1.1 404 Not Found\r\n\r\n');
        socket.destroy();
        return;
      }

      wss.handleUpgrade(req, socket, head, (ws: WebSocket) => {
        let conf = 0.25;
        let device: 'auto' | 'cpu' | 'gpu' = 'auto';
        let imgsz = 480;
        let closed = false;
        let running = false;
        let latestPending: { buf: Buffer; seq: number; clientTs: number } | null = null;

        async function drain() {
          if (running || closed) return;
          running = true;
          try {
            while (latestPending && !closed) {
              const item = latestPending;
              latestPending = null;
              try {
                const res = await runSandboxInferenceForProject({
                  proj: proj!,
                  imageBuffer: item.buf,
                  mimeType: 'image/jpeg',
                  conf,
                  device,
                  imgsz,
                  skipSharp: true,
                });
                if (!closed && ws.readyState === ws.OPEN) {
                  ws.send(
                    JSON.stringify({
                      type: 'detections',
                      seq: item.seq,
                      clientTs: item.clientTs,
                      ...res,
                    })
                  );
                }
              } catch (err) {
                if (!closed && ws.readyState === ws.OPEN) {
                  ws.send(
                    JSON.stringify({
                      type: 'error',
                      seq: item.seq,
                      error:
                        err instanceof Error ? err.message : 'Live inference failed',
                    })
                  );
                }
              }
            }
          } finally {
            running = false;
            if (latestPending && !closed) {
              void drain();
            }
          }
        }

        ws.on('message', (data, isBinary) => {
          if (closed) return;
          if (!isBinary) {
            try {
              const msg = JSON.parse(data.toString('utf-8')) as {
                type?: string;
                conf?: number;
                device?: string;
                imgsz?: number;
              };
              if (msg.type === 'config') {
                const nextConf = Number(msg.conf);
                if (Number.isFinite(nextConf)) {
                  conf = Math.max(0.1, Math.min(0.9, nextConf));
                }
                if (msg.device === 'cpu' || msg.device === 'gpu' || msg.device === 'auto') {
                  device = msg.device;
                }
                const nextImgsz = Number(msg.imgsz);
                if (Number.isFinite(nextImgsz)) {
                  imgsz = Math.max(256, Math.min(1280, Math.round(nextImgsz)));
                }
              }
            } catch {
              // ignore invalid text frame
            }
            return;
          }

          const rawBuf = Buffer.isBuffer(data)
            ? data
            : Array.isArray(data)
            ? Buffer.concat(data)
            : Buffer.from(data as ArrayBuffer);

          let jpegBuf = rawBuf;
          let seq = 0;
          let clientTs = Date.now();
          if (
            rawBuf.length > 16 &&
            rawBuf[0] === 0x44 &&
            rawBuf[1] === 0x41 &&
            rawBuf[2] === 0x46 &&
            rawBuf[3] === 0x52
          ) {
            seq = rawBuf.readUInt32BE(4);
            clientTs = rawBuf.readDoubleBE(8);
            jpegBuf = rawBuf.subarray(16);
          }

          // Latest-frame-wins slot: drop stale queued frame to prevent tunnel lag
          latestPending = { buf: jpegBuf, seq, clientTs };
          void drain();
        });

        ws.on('close', () => {
          closed = true;
          latestPending = null;
        });

        ws.on('error', () => {
          closed = true;
          latestPending = null;
        });

        ws.send(JSON.stringify({ type: 'ready' }));
      });
    } catch {
      try {
        socket.write('HTTP/1.1 500 Internal Server Error\r\n\r\n');
        socket.destroy();
      } catch {
        // ignore
      }
    }
  });

  httpServer.listen(PORT, '0.0.0.0', () => {
    console.log(`[DetectAnything] Server running on http://0.0.0.0:${PORT}`);
  });

  let shuttingDown = false;
  const onShutdownSignal = (signal: NodeJS.Signals) => {
    if (shuttingDown) return;
    shuttingDown = true;
    console.log(`[DetectAnything] Received ${signal}, flushing active training runs...`);
    void handleTrainingShutdown()
      .catch(() => {})
      .finally(() => {
        httpServer.close(() => process.exit(0));
        setTimeout(() => process.exit(0), 3000).unref();
      });
  };
  process.once('SIGTERM', onShutdownSignal);
  process.once('SIGINT', onShutdownSignal);
}

startServer().catch((err) => {
  console.error('[DetectAnything] Fatal startup error:', err);
  process.exit(1);
});
