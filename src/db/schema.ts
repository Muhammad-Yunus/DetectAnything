import {
  pgTable,
  uuid,
  text,
  integer,
  real,
  timestamp,
  jsonb,
} from 'drizzle-orm/pg-core';

export interface ProjectClassDef {
  id: string;
  name: string;
  prompt: string;
  color: string;
}

export interface PolygonPoint {
  x: number;
  y: number;
}

export type PreprocessingStepId =
  | 'auto-orient'
  | 'resize'
  | 'auto-contrast'
  | 'grayscale'
  | 'static-crop'
  | 'tile'
  | 'isolate-objects'
  | 'filter-null'
  | 'modify-classes';

export type AugmentationStepId =
  | 'flip'
  | 'rotate90'
  | 'crop'
  | 'rotation'
  | 'shear'
  | 'grayscale'
  | 'hue'
  | 'saturation'
  | 'brightness'
  | 'exposure'
  | 'blur'
  | 'noise'
  | 'cutout'
  | 'mosaic'
  | 'bbox-flip'
  | 'bbox-rotate90'
  | 'bbox-crop'
  | 'bbox-rotation'
  | 'bbox-shear'
  | 'bbox-brightness'
  | 'bbox-exposure'
  | 'bbox-blur'
  | 'bbox-noise';

export interface PreprocessingParams {
  targetSize?: number;
  targetWidth?: number;
  targetHeight?: number;
  resizeMode?: 'fill' | 'contain' | 'cover' | 'fit-reflect';
  contrastMode?: 'stretch' | 'clahe';
  cropXMin?: number;
  cropXMax?: number;
  cropYMin?: number;
  cropYMax?: number;
  tileRows?: number;
  tileCols?: number;
  isolatePaddingPct?: number;
  omittedClasses?: string[];
  remapClasses?: Record<string, string>;
}

export interface AugmentationParams {
  level?: 'image' | 'bbox';
  horizontal?: boolean;
  vertical?: boolean;
  flipVertical?: boolean;
  clockwise?: boolean;
  counterClockwise?: boolean;
  upsideDown?: boolean;
  minZoomPct?: number;
  maxZoomPct?: number;
  rotationDeg?: number;
  shearXDeg?: number;
  shearYDeg?: number;
  grayscalePct?: number;
  hueDeg?: number;
  saturationPct?: number;
  brightnessPct?: number;
  brighten?: boolean;
  darken?: boolean;
  exposurePct?: number;
  blurPx?: number;
  noiseLevel?: number;
  noisePct?: number;
  cutoutCount?: number;
  cutoutSizePct?: number;
  mosaicProb?: number;
}

export interface PreprocessingStepConfig {
  id?: PreprocessingStepId;
  step: string;
  detail: string;
  autoSelected: boolean;
  enabled?: boolean;
  params?: PreprocessingParams;
}

export interface AugmentationStepConfig {
  id?: AugmentationStepId;
  level?: 'image' | 'bbox';
  step: string;
  detail: string;
  reason: string;
  autoSelected: boolean;
  enabled?: boolean;
  params?: AugmentationParams;
}

export const users = pgTable('da_users', {
  id: uuid('id').defaultRandom().primaryKey(),
  email: text('email').notNull().unique(),
  name: text('name').notNull(),
  passwordHash: text('password_hash').notNull(),
  createdAt: timestamp('created_at', { withTimezone: true }).defaultNow().notNull(),
});

export const sessions = pgTable('da_sessions', {
  id: uuid('id').defaultRandom().primaryKey(),
  userId: uuid('user_id')
    .notNull()
    .references(() => users.id, { onDelete: 'cascade' }),
  tokenHash: text('token_hash').notNull().unique(),
  expiresAt: timestamp('expires_at', { withTimezone: true }).notNull(),
  createdAt: timestamp('created_at', { withTimezone: true }).defaultNow().notNull(),
});

export const projects = pgTable('da_projects', {
  id: uuid('id').defaultRandom().primaryKey(),
  userId: uuid('user_id')
    .notNull()
    .references(() => users.id, { onDelete: 'cascade' }),
  name: text('name').notNull(),
  slug: text('slug').notNull(),
  taskType: text('task_type').notNull(), // 'object-detection' | 'instance-segmentation'
  baseModel: text('base_model').notNull(), // 'SAM 3' | 'Grounding DINO + SAM' | 'SAM 2'
  targetModel: text('target_model').notNull(), // 'YOLOv11n' | 'YOLOv11s' | 'YOLOv11m' | 'YOLOv8n' | 'YOLOv8s' | 'YOLOv5s' | 'YOLO-NAS'
  classes: jsonb('classes').$type<ProjectClassDef[]>().notNull().default([]),
  createdAt: timestamp('created_at', { withTimezone: true }).defaultNow().notNull(),
  updatedAt: timestamp('updated_at', { withTimezone: true }).defaultNow().notNull(),
});

export const batches = pgTable('da_batches', {
  id: uuid('id').defaultRandom().primaryKey(),
  projectId: uuid('project_id')
    .notNull()
    .references(() => projects.id, { onDelete: 'cascade' }),
  name: text('name').notNull(),
  status: text('status').notNull().default('ready'), // 'uploading' | 'ready' | 'autolabeling' | 'annotated'
  createdAt: timestamp('created_at', { withTimezone: true }).defaultNow().notNull(),
});

export const images = pgTable('da_images', {
  id: uuid('id').defaultRandom().primaryKey(),
  projectId: uuid('project_id')
    .notNull()
    .references(() => projects.id, { onDelete: 'cascade' }),
  batchId: uuid('batch_id').references(() => batches.id, { onDelete: 'set null' }),
  filename: text('filename').notNull(),
  mimeType: text('mime_type').notNull(),
  sizeBytes: integer('size_bytes').notNull(),
  width: integer('width').notNull(),
  height: integer('height').notNull(),
  storageKey: text('storage_key').notNull(),
  storageBucket: text('storage_bucket').notNull(),
  storageBackend: text('storage_backend').notNull(), // 'rustfs' | 'local-rustfs'
  thumbnailKey: text('thumbnail_key'),
  status: text('status').notNull().default('unannotated'), // 'unannotated' | 'todo' | 'approved' | 'rejected'
  split: text('split').notNull().default('train'), // 'train' | 'valid' | 'test'
  labeledBy: text('labeled_by').notNull().default('manual'), // 'autodistill' | 'manual'
  createdAt: timestamp('created_at', { withTimezone: true }).defaultNow().notNull(),
});

export const annotations = pgTable('da_annotations', {
  id: uuid('id').defaultRandom().primaryKey(),
  imageId: uuid('image_id')
    .notNull()
    .references(() => images.id, { onDelete: 'cascade' }),
  projectId: uuid('project_id')
    .notNull()
    .references(() => projects.id, { onDelete: 'cascade' }),
  className: text('class_name').notNull(),
  classId: integer('class_id').notNull().default(0),
  type: text('type').notNull().default('polygon'), // 'bbox' | 'polygon'
  x: real('x').notNull(),
  y: real('y').notNull(),
  w: real('w').notNull(),
  h: real('h').notNull(),
  points: jsonb('points').$type<PolygonPoint[]>().notNull().default([]),
  confidence: real('confidence').notNull().default(1.0),
  source: text('source').notNull().default('autodistill'), // 'autodistill' | 'manual'
  createdAt: timestamp('created_at', { withTimezone: true }).defaultNow().notNull(),
});

export const datasetVersions = pgTable('da_dataset_versions', {
  id: uuid('id').defaultRandom().primaryKey(),
  projectId: uuid('project_id')
    .notNull()
    .references(() => projects.id, { onDelete: 'cascade' }),
  versionNumber: integer('version_number').notNull(),
  name: text('name').notNull(),
  trainCount: integer('train_count').notNull(),
  validCount: integer('valid_count').notNull(),
  testCount: integer('test_count').notNull(),
  totalAugmentedImages: integer('total_augmented_images').notNull(),
  preprocessingConfig: jsonb('preprocessing_config')
    .$type<PreprocessingStepConfig[]>()
    .notNull()
    .default([]),
  augmentationConfig: jsonb('augmentation_config')
    .$type<AugmentationStepConfig[]>()
    .notNull()
    .default([]),
  manifestKey: text('manifest_key'),
  createdAt: timestamp('created_at', { withTimezone: true }).defaultNow().notNull(),
});

export const trainingRuns = pgTable('da_training_runs', {
  id: uuid('id').defaultRandom().primaryKey(),
  projectId: uuid('project_id')
    .notNull()
    .references(() => projects.id, { onDelete: 'cascade' }),
  versionId: uuid('version_id')
    .notNull()
    .references(() => datasetVersions.id, { onDelete: 'cascade' }),
  targetModel: text('target_model').notNull(),
  baseModel: text('base_model').notNull(),
  taskType: text('task_type').notNull(),
  status: text('status').notNull().default('queued'), // 'queued' | 'preprocessing' | 'augmenting' | 'training' | 'completed' | 'failed' | 'terminated'
  failureType: text('failure_type'), // 'error' | 'server_shutdown' | 'terminated' | null
  currentEpoch: integer('current_epoch').notNull().default(0),
  totalEpochs: integer('total_epochs').notNull().default(50),
  map50: real('map50').notNull().default(0),
  precision: real('precision').notNull().default(0),
  recall: real('recall').notNull().default(0),
  boxLoss: real('box_loss').notNull().default(0),
  classLoss: real('class_loss').notNull().default(0),
  objectLoss: real('object_loss').notNull().default(0),
  weightsKey: text('weights_key'),
  checkpointKey: text('checkpoint_key'),
  checkpointEpoch: integer('checkpoint_epoch').notNull().default(0),
  logText: text('log_text').notNull().default(''),
  errorMessage: text('error_message'),
  startedAt: timestamp('started_at', { withTimezone: true }).defaultNow().notNull(),
  completedAt: timestamp('completed_at', { withTimezone: true }),
});

export const trainingEpochs = pgTable('da_training_epochs', {
  id: uuid('id').defaultRandom().primaryKey(),
  runId: uuid('run_id')
    .notNull()
    .references(() => trainingRuns.id, { onDelete: 'cascade' }),
  epoch: integer('epoch').notNull(),
  map50: real('map50').notNull(),
  precision: real('precision').notNull(),
  recall: real('recall').notNull(),
  boxLoss: real('box_loss').notNull(),
  classLoss: real('class_loss').notNull(),
  objectLoss: real('object_loss').notNull(),
});
