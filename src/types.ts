export interface User {
  id: string;
  email: string;
  name: string;
}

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

export interface TrainingRun {
  id: string;
  projectId: string;
  versionId: string;
  targetModel: string;
  baseModel: string;
  taskType: string;
  status:
    | 'queued'
    | 'preprocessing'
    | 'augmenting'
    | 'training'
    | 'completed'
    | 'failed'
    | 'terminated';
  failureType?: 'error' | 'server_shutdown' | 'terminated' | null;
  currentEpoch: number;
  totalEpochs: number;
  map50: number;
  precision: number;
  recall: number;
  boxLoss: number;
  classLoss: number;
  objectLoss: number;
  weightsKey: string | null;
  checkpointKey?: string | null;
  checkpointEpoch?: number;
  logText?: string;
  errorMessage: string | null;
  startedAt: string;
  completedAt: string | null;
  isActive?: boolean;
  hasLocalCheckpoint?: boolean;
  canResume?: boolean;
}

export interface TrainingEpoch {
  id: string;
  runId: string;
  epoch: number;
  map50: number;
  precision: number;
  recall: number;
  boxLoss: number;
  classLoss: number;
  objectLoss: number;
}

export interface Project {
  id: string;
  userId: string;
  name: string;
  slug: string;
  taskType: 'object-detection' | 'instance-segmentation';
  baseModel: string;
  targetModel: string;
  classes: ProjectClassDef[];
  createdAt: string;
  updatedAt: string;
  imageCount?: number;
  approvedCount?: number;
  annotationCount?: number;
  thumbnailImageId?: string | null;
  latestRun?: TrainingRun | null;
}

export interface Batch {
  id: string;
  projectId: string;
  name: string;
  status: string;
  createdAt: string;
}

export interface DatasetImage {
  id: string;
  projectId: string;
  batchId: string | null;
  filename: string;
  mimeType: string;
  sizeBytes: number;
  width: number;
  height: number;
  storageKey: string;
  storageBucket: string;
  storageBackend: string;
  thumbnailKey?: string | null;
  status: 'unannotated' | 'todo' | 'approved' | 'rejected';
  split: 'train' | 'valid' | 'test';
  labeledBy: 'autodistill' | 'manual';
  createdAt: string;
}

export interface Annotation {
  id: string;
  imageId: string;
  projectId: string;
  className: string;
  classId: number;
  type: 'bbox' | 'polygon';
  x: number;
  y: number;
  w: number;
  h: number;
  points: PolygonPoint[];
  confidence: number;
  source: 'autodistill' | 'manual';
  createdAt?: string;
}

export interface DatasetVersion {
  id: string;
  projectId: string;
  versionNumber: number;
  name: string;
  trainCount: number;
  validCount: number;
  testCount: number;
  totalAugmentedImages: number;
  preprocessingConfig: PreprocessingStepConfig[];
  augmentationConfig: AugmentationStepConfig[];
  manifestKey: string | null;
  createdAt: string;
}

export interface SmartPlan {
  preprocessing: PreprocessingStepConfig[];
  augmentation: AugmentationStepConfig[];
  multiplier: number;
}

export interface StorageSummary {
  mode: string;
  endpoint: string;
  bucket: string;
  region: string;
}

export interface HealthMetrics {
  totalImages: number;
  totalAnnotations: number;
  avgPerImage: number;
  missingAnnotations: number;
  nullExamples: number;
  avgMegapixels: number;
  minMegapixels: number;
  maxMegapixels: number;
  medianWidth: number;
  medianHeight: number;
  classBalance: Array<{ name: string; count: number }>;
  sizeDistribution: {
    small: number;
    medium: number;
    large: number;
    jumbo: number;
  };
  dimensions: Array<{
    id: string;
    filename: string;
    width: number;
    height: number;
  }>;
}

export interface VisionEngineStatus {
  mode: string;
  engine: string;
  detectionModel: string;
  segmentationModel: string;
  modelsCached: boolean;
  onnxModelsCached?: boolean;
  gpuModelsCached?: {
    gdino: boolean;
    sam: boolean;
  };
  preparing: boolean;
  llmUsed: boolean;
  gpuAvailable: boolean;
  gpuVisionReady: boolean;
  yoloTrainReady: boolean;
  device: 'cuda' | 'mps' | 'cpu';
  gpuName: string | null;
  vramGb: number | null;
  pythonAvailable: boolean;
  pythonBin?: string | null;
  pythonVersion?: string | null;
  transformersAvailable?: boolean;
  ultralyticsAvailable: boolean;
  cv2Available?: boolean;
  recommendedSetupCommand: string;
}

export interface RuntimeConfigSnapshot {
  pythonBin: string;
  visionDevice: 'auto' | 'cuda' | 'mps' | 'cpu';
  gdinoModel: string;
  samModel: string;
  visionApiUrl: string;
  hasVisionApiToken: boolean;
  hasHfToken?: boolean;
}

export interface HardwareCapabilitiesSnapshot {
  platform: string;
  arch: string;
  cpuCount: number;
  systemRamGb: number;
  pythonAvailable: boolean;
  pythonBin: string | null;
  pythonVersion: string | null;
  torchAvailable: boolean;
  cudaAvailable: boolean;
  mpsAvailable: boolean;
  device: 'cuda' | 'mps' | 'cpu';
  gpuCount: number;
  gpuName: string | null;
  vramGb: number | null;
  cudaVersion: string | null;
  transformersAvailable: boolean;
  ultralyticsAvailable: boolean;
  cv2Available: boolean;
  gpuVisionReady: boolean;
  yoloTrainReady: boolean;
  recommendedDetectionModel: string;
  recommendedSamModel: string;
  gpuModelsCached: {
    gdino: boolean;
    sam: boolean;
  };
  probeError: string | null;
}

export interface VisionSetupStatus {
  installingDeps: boolean;
  preparingModels: boolean;
  activeTask: 'idle' | 'install-deps' | 'prepare-gpu' | 'prepare-onnx';
  lastStatus: 'idle' | 'running' | 'completed' | 'failed';
  lastMessage: string | null;
  lastError: string | null;
  logs: string[];
  updatedAt: number;
}

export interface HuggingFaceRepoAccessResult {
  repoId: string;
  label: string;
  url: string;
  fileChecked: string;
  status: 'approved' | 'pending_or_restricted' | 'invalid_token' | 'no_token' | 'error';
  httpStatus: number | null;
  gatedMode: string | null;
  message: string;
}

export interface HuggingFaceAccessStatus {
  hasToken: boolean;
  tokenSource: 'input' | 'config' | 'cli_cache' | 'none';
  tokenValid: boolean;
  username: string | null;
  fullname: string | null;
  tokenType: string | null;
  canReadGatedRepos: boolean | null;
  checkedAt: string;
  repos: HuggingFaceRepoAccessResult[];
}

