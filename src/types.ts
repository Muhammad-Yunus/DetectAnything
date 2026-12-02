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

export interface PreprocessingStepConfig {
  step: string;
  detail: string;
  autoSelected: boolean;
}

export interface AugmentationStepConfig {
  step: string;
  detail: string;
  reason: string;
  autoSelected: boolean;
}

export interface TrainingRun {
  id: string;
  projectId: string;
  versionId: string;
  targetModel: string;
  baseModel: string;
  taskType: string;
  status: 'queued' | 'preprocessing' | 'augmenting' | 'training' | 'completed' | 'failed';
  currentEpoch: number;
  totalEpochs: number;
  map50: number;
  precision: number;
  recall: number;
  boxLoss: number;
  classLoss: number;
  objectLoss: number;
  weightsKey: string | null;
  errorMessage: string | null;
  startedAt: string;
  completedAt: string | null;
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
