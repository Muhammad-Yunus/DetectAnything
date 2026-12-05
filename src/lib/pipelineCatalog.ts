import type {
  AugmentationParams,
  AugmentationStepConfig,
  AugmentationStepId,
  PreprocessingParams,
  PreprocessingStepConfig,
  PreprocessingStepId,
} from '../types';

export interface PreprocessingCatalogItem {
  id: PreprocessingStepId;
  label: string;
  shortLabel: string;
  description: string;
  guidance: string;
  defaultParams: PreprocessingParams;
}

export interface AugmentationCatalogItem {
  id: AugmentationStepId;
  label: string;
  shortLabel: string;
  level: 'image' | 'bbox';
  description: string;
  guidance: string;
  defaultParams: AugmentationParams;
}

export const PREPROCESSING_CATALOG: PreprocessingCatalogItem[] = [
  {
    id: 'auto-orient',
    label: 'Auto-Orient',
    shortLabel: 'Auto-Orient',
    description:
      'Discard EXIF rotations and standardize pixel orientation across every uploaded frame.',
    guidance:
      'Prevents rotated smartphone or camera photos from inverting object geometry during training.',
    defaultParams: {},
  },
  {
    id: 'resize',
    label: 'Resize',
    shortLabel: 'Resize',
    description:
      'Downsize or standardize images for smaller file sizes, faster training, and consistent YOLO tensor dimensions.',
    guidance:
      'Stretch to square for general object detection; choose Fit within (Letterbox) when aspect ratios matter.',
    defaultParams: {
      targetSize: 640,
      targetWidth: 640,
      targetHeight: 640,
      resizeMode: 'fill',
    },
  },
  {
    id: 'auto-contrast',
    label: 'Auto-Adjust Contrast',
    shortLabel: 'Auto-Adjust Contrast',
    description:
      'Boost contrast based on each image luminance histogram to improve edge and texture visibility.',
    guidance:
      'Contrast Stretching is ideal for low-light photography; CLAHE helps enhance local textures.',
    defaultParams: {
      contrastMode: 'stretch',
    },
  },
  {
    id: 'tile',
    label: 'Tile',
    shortLabel: 'Tile',
    description:
      'Split large high-resolution images into overlapping grid tiles to boost small-object detection accuracy.',
    guidance:
      'Best for aerial, inspection, or macro images where targets occupy less than 5% of the frame.',
    defaultParams: {
      tileRows: 2,
      tileCols: 2,
    },
  },
  {
    id: 'static-crop',
    label: 'Static Crop',
    shortLabel: 'Static Crop',
    description:
      'Crop images consistently across a fixed horizontal and vertical region to remove irrelevant edges.',
    guidance:
      'Annotations outside the crop region are clipped or omitted automatically.',
    defaultParams: {
      cropXMin: 5,
      cropXMax: 95,
      cropYMin: 5,
      cropYMax: 95,
    },
  },
  {
    id: 'isolate-objects',
    label: 'Isolate Objects',
    shortLabel: 'Isolate Objects',
    description:
      'Tightly focus frame framing around labeled object regions with configurable context padding.',
    guidance:
      'Useful when subjects sit in large uniform backgrounds and you want zoomed-in object detail.',
    defaultParams: {
      isolatePaddingPct: 12,
    },
  },
  {
    id: 'grayscale',
    label: 'Grayscale',
    shortLabel: 'Grayscale',
    description:
      'Convert RGB images to single-channel luminance when color cues are irrelevant or inconsistent.',
    guidance:
      'Reduces color bias across varying studio lighting or monochrome industrial cameras.',
    defaultParams: {},
  },
  {
    id: 'filter-null',
    label: 'Filter Null',
    shortLabel: 'Filter Null',
    description:
      'Exclude unannotated background-only images when generating the training dataset snapshot.',
    guidance:
      'Keep disabled if negative/background examples help reduce false positives; enable to train only on labeled frames.',
    defaultParams: {},
  },
  {
    id: 'modify-classes',
    label: 'Modify Classes',
    shortLabel: 'Modify Classes',
    description:
      'Omit noisy classes or remap class labels cleanly for this dataset version without modifying raw annotations.',
    guidance:
      'Create specialized models from a shared multi-class dataset.',
    defaultParams: {
      omittedClasses: [],
      remapClasses: {},
    },
  },
];

export const AUGMENTATION_CATALOG: AugmentationCatalogItem[] = [
  // Image-Level Augmentations
  {
    id: 'flip',
    label: 'Flip',
    shortLabel: 'Flip',
    level: 'image',
    description:
      'Add random horizontal and/or vertical mirror flips to increase viewpoint invariance.',
    guidance:
      'Horizontal flip works for almost all scenes; enable vertical flip only when upside-down views are valid.',
    defaultParams: { level: 'image', horizontal: true, vertical: false, flipVertical: false },
  },
  {
    id: 'rotate90',
    label: '90° Rotate',
    shortLabel: '90° Rotate',
    level: 'image',
    description:
      'Add 90-degree rotations to help models remain resilient to portrait vs landscape camera orientation shifts.',
    guidance:
      'Great for top-down conveyor belts, overhead cameras, and tabletop parts.',
    defaultParams: {
      level: 'image',
      clockwise: true,
      counterClockwise: true,
      upsideDown: false,
    },
  },
  {
    id: 'crop',
    label: 'Crop',
    shortLabel: 'Crop',
    level: 'image',
    description:
      'Randomly zoom and crop into portions of each training image to simulate closer camera distances.',
    guidance:
      'Minimum & maximum zoom percentages keep object bounding boxes & segmentation masks synced cleanly.',
    defaultParams: { level: 'image', minZoomPct: 0, maxZoomPct: 20 },
  },
  {
    id: 'rotation',
    label: 'Rotation',
    shortLabel: 'Rotation',
    level: 'image',
    description:
      'Add random tilt variability to help models adapt to camera roll and skewed angles.',
    guidance:
      'Moderate angles (±10°–±20°) improve robustness without distorting tight bounding boxes.',
    defaultParams: { level: 'image', rotationDeg: 15 },
  },
  {
    id: 'shear',
    label: 'Shear',
    shortLabel: 'Shear',
    level: 'image',
    description:
      'Apply horizontal and vertical perspective shear to simulate oblique camera viewing angles.',
    guidance:
      'Use ±10°–±15° when objects are viewed off-axis rather than strictly straight-on.',
    defaultParams: { level: 'image', shearXDeg: 10, shearYDeg: 10 },
  },
  {
    id: 'grayscale',
    label: 'Grayscale',
    shortLabel: 'Grayscale',
    level: 'image',
    description:
      'Randomly convert a percentage of augmented outputs to grayscale so the model learns shape over color.',
    guidance:
      '15%–25% helps prevent overfitting to background color temperatures.',
    defaultParams: { level: 'image', grayscalePct: 20 },
  },
  {
    id: 'hue',
    label: 'Hue',
    shortLabel: 'Hue',
    level: 'image',
    description:
      'Shift color hues randomly to improve robustness against varying color lighting and sensor casts.',
    guidance:
      'Keep within ±15° if class distinction relies on natural color; increase for colored objects.',
    defaultParams: { level: 'image', hueDeg: 15 },
  },
  {
    id: 'saturation',
    label: 'Saturation',
    shortLabel: 'Saturation',
    level: 'image',
    description:
      'Vary color intensity between washed-out and vivid exposure conditions.',
    guidance:
      'Useful when cameras shoot both outdoors and under indoor LED lighting.',
    defaultParams: { level: 'image', saturationPct: 25 },
  },
  {
    id: 'brightness',
    label: 'Brightness',
    shortLabel: 'Brightness',
    level: 'image',
    description:
      'Add variability to image brightness to help your model be more resilient to lighting and camera setting changes.',
    guidance:
      'Adjust intensity slider and choose whether to brighten, darken, or both.',
    defaultParams: { level: 'image', brightnessPct: 15, brighten: true, darken: true },
  },
  {
    id: 'exposure',
    label: 'Exposure',
    shortLabel: 'Exposure',
    level: 'image',
    description:
      'Simulate over-exposed and under-exposed camera captures across harsh highlights and shadows.',
    guidance:
      'Helps edge detectors handle blown-out specular reflections.',
    defaultParams: { level: 'image', exposurePct: 15, brighten: true, darken: true },
  },
  {
    id: 'blur',
    label: 'Blur',
    shortLabel: 'Blur',
    level: 'image',
    description:
      'Apply random Gaussian blur up to the chosen pixel radius to simulate motion blur or soft focus.',
    guidance:
      'Up to 1.5–2.5 px keeps handheld and moving-camera inference reliable.',
    defaultParams: { level: 'image', blurPx: 1.5 },
  },
  {
    id: 'noise',
    label: 'Noise',
    shortLabel: 'Noise',
    level: 'image',
    description:
      'Inject subtle salt-and-pepper / sensor grain across pixels to simulate low-light ISO noise.',
    guidance:
      'Ideal for compact datasets or compressed webcam feeds.',
    defaultParams: { level: 'image', noiseLevel: 1, noisePct: 0.5 },
  },
  {
    id: 'cutout',
    label: 'Cutout',
    shortLabel: 'Cutout',
    level: 'image',
    description:
      'Randomly mask rectangular cutout patches so the detector learns partially occluded objects.',
    guidance:
      '2–4 small cutouts teach YOLO not to rely on a single fragile pixel feature.',
    defaultParams: { level: 'image', cutoutCount: 3, cutoutSizePct: 10 },
  },
  {
    id: 'mosaic',
    label: 'Mosaic',
    shortLabel: 'Mosaic',
    level: 'image',
    description:
      'Combine up to 4 training images into a multi-scale mosaic tile to boost small-object & context recall.',
    guidance:
      'Drives Ultralytics YOLO mosaic probability alongside multi-image Sharp tile synthesis.',
    defaultParams: { level: 'image', mosaicProb: 100 },
  },

  // Bounding Box Level Augmentations
  {
    id: 'bbox-flip',
    label: 'BBox Flip',
    shortLabel: 'Flip',
    level: 'bbox',
    description:
      'Flip pixels & inner polygon silhouettes strictly inside each labeled object bounding box.',
    guidance:
      'Creates localized object appearance diversity while preserving scene background context.',
    defaultParams: { level: 'bbox', horizontal: true, vertical: false },
  },
  {
    id: 'bbox-rotate90',
    label: 'BBox 90° Rotate',
    shortLabel: '90° Rotate',
    level: 'bbox',
    description:
      'Rotate object regions 90 degrees within their bounding box bounds without altering background scenery.',
    guidance:
      'Works best for roughly square or symmetric components.',
    defaultParams: {
      level: 'bbox',
      clockwise: true,
      counterClockwise: true,
      upsideDown: false,
    },
  },
  {
    id: 'bbox-crop',
    label: 'BBox Crop',
    shortLabel: 'Crop',
    level: 'bbox',
    description:
      'Apply localized zoom crop inside each annotated object region to emphasize core object textures.',
    guidance:
      'Keeps background stable while varying object scale inside the box.',
    defaultParams: { level: 'bbox', minZoomPct: 0, maxZoomPct: 15 },
  },
  {
    id: 'bbox-rotation',
    label: 'BBox Rotation',
    shortLabel: 'Rotation',
    level: 'bbox',
    description:
      'Tilt object patches inside each bounding box independently from the rest of the frame.',
    guidance:
      'Useful when objects rotate independently of fixed backgrounds.',
    defaultParams: { level: 'bbox', rotationDeg: 15 },
  },
  {
    id: 'bbox-shear',
    label: 'BBox Shear',
    shortLabel: 'Shear',
    level: 'bbox',
    description:
      'Apply localized perspective shear inside annotated bounding box regions.',
    guidance:
      'Simulates slight localized object deformation or tilt.',
    defaultParams: { level: 'bbox', shearXDeg: 10, shearYDeg: 10 },
  },
  {
    id: 'bbox-brightness',
    label: 'BBox Brightness',
    shortLabel: 'Brightness',
    level: 'bbox',
    description:
      'Shift brightness strictly inside each labeled object box to simulate spotlighting or shadows on targets.',
    guidance:
      'Helps models ignore illumination contrast differences between foreground targets and background.',
    defaultParams: { level: 'bbox', brightnessPct: 20, brighten: true, darken: true },
  },
  {
    id: 'bbox-exposure',
    label: 'BBox Exposure',
    shortLabel: 'Exposure',
    level: 'bbox',
    description:
      'Vary exposure gain inside labeled bounding boxes without blowing out surrounding scenery.',
    guidance:
      'Great for glossy or reflective metallic/plastic targets.',
    defaultParams: { level: 'bbox', exposurePct: 15, brighten: true, darken: true },
  },
  {
    id: 'bbox-blur',
    label: 'BBox Blur',
    shortLabel: 'Blur',
    level: 'bbox',
    description:
      'Apply Gaussian blur inside object boxes to handle fast-moving targets against static backgrounds.',
    guidance:
      'Ideal for traffic, conveyor belt, or sports tracking cameras.',
    defaultParams: { level: 'bbox', blurPx: 1.5 },
  },
  {
    id: 'bbox-noise',
    label: 'BBox Noise',
    shortLabel: 'Noise',
    level: 'bbox',
    description:
      'Inject pixel noise strictly within each object region to harden foreground feature extraction.',
    guidance:
      'Prevents overfitting to clean studio surface textures.',
    defaultParams: { level: 'bbox', noiseLevel: 1, noisePct: 0.5 },
  },
];

export function formatPreprocessingDetail(step: PreprocessingStepConfig): string {
  const id = step.id;
  const p = step.params || {};
  switch (id) {
    case 'auto-orient':
      return 'Standardize EXIF orientation metadata';
    case 'resize': {
      const w = Number(p.targetWidth || p.targetSize || 640);
      const h = Number(p.targetHeight || p.targetSize || 640);
      const modeLabel =
        p.resizeMode === 'contain'
          ? 'Fit within (Letterbox)'
          : p.resizeMode === 'cover'
          ? 'Fill (Center Crop)'
          : p.resizeMode === 'fit-reflect'
          ? 'Fit (Reflect Edges)'
          : 'Stretch to';
      return `${modeLabel} ${w}×${h}`;
    }
    case 'auto-contrast':
      return p.contrastMode === 'clahe'
        ? 'Adaptive local histogram equalization (CLAHE)'
        : 'Contrast stretching normalization';
    case 'grayscale':
      return 'Convert RGB frames to single-channel grayscale';
    case 'static-crop': {
      const x1 = Number(p.cropXMin ?? 5);
      const x2 = Number(p.cropXMax ?? 95);
      const y1 = Number(p.cropYMin ?? 5);
      const y2 = Number(p.cropYMax ?? 95);
      return `Crop X: ${x1}%–${x2}%, Y: ${y1}%–${y2}%`;
    }
    case 'tile': {
      const rows = Number(p.tileRows ?? 2);
      const cols = Number(p.tileCols ?? 2);
      return `${rows} rows × ${cols} columns (${rows * cols} tiles per image)`;
    }
    case 'isolate-objects':
      return `Crop object regions with ${Number(p.isolatePaddingPct ?? 12)}% padding`;
    case 'filter-null':
      return 'Exclude unannotated null frames from snapshot';
    case 'modify-classes': {
      const omit = (p.omittedClasses || []).length;
      const remap = Object.keys(p.remapClasses || {}).length;
      if (omit === 0 && remap === 0) return 'Keep all project classes';
      const parts: string[] = [];
      if (omit > 0) parts.push(`${omit} omitted`);
      if (remap > 0) parts.push(`${remap} remapped`);
      return parts.join(', ');
    }
    default:
      return step.detail || 'Custom preprocessing step';
  }
}

export function formatAugmentationDetail(step: AugmentationStepConfig): string {
  const id = step.id;
  const p = step.params || {};
  switch (id) {
    case 'flip':
    case 'bbox-flip': {
      const h = p.horizontal !== false;
      const v = Boolean(p.vertical ?? p.flipVertical);
      if (h && v) return 'Horizontal & Vertical';
      if (v) return 'Vertical';
      return 'Horizontal';
    }
    case 'rotate90':
    case 'bbox-rotate90': {
      const dirs: string[] = [];
      if (p.clockwise !== false) dirs.push('CW');
      if (p.counterClockwise !== false) dirs.push('CCW');
      if (p.upsideDown) dirs.push('180°');
      return dirs.length > 0 ? dirs.join(', ') : 'Clockwise';
    }
    case 'crop':
    case 'bbox-crop':
      return `${Number(p.minZoomPct ?? 0)}% Minimum Zoom, ${Number(p.maxZoomPct ?? 20)}% Maximum Zoom`;
    case 'rotation':
    case 'bbox-rotation': {
      const deg = Number(p.rotationDeg ?? 15);
      return `Between -${deg}° and +${deg}°`;
    }
    case 'shear':
    case 'bbox-shear':
      return `±${Number(p.shearXDeg ?? 10)}° Horizontal, ±${Number(p.shearYDeg ?? 10)}° Vertical`;
    case 'grayscale':
      return `Apply to ${Number(p.grayscalePct ?? 20)}% of training images`;
    case 'hue': {
      const deg = Number(p.hueDeg ?? 15);
      return `Between -${deg}° and +${deg}°`;
    }
    case 'saturation': {
      const pct = Number(p.saturationPct ?? 25);
      return `Between -${pct}% and +${pct}%`;
    }
    case 'brightness':
    case 'bbox-brightness': {
      const pct = Number(p.brightnessPct ?? 15);
      const b = p.brighten !== false;
      const d = p.darken !== false;
      if (b && d) return `Between -${pct}% and +${pct}%`;
      if (b) return `Brighten up to +${pct}%`;
      if (d) return `Darken up to -${pct}%`;
      return `Between -${pct}% and +${pct}%`;
    }
    case 'exposure':
    case 'bbox-exposure': {
      const pct = Number(p.exposurePct ?? 15);
      const b = p.brighten !== false;
      const d = p.darken !== false;
      if (b && d) return `Between -${pct}% and +${pct}%`;
      if (b) return `Brighten up to +${pct}%`;
      if (d) return `Darken up to -${pct}%`;
      return `Between -${pct}% and +${pct}%`;
    }
    case 'blur':
    case 'bbox-blur':
      return `Up to ${Number(p.blurPx ?? 1.5).toFixed(1)} px`;
    case 'noise':
    case 'bbox-noise': {
      const pct = p.noisePct ?? Number(((p.noiseLevel ?? 1) * 0.5).toFixed(1));
      return `Up to ${pct}% of pixels`;
    }
    case 'cutout':
      return `${Number(p.cutoutCount ?? 3)} boxes, ${Number(p.cutoutSizePct ?? 10)}% size each`;
    case 'mosaic':
      return `4-image multi-scale collage (${Number(p.mosaicProb ?? 100)}%)`;
    default:
      return step.detail || 'Custom augmentation';
  }
}

export function createPreprocessingStepFromCatalog(
  id: PreprocessingStepId,
  params?: PreprocessingParams,
  autoSelected = false
): PreprocessingStepConfig {
  const item = PREPROCESSING_CATALOG.find((c) => c.id === id) || PREPROCESSING_CATALOG[0];
  const mergedParams = { ...item.defaultParams, ...(params || {}) };
  const step: PreprocessingStepConfig = {
    id: item.id,
    step: item.label,
    detail: '',
    autoSelected,
    enabled: true,
    params: mergedParams,
  };
  step.detail = formatPreprocessingDetail(step);
  return step;
}

export function createAugmentationStepFromCatalog(
  id: AugmentationStepId,
  params?: AugmentationParams,
  autoSelected = false,
  reason = 'Added by user'
): AugmentationStepConfig {
  const item = AUGMENTATION_CATALOG.find((c) => c.id === id) || AUGMENTATION_CATALOG[0];
  const mergedParams = { ...item.defaultParams, ...(params || {}) };
  const step: AugmentationStepConfig = {
    id: item.id,
    level: item.level,
    step: item.label,
    detail: '',
    reason,
    autoSelected,
    enabled: true,
    params: mergedParams,
  };
  step.detail = formatAugmentationDetail(step);
  return step;
}
