import { useEffect, useState } from 'react';
import { ImageIcon } from 'lucide-react';
import { buildAuthHeaders } from '../lib/api';

const imageBlobCache = new Map<string, string>();

interface AuthImageProps {
  imageId: string;
  alt: string;
  variant?: 'full' | 'thumbnail';
  className?: string;
  onDimensionsLoad?: (width: number, height: number) => void;
}

export function AuthImage({
  imageId,
  alt,
  variant = 'full',
  className = '',
  onDimensionsLoad,
}: AuthImageProps) {
  const cacheKey = `${variant}:${imageId}`;
  const [src, setSrc] = useState<string | null>(() => imageBlobCache.get(cacheKey) || null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    const cached = imageBlobCache.get(cacheKey);
    if (cached) {
      setSrc(cached);
      setFailed(false);
      return;
    }

    setSrc(null);
    let cancelled = false;
    const controller = new AbortController();
    const endpoint =
      variant === 'thumbnail'
        ? `/api/images/${imageId}/thumbnail`
        : `/api/images/${imageId}/file`;

    async function load() {
      try {
        setFailed(false);
        const res = await fetch(endpoint, {
          headers: buildAuthHeaders(),
          credentials: 'include',
          signal: controller.signal,
        });
        if (!res.ok) throw new Error('Image load failed');
        const blob = await res.blob();
        const objectUrl = URL.createObjectURL(blob);
        imageBlobCache.set(cacheKey, objectUrl);
        if (!cancelled) {
          setSrc(objectUrl);
        }
      } catch {
        if (!cancelled && !controller.signal.aborted) {
          setFailed(true);
        }
      }
    }

    void load();
    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [cacheKey, imageId, variant]);

  if (failed) {
    return (
      <div
        className={`flex flex-col items-center justify-center bg-slate-100 text-slate-400 ${className}`}
      >
        <ImageIcon className="w-6 h-6 mb-1" />
        <span className="text-[11px] truncate max-w-[90%]">{alt}</span>
      </div>
    );
  }

  if (!src) {
    return (
      <div
        className={`animate-pulse bg-slate-200/70 ${className}`}
        aria-label={`Loading ${alt}`}
      />
    );
  }

  return (
    <img
      src={src}
      alt={alt}
      referrerPolicy="no-referrer"
      onLoad={(e) => {
        const el = e.currentTarget;
        if (el.naturalWidth > 0 && el.naturalHeight > 0) {
          onDimensionsLoad?.(el.naturalWidth, el.naturalHeight);
        }
      }}
      className={className}
    />
  );
}
