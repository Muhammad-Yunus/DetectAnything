let authToken: string | null = null;

export function setAuthToken(token: string | null): void {
  authToken = token;
}

export function getAuthToken(): string | null {
  return authToken;
}

export function buildAuthHeaders(extra?: HeadersInit): Headers {
  const headers = new Headers(extra);
  headers.set('X-Requested-With', 'DetectAnything');
  if (authToken) {
    headers.set('Authorization', `Bearer ${authToken}`);
  }
  return headers;
}

export async function apiFetch<T>(
  url: string,
  options: RequestInit = {}
): Promise<T> {
  const headers = buildAuthHeaders(options.headers);
  if (
    options.body &&
    typeof options.body === 'string' &&
    !headers.has('Content-Type')
  ) {
    headers.set('Content-Type', 'application/json');
  }

  const res = await fetch(url, {
    ...options,
    headers,
    credentials: 'include',
  });

  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data?.error) message = data.error;
    } catch {
      // Ignore JSON parse failure
    }
    throw new Error(message);
  }

  return res.json() as Promise<T>;
}

const CHUNK_SIZE = 256 * 1024; // 256 KB chunks per image

export async function uploadImageChunked(params: {
  projectId: string;
  file: File;
  batchId?: string;
  batchName?: string;
  onChunkProgress?: (uploadedChunks: number, totalChunks: number) => void;
}): Promise<{ image: unknown; batchId: string }> {
  const { projectId, file, batchId, batchName, onChunkProgress } = params;
  const totalChunks = Math.max(1, Math.ceil(file.size / CHUNK_SIZE));

  const initRes = await apiFetch<{ uploadId: string; batchId: string }>(
    `/api/projects/${projectId}/uploads/init`,
    {
      method: 'POST',
      body: JSON.stringify({
        filename: file.name,
        mimeType: file.type || 'image/jpeg',
        totalSize: file.size,
        totalChunks,
        batchId,
        batchName,
      }),
    }
  );

  for (let idx = 0; idx < totalChunks; idx++) {
    const start = idx * CHUNK_SIZE;
    const end = Math.min(file.size, start + CHUNK_SIZE);
    const slice = file.slice(start, end);
    const arrayBuffer = await slice.arrayBuffer();

    const headers = buildAuthHeaders({
      'Content-Type': 'application/octet-stream',
      'x-chunk-index': String(idx),
    });

    const chunkRes = await fetch(`/api/uploads/${initRes.uploadId}/chunk`, {
      method: 'POST',
      headers,
      body: arrayBuffer,
      credentials: 'include',
    });

    if (!chunkRes.ok) {
      let msg = `Chunk ${idx + 1}/${totalChunks} upload failed`;
      try {
        const d = await chunkRes.json();
        if (d?.error) msg = d.error;
      } catch {
        // Ignore
      }
      throw new Error(msg);
    }

    onChunkProgress?.(idx + 1, totalChunks);
  }

  const completeRes = await apiFetch<{ image: unknown }>(
    `/api/uploads/${initRes.uploadId}/complete`,
    {
      method: 'POST',
      body: JSON.stringify({}),
    }
  );

  return {
    image: completeRes.image,
    batchId: initRes.batchId,
  };
}
