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

async function parseResponseSafely<T>(res: Response, url: string): Promise<T> {
  const contentType = (res.headers.get('content-type') || '').toLowerCase();
  const rawText = await res.text();
  const trimmed = rawText.trim();
  const looksLikeHtml =
    contentType.includes('text/html') ||
    trimmed.startsWith('<!doctype') ||
    trimmed.startsWith('<html') ||
    trimmed.startsWith('<HTML');

  if (!res.ok) {
    if (!looksLikeHtml && trimmed) {
      try {
        const parsed = JSON.parse(trimmed) as { error?: string; message?: string };
        if (parsed?.error) throw new Error(parsed.error);
        if (parsed?.message) throw new Error(parsed.message);
      } catch (e) {
        if (e instanceof Error && e.message && !e.message.includes('JSON')) {
          throw e;
        }
      }
    }

    if (res.status === 502 || res.status === 503 || res.status === 504) {
      throw new Error(
        `Server/proxy timed out or is restarting (${res.status}). Try reducing batch size or retry in a moment.`
      );
    }

    if (looksLikeHtml) {
      throw new Error(
        `Unexpected HTML response (${res.status}) from ${url}. Check that the backend server is running.`
      );
    }

    throw new Error(trimmed.slice(0, 220) || `Request failed (${res.status})`);
  }

  if (looksLikeHtml) {
    throw new Error(
      `Gateway returned an HTML page instead of JSON for ${url}. The request may have timed out at the proxy.`
    );
  }

  if (!trimmed) {
    return {} as T;
  }

  try {
    return JSON.parse(trimmed) as T;
  } catch {
    throw new Error(
      `Invalid JSON response from ${url}: ${trimmed.slice(0, 140)}`
    );
  }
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

  const maxAttempts =
    !options.method || options.method.toUpperCase() === 'GET' ? 2 : 1;
  let lastError: Error | null = null;

  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      const res = await fetch(url, {
        ...options,
        headers,
        credentials: 'include',
      });

      if (
        attempt < maxAttempts &&
        (res.status === 502 || res.status === 503 || res.status === 504)
      ) {
        await new Promise((r) => setTimeout(r, 800));
        continue;
      }

      return await parseResponseSafely<T>(res, url);
    } catch (err) {
      lastError = err instanceof Error ? err : new Error(String(err));
      if (attempt < maxAttempts) {
        await new Promise((r) => setTimeout(r, 800));
        continue;
      }
    }
  }

  throw lastError || new Error('Network request failed');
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

    const chunkUrl = `/api/uploads/${initRes.uploadId}/chunk`;
    const chunkRes = await fetch(chunkUrl, {
      method: 'POST',
      headers,
      body: arrayBuffer,
      credentials: 'include',
    });

    await parseResponseSafely<{ ok: boolean }>(chunkRes, chunkUrl);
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
