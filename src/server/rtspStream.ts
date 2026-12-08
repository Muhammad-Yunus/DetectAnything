import crypto from 'node:crypto';
import { spawn, type ChildProcess } from 'node:child_process';

export interface RtspSessionInfo {
  sessionId: string;
  maskedUrl: string;
  transport: 'tcp' | 'udp';
  fps: number;
  frameSeq: number;
  lastFrameAt: number;
  alive: boolean;
}

interface RtspSessionInternal {
  id: string;
  userId: string;
  projectId: string;
  maskedUrl: string;
  transport: 'tcp' | 'udp';
  fps: number;
  proc: ChildProcess;
  latestFrame: Buffer | null;
  frameSeq: number;
  lastFrameAt: number;
  lastAccessedAt: number;
  lastError: string | null;
  closed: boolean;
}

const MAX_ACTIVE_RTSP_SESSIONS = 4;
const IDLE_TTL_MS = 45_000;
const MAX_BUFFER_BYTES = 4 * 1024 * 1024;
const JPEG_SOI = Buffer.from([0xff, 0xd8]);
const JPEG_EOI = Buffer.from([0xff, 0xd9]);

const activeSessions = new Map<string, RtspSessionInternal>();

function maskStreamCredentials(parsed: URL): string {
  const clone = new URL(parsed.toString());
  if (clone.username || clone.password) {
    clone.username = '***';
    clone.password = '';
  }
  return clone.toString();
}

export function validateStreamUrl(rawUrl: string): URL {
  const trimmed = String(rawUrl || '').trim();
  if (!trimmed) {
    throw new Error('RTSP stream URL is required.');
  }
  if (/[\r\n\0]/.test(trimmed)) {
    throw new Error('Stream URL contains invalid control characters.');
  }
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new Error('Invalid RTSP URL format. Example: rtsp://host:554/stream');
  }
  if (!['rtsp:', 'rtsps:', 'http:', 'https:'].includes(parsed.protocol)) {
    throw new Error('Only rtsp://, rtsps://, http://, or https:// stream URLs are supported.');
  }
  return parsed;
}

function terminateSession(sessionId: string): void {
  const sess = activeSessions.get(sessionId);
  if (!sess) return;
  sess.closed = true;
  activeSessions.delete(sessionId);
  try {
    sess.proc.kill('SIGKILL');
  } catch {
    // ignore
  }
}

// Periodically reap idle RTSP streams
setInterval(() => {
  const now = Date.now();
  for (const [id, sess] of activeSessions.entries()) {
    if (sess.closed || now - sess.lastAccessedAt > IDLE_TTL_MS) {
      terminateSession(id);
    }
  }
}, 10_000).unref();

export async function startRtspStreamSession(params: {
  userId: string;
  projectId: string;
  streamUrl: string;
  transport?: string;
  fps?: number;
}): Promise<RtspSessionInfo & { initialFrameBase64: string }> {
  const parsed = validateStreamUrl(params.streamUrl);
  const maskedUrl = maskStreamCredentials(parsed);
  const transport: 'tcp' | 'udp' = params.transport === 'udp' ? 'udp' : 'tcp';
  const rawFps = Number(params.fps);
  const fps = Number.isFinite(rawFps) ? Math.max(1, Math.min(15, Math.round(rawFps))) : 6;

  // Replace any prior session owned by the same user/project so streams don't accumulate
  for (const [id, sess] of activeSessions.entries()) {
    if (sess.userId === params.userId && sess.projectId === params.projectId) {
      terminateSession(id);
    }
  }

  // Enforce global cap by evicting the least recently accessed session
  while (activeSessions.size >= MAX_ACTIVE_RTSP_SESSIONS) {
    let oldestId: string | null = null;
    let oldestTs = Infinity;
    for (const [id, sess] of activeSessions.entries()) {
      if (sess.lastAccessedAt < oldestTs) {
        oldestTs = sess.lastAccessedAt;
        oldestId = id;
      }
    }
    if (oldestId) terminateSession(oldestId);
    else break;
  }

  const args: string[] = ['-hide_banner', '-loglevel', 'error'];
  if (parsed.protocol === 'rtsp:' || parsed.protocol === 'rtsps:') {
    args.push('-rtsp_transport', transport);
  }
  args.push(
    '-fflags',
    'nobuffer',
    '-flags',
    'low_delay',
    '-i',
    parsed.toString(),
    '-an',
    '-vf',
    `fps=${fps},scale='min(1280,iw)':-2`,
    '-f',
    'image2pipe',
    '-vcodec',
    'mjpeg',
    '-q:v',
    '5',
    'pipe:1'
  );

  const proc = spawn('ffmpeg', args, {
    cwd: process.cwd(),
    shell: false,
    stdio: ['ignore', 'pipe', 'pipe'],
    windowsHide: true,
  });

  const sessionId = crypto.randomUUID();
  const sess: RtspSessionInternal = {
    id: sessionId,
    userId: params.userId,
    projectId: params.projectId,
    maskedUrl,
    transport,
    fps,
    proc,
    latestFrame: null,
    frameSeq: 0,
    lastFrameAt: 0,
    lastAccessedAt: Date.now(),
    lastError: null,
    closed: false,
  };
  activeSessions.set(sessionId, sess);

  let streamBuffer: Buffer = Buffer.alloc(0);
  let stderrTail = '';

  const firstFrame = await new Promise<Buffer>((resolve, reject) => {
    let settled = false;

    const timeout = setTimeout(() => {
      if (!settled) {
        settled = true;
        terminateSession(sessionId);
        reject(
          new Error(
            stderrTail.trim()
              ? `RTSP connection timed out (${maskedUrl}): ${stderrTail.trim().slice(-240)}`
              : `RTSP stream timed out waiting for first video frame (${maskedUrl}).`
          )
        );
      }
    }, 12_000);

    proc.stderr?.on('data', (chunk: Buffer) => {
      stderrTail = (stderrTail + chunk.toString('utf-8')).slice(-1500);
      sess.lastError = stderrTail.trim();
    });

    proc.stdout?.on('data', (chunk: Buffer) => {
      if (sess.closed) return;
      streamBuffer =
        streamBuffer.length + chunk.length > MAX_BUFFER_BYTES
          ? chunk
          : Buffer.concat([streamBuffer, chunk]);

      while (true) {
        const start = streamBuffer.indexOf(JPEG_SOI);
        if (start === -1) {
          streamBuffer = Buffer.alloc(0);
          break;
        }
        const end = streamBuffer.indexOf(JPEG_EOI, start + 2);
        if (end === -1) {
          if (start > 0) {
            streamBuffer = streamBuffer.subarray(start);
          }
          break;
        }

        const jpeg = Buffer.from(streamBuffer.subarray(start, end + 2));
        streamBuffer = streamBuffer.subarray(end + 2);

        sess.latestFrame = jpeg;
        sess.frameSeq += 1;
        sess.lastFrameAt = Date.now();

        if (!settled) {
          settled = true;
          clearTimeout(timeout);
          resolve(jpeg);
        }
      }
    });

    proc.on('error', (err) => {
      const msg =
        (err as NodeJS.ErrnoException).code === 'ENOENT'
          ? 'ffmpeg is not installed on the server runtime (required to decode RTSP streams).'
          : err.message;
      sess.lastError = msg;
      if (!settled) {
        settled = true;
        clearTimeout(timeout);
        terminateSession(sessionId);
        reject(new Error(msg));
      } else {
        terminateSession(sessionId);
      }
    });

    proc.on('close', (code) => {
      if (!settled) {
        settled = true;
        clearTimeout(timeout);
        terminateSession(sessionId);
        reject(
          new Error(
            stderrTail.trim()
              ? `RTSP stream failed (${stderrTail.trim().slice(-240)})`
              : `RTSP stream closed unexpectedly (exit code ${code ?? 'unknown'}).`
          )
        );
      } else {
        sess.closed = true;
      }
    });
  });

  return {
    sessionId,
    maskedUrl,
    transport,
    fps,
    frameSeq: sess.frameSeq,
    lastFrameAt: sess.lastFrameAt,
    alive: !sess.closed,
    initialFrameBase64: `data:image/jpeg;base64,${firstFrame.toString('base64')}`,
  };
}

export function getRtspLatestFrame(params: {
  sessionId: string;
  userId: string;
  projectId: string;
}): {
  frameBuffer: Buffer;
  frameSeq: number;
  lastFrameAt: number;
  maskedUrl: string;
} {
  const sess = activeSessions.get(params.sessionId);
  if (!sess || sess.userId !== params.userId || sess.projectId !== params.projectId) {
    throw new Error('RTSP stream session is not active or expired. Reconnect the stream.');
  }
  if (sess.closed && !sess.latestFrame) {
    throw new Error(
      sess.lastError
        ? `RTSP stream disconnected: ${sess.lastError.slice(-200)}`
        : 'RTSP stream disconnected.'
    );
  }
  if (!sess.latestFrame) {
    throw new Error('Waiting for RTSP video frame...');
  }
  sess.lastAccessedAt = Date.now();
  return {
    frameBuffer: sess.latestFrame,
    frameSeq: sess.frameSeq,
    lastFrameAt: sess.lastFrameAt,
    maskedUrl: sess.maskedUrl,
  };
}

export function stopRtspStreamSession(params: {
  sessionId?: string;
  userId: string;
  projectId: string;
}): boolean {
  let stopped = false;
  for (const [id, sess] of activeSessions.entries()) {
    if (
      sess.userId === params.userId &&
      sess.projectId === params.projectId &&
      (!params.sessionId || id === params.sessionId)
    ) {
      terminateSession(id);
      stopped = true;
    }
  }
  return stopped;
}
