import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import {
  S3Client,
  PutObjectCommand,
  GetObjectCommand,
  DeleteObjectCommand,
  HeadBucketCommand,
  CreateBucketCommand,
} from '@aws-sdk/client-s3';

const LOCAL_RUSTFS_ROOT = path.resolve(process.cwd(), '.rustfs-local');

function normalizeRemoteBucket(raw: string | undefined): string {
  const trimmed = (raw || '').trim();
  if (!trimmed || /[:/\s]/.test(trimmed)) {
    return 'detectanything';
  }
  const clean = trimmed.toLowerCase().replace(/[^a-z0-9.-]/g, '-').replace(/^-+|-+$/g, '');
  return clean.length >= 3 && clean.length <= 63 ? clean : 'detectanything';
}

const DEFAULT_BUCKET = normalizeRemoteBucket(process.env.RUSTFS_BUCKET);

let s3Client: S3Client | null = null;
let bucketVerified = false;

export class StorageNotFoundError extends Error {
  code = 'ENOENT';
  constructor(message: string) {
    super(message);
    this.name = 'StorageNotFoundError';
  }
}

export function isStorageNotFoundError(err: unknown): boolean {
  if (!err || typeof err !== 'object') return false;
  if (err instanceof StorageNotFoundError) return true;
  const rec = err as { code?: unknown; name?: unknown; $metadata?: { httpStatusCode?: number } };
  return (
    rec.code === 'ENOENT' ||
    rec.name === 'NoSuchKey' ||
    rec.name === 'NotFound' ||
    rec.$metadata?.httpStatusCode === 404
  );
}

export function isRustfsRemoteConfigured(): boolean {
  return Boolean(
    process.env.RUSTFS_ENDPOINT &&
      process.env.RUSTFS_ACCESS_KEY &&
      process.env.RUSTFS_SECRET_KEY
  );
}

function getS3Client(): S3Client | null {
  if (!isRustfsRemoteConfigured()) return null;
  if (!s3Client) {
    s3Client = new S3Client({
      endpoint: process.env.RUSTFS_ENDPOINT,
      region: process.env.RUSTFS_REGION || 'us-east-1',
      credentials: {
        accessKeyId: process.env.RUSTFS_ACCESS_KEY || '',
        secretAccessKey: process.env.RUSTFS_SECRET_KEY || '',
      },
      forcePathStyle: true, // Required for RustFS S3-compatible path-style endpoints
    });
  }
  return s3Client;
}

async function ensureBucket(bucket: string): Promise<void> {
  const client = getS3Client();
  if (!client || bucketVerified) return;
  try {
    await client.send(new HeadBucketCommand({ Bucket: bucket }));
    bucketVerified = true;
  } catch {
    try {
      await client.send(new CreateBucketCommand({ Bucket: bucket }));
      bucketVerified = true;
    } catch {
      // Bucket may already exist or creation requires admin perms; continue
    }
  }
}

function resolveSafeLocalPath(bucket: string, key: string): string {
  const safeBucket = bucket.replace(/[^a-zA-Z0-9._-]/g, '_');
  const cleanKey = key.replace(/^\/+/, '');
  const bucketDir = path.resolve(LOCAL_RUSTFS_ROOT, safeBucket);
  const resolved = path.resolve(bucketDir, cleanKey);
  if (!resolved.startsWith(bucketDir + path.sep)) {
    throw new Error('Invalid storage object key path');
  }
  return resolved;
}

export interface StoredObjectResult {
  bucket: string;
  key: string;
  backend: 'rustfs' | 'local-rustfs';
  etag: string;
  sizeBytes: number;
}

export async function putStorageObject(
  key: string,
  body: Buffer,
  contentType: string,
  bucket: string = DEFAULT_BUCKET
): Promise<StoredObjectResult> {
  const client = getS3Client();
  const s3Bucket = normalizeRemoteBucket(bucket);
  if (client) {
    try {
      await ensureBucket(s3Bucket);
      const res = await client.send(
        new PutObjectCommand({
          Bucket: s3Bucket,
          Key: key,
          Body: body,
          ContentType: contentType,
        })
      );
      return {
        bucket: s3Bucket,
        key,
        backend: 'rustfs',
        etag: res.ETag || crypto.createHash('md5').update(body).digest('hex'),
        sizeBytes: body.length,
      };
    } catch (err) {
      console.warn(
        '[RustFS] Remote PutObject failed, falling back to local RustFS bucket store:',
        err instanceof Error ? err.message : String(err)
      );
    }
  }

  const targetBucket = bucket || DEFAULT_BUCKET;
  const targetPath = resolveSafeLocalPath(targetBucket, key);
  await fs.mkdir(path.dirname(targetPath), { recursive: true });
  await fs.writeFile(targetPath, body);
  return {
    bucket: targetBucket,
    key,
    backend: 'local-rustfs',
    etag: crypto.createHash('md5').update(body).digest('hex'),
    sizeBytes: body.length,
  };
}

async function readRemoteObject(
  client: S3Client,
  bucket: string,
  key: string
): Promise<Buffer> {
  const res = await client.send(
    new GetObjectCommand({
      Bucket: bucket,
      Key: key,
    })
  );
  if (!res.Body) {
    throw new StorageNotFoundError(`Empty response body for key ${key}`);
  }
  const chunks: Uint8Array[] = [];
  const stream = res.Body as AsyncIterable<Uint8Array>;
  for await (const chunk of stream) {
    chunks.push(chunk);
  }
  return Buffer.concat(chunks);
}

export async function getStorageObject(
  key: string,
  bucket: string = DEFAULT_BUCKET,
  preferredBackend?: string
): Promise<Buffer> {
  const client = getS3Client();
  const remoteBuckets = Array.from(
    new Set([normalizeRemoteBucket(bucket), DEFAULT_BUCKET].filter(Boolean))
  );

  // 1. Try remote RustFS S3 first when it was stored remotely
  if (client && preferredBackend !== 'local-rustfs') {
    for (const rb of remoteBuckets) {
      try {
        return await readRemoteObject(client, rb, key);
      } catch {
        // Try next bucket or local store
      }
    }
  }

  // 2. Try local .rustfs-local store across requested and default buckets
  const localBuckets = Array.from(new Set([bucket, DEFAULT_BUCKET].filter(Boolean)));
  for (const lb of localBuckets) {
    try {
      const targetPath = resolveSafeLocalPath(lb, key);
      return await fs.readFile(targetPath);
    } catch (err) {
      if (!isStorageNotFoundError(err)) {
        throw err;
      }
    }
  }

  // 3. Last resort: if preferredBackend was 'local-rustfs' but local cache was evicted while remote S3 exists
  if (client && preferredBackend === 'local-rustfs') {
    for (const rb of remoteBuckets) {
      try {
        return await readRemoteObject(client, rb, key);
      } catch {
        // Not on remote either
      }
    }
  }

  throw new StorageNotFoundError(`Storage object not found: ${key}`);
}

export async function deleteStorageObject(
  key: string,
  bucket: string = DEFAULT_BUCKET,
  preferredBackend?: string
): Promise<void> {
  const client = getS3Client();
  if (client && preferredBackend !== 'local-rustfs') {
    try {
      await client.send(
        new DeleteObjectCommand({
          Bucket: normalizeRemoteBucket(bucket),
          Key: key,
        })
      );
    } catch {
      // Ignore missing remote object
    }
  }

  try {
    const targetPath = resolveSafeLocalPath(bucket, key);
    await fs.unlink(targetPath);
  } catch {
    // Ignore missing local file
  }
}

export function getStorageConfigSummary() {
  return {
    mode: isRustfsRemoteConfigured() ? 'rustfs' : 'local-rustfs',
    endpoint: process.env.RUSTFS_ENDPOINT || 'local-rustfs://.rustfs-local',
    bucket: DEFAULT_BUCKET,
    region: process.env.RUSTFS_REGION || 'us-east-1',
  };
}
