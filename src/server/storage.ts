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
const DEFAULT_BUCKET = process.env.RUSTFS_BUCKET || 'detectanything';

let s3Client: S3Client | null = null;
let bucketVerified = false;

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
  if (client) {
    try {
      await ensureBucket(bucket);
      const res = await client.send(
        new PutObjectCommand({
          Bucket: bucket,
          Key: key,
          Body: body,
          ContentType: contentType,
        })
      );
      return {
        bucket,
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

  const targetPath = resolveSafeLocalPath(bucket, key);
  await fs.mkdir(path.dirname(targetPath), { recursive: true });
  await fs.writeFile(targetPath, body);
  return {
    bucket,
    key,
    backend: 'local-rustfs',
    etag: crypto.createHash('md5').update(body).digest('hex'),
    sizeBytes: body.length,
  };
}

export async function getStorageObject(
  key: string,
  bucket: string = DEFAULT_BUCKET,
  preferredBackend?: string
): Promise<Buffer> {
  const client = getS3Client();
  if (client && preferredBackend !== 'local-rustfs') {
    try {
      const res = await client.send(
        new GetObjectCommand({
          Bucket: bucket,
          Key: key,
        })
      );
      if (res.Body) {
        const chunks: Uint8Array[] = [];
        const stream = res.Body as AsyncIterable<Uint8Array>;
        for await (const chunk of stream) {
          chunks.push(chunk);
        }
        return Buffer.concat(chunks);
      }
    } catch {
      // Fall back to local store if object was written locally
    }
  }

  const targetPath = resolveSafeLocalPath(bucket, key);
  return fs.readFile(targetPath);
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
          Bucket: bucket,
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
