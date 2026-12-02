import { drizzle, type NodePgDatabase } from 'drizzle-orm/node-postgres';
import pg from 'pg';
import * as schema from './schema.ts';

const { Pool } = pg;

export function isDatabaseConfigured(): boolean {
  return Boolean(
    (process.env.DB_HOST && process.env.DB_HOST.trim().length > 0) ||
      (process.env.PGHOST && process.env.PGHOST.trim().length > 0) ||
      (process.env.DATABASE_URL && process.env.DATABASE_URL.trim().length > 0)
  );
}

function buildPoolConfig(): pg.PoolConfig {
  const host = (process.env.DB_HOST || process.env.PGHOST || '').trim();
  const port = Number(process.env.DB_PORT || process.env.PGPORT || 5432);
  const database = (process.env.DB_NAME || process.env.PGDATABASE || 'postgres').trim();
  const user = (process.env.DB_USER || process.env.PGUSER || '').trim();
  const password = process.env.DB_PASSWORD ?? process.env.PGPASSWORD ?? '';

  if (host) {
    const isLocal = host === 'localhost' || host === '127.0.0.1';
    const useSsl =
      process.env.DB_SSL === 'false'
        ? false
        : process.env.DB_SSL === 'true' || !isLocal;

    return {
      host,
      port,
      database,
      user,
      password,
      ssl: useSsl ? { rejectUnauthorized: false } : false,
      max: 10,
      idleTimeoutMillis: 30000,
      connectionTimeoutMillis: 10000,
    };
  }

  const connectionString = process.env.DATABASE_URL?.trim();
  const isLocal =
    !connectionString ||
    connectionString.includes('localhost') ||
    connectionString.includes('127.0.0.1');

  return {
    connectionString,
    ssl: isLocal ? false : { rejectUnauthorized: false },
    max: 10,
    idleTimeoutMillis: 30000,
    connectionTimeoutMillis: 10000,
  };
}

let poolInstance: pg.Pool | null = null;
let dbInstance: NodePgDatabase<typeof schema> | null = null;

export function getPool(): pg.Pool {
  if (!isDatabaseConfigured()) {
    throw new Error(
      'PostgreSQL is not configured. Add DB_HOST, DB_PORT, DB_NAME, DB_USER, and DB_PASSWORD in Settings > Secrets.'
    );
  }
  if (!poolInstance) {
    poolInstance = new Pool(buildPoolConfig());
    poolInstance.on('error', (err) => {
      console.error('[DB] Unexpected pool error:', err.message);
    });
  }
  return poolInstance;
}

export function getDb(): NodePgDatabase<typeof schema> {
  if (!dbInstance) {
    dbInstance = drizzle(getPool(), { schema });
  }
  return dbInstance;
}

// Lazy proxy so existing imports `db.select()...` work seamlessly once configured
export const db: NodePgDatabase<typeof schema> = new Proxy(
  {} as NodePgDatabase<typeof schema>,
  {
    get(_target, prop, receiver) {
      const realDb = getDb();
      const value = Reflect.get(realDb, prop, receiver);
      return typeof value === 'function' ? value.bind(realDb) : value;
    },
  }
);

export async function verifyDatabaseConnection(): Promise<{
  ok: boolean;
  configured: boolean;
  error?: string;
}> {
  if (!isDatabaseConfigured()) {
    return {
      ok: false,
      configured: false,
      error:
        'DB_HOST, DB_PORT, DB_NAME, DB_USER, and DB_PASSWORD are not set in Settings > Secrets.',
    };
  }

  try {
    const client = await getPool().connect();
    try {
      await client.query('SELECT 1');
      return { ok: true, configured: true };
    } finally {
      client.release();
    }
  } catch (err) {
    return {
      ok: false,
      configured: true,
      error: err instanceof Error ? err.message : 'Database connection failed',
    };
  }
}
