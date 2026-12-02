import 'dotenv/config';
import { defineConfig } from 'drizzle-kit';

const host = process.env.DB_HOST || process.env.PGHOST || 'localhost';
const port = Number(process.env.DB_PORT || process.env.PGPORT || 5432);
const database = process.env.DB_NAME || process.env.PGDATABASE || 'postgres';
const user = process.env.DB_USER || process.env.PGUSER || 'postgres';
const password = process.env.DB_PASSWORD ?? process.env.PGPASSWORD ?? '';
const isLocal = host === 'localhost' || host === '127.0.0.1';
const ssl =
  process.env.DB_SSL === 'false'
    ? false
    : process.env.DB_SSL === 'true' || !isLocal
    ? { rejectUnauthorized: false }
    : false;

export default defineConfig({
  schema: './src/db/schema.ts',
  out: './drizzle',
  dialect: 'postgresql',
  tablesFilter: ['da_*'],
  dbCredentials: process.env.DATABASE_URL
    ? { url: process.env.DATABASE_URL }
    : {
        host,
        port,
        database,
        user,
        password,
        ssl,
      },
});
