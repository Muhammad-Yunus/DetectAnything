import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';

export interface HuggingFaceRepoAccessResult {
  repoId: string;
  label: string;
  url: string;
  fileChecked: string;
  status: 'approved' | 'pending_or_restricted' | 'invalid_token' | 'no_token' | 'error';
  httpStatus: number | null;
  gatedMode: string | null;
  message: string;
}

export interface HuggingFaceAccessStatus {
  hasToken: boolean;
  tokenSource: 'input' | 'config' | 'cli_cache' | 'none';
  tokenValid: boolean;
  username: string | null;
  fullname: string | null;
  tokenType: string | null;
  canReadGatedRepos: boolean | null;
  checkedAt: string;
  repos: HuggingFaceRepoAccessResult[];
}

interface TargetGatedRepo {
  repoId: string;
  label: string;
  url: string;
  fileChecked: string;
}

const TARGET_REPOS: TargetGatedRepo[] = [
  {
    repoId: 'facebook/sam3',
    label: 'SAM 3 (facebook/sam3 & sam3.pt)',
    url: 'https://huggingface.co/facebook/sam3',
    fileChecked: 'sam3.pt',
  },
  {
    repoId: 'facebook/sam3.1',
    label: 'SAM 3.1 (sam3.1_multiplex.pt)',
    url: 'https://huggingface.co/facebook/sam3.1',
    fileChecked: 'sam3.1_multiplex.pt',
  },
];

async function resolveCandidateHfToken(overrideToken?: string): Promise<{
  token: string;
  source: HuggingFaceAccessStatus['tokenSource'];
}> {
  const manual = typeof overrideToken === 'string' ? overrideToken.trim() : '';
  if (manual) {
    return { token: manual.slice(0, 500), source: 'input' };
  }

  const envToken = (
    process.env.HF_TOKEN ||
    process.env.HUGGINGFACE_HUB_TOKEN ||
    ''
  ).trim();
  if (envToken) {
    return { token: envToken, source: 'config' };
  }

  const candidatePaths: string[] = [];
  if (process.env.HF_HOME) {
    candidatePaths.push(path.join(process.env.HF_HOME, 'token'));
  }
  const home = os.homedir();
  candidatePaths.push(
    path.join(home, '.cache', 'huggingface', 'token'),
    path.join(home, '.huggingface', 'token')
  );

  for (const tokenPath of candidatePaths) {
    try {
      const content = (await fs.readFile(tokenPath, 'utf-8')).trim();
      if (content) {
        return { token: content, source: 'cli_cache' };
      }
    } catch {
      // Ignore missing token cache files
    }
  }

  return { token: '', source: 'none' };
}

async function fetchRepoGatedMode(
  repoId: string,
  headers: Record<string, string>
): Promise<string | null> {
  try {
    const res = await fetch(`https://huggingface.co/api/models/${repoId}`, {
      headers,
      signal: AbortSignal.timeout(8000),
    });
    if (!res.ok) return null;
    const json = (await res.json()) as { gated?: boolean | string };
    if (typeof json.gated === 'string') return json.gated;
    if (json.gated === true) return 'gated';
    return null;
  } catch {
    return null;
  }
}

async function checkSingleRepoAccess(
  target: TargetGatedRepo,
  token: string,
  tokenValid: boolean,
  canReadGatedRepos: boolean | null
): Promise<HuggingFaceRepoAccessResult> {
  const authHeaders: Record<string, string> = token
    ? { Authorization: `Bearer ${token}` }
    : {};

  const gatedMode = await fetchRepoGatedMode(target.repoId, authHeaders);

  if (!token) {
    return {
      repoId: target.repoId,
      label: target.label,
      url: target.url,
      fileChecked: target.fileChecked,
      status: 'no_token',
      httpStatus: null,
      gatedMode,
      message: 'HF_TOKEN belum diisi. Masukkan token Hugging Face lalu cek ulang.',
    };
  }

  if (!tokenValid) {
    return {
      repoId: target.repoId,
      label: target.label,
      url: target.url,
      fileChecked: target.fileChecked,
      status: 'invalid_token',
      httpStatus: 401,
      gatedMode,
      message: 'HF_TOKEN tidak valid atau kedaluwarsa (HTTP 401).',
    };
  }

  const resolveUrl = `https://huggingface.co/${target.repoId}/resolve/main/${target.fileChecked}`;

  try {
    const headRes = await fetch(resolveUrl, {
      method: 'HEAD',
      headers: authHeaders,
      redirect: 'manual',
      signal: AbortSignal.timeout(10000),
    });

    const xErrCode = (headRes.headers.get('x-error-code') || '').trim();
    const xErrMsg = (headRes.headers.get('x-error-message') || '').trim();

    if (
      headRes.status === 200 ||
      headRes.status === 301 ||
      headRes.status === 302 ||
      headRes.status === 307 ||
      headRes.status === 308
    ) {
      return {
        repoId: target.repoId,
        label: target.label,
        url: target.url,
        fileChecked: target.fileChecked,
        status: 'approved',
        httpStatus: headRes.status,
        gatedMode,
        message: 'Approved — akses disetujui dan siap download.',
      };
    }

    if (headRes.status === 403 || headRes.status === 401) {
      let detailMsg = '';
      if (canReadGatedRepos === false) {
        detailMsg =
          'Token fine-grained tidak memiliki izin "Read access to contents of all public gated repos".';
      } else if (/pending|review|awaiting|submitted/i.test(xErrMsg)) {
        detailMsg =
          'Pending review — permintaan akses masih menunggu persetujuan Meta.';
      } else if (headRes.status === 403) {
        detailMsg =
          xErrMsg ||
          'Pending / Restricted (HTTP 403) — akses belum disetujui atau syarat gated repo belum diterima.';
      } else {
        detailMsg =
          xErrMsg ||
          'Token valid, tetapi akses ke gated repo belum dibuka atau disetujui (HTTP 401).';
      }

      if (xErrCode && !detailMsg.includes(xErrCode)) {
        detailMsg = `${detailMsg} [${xErrCode}]`;
      }

      return {
        repoId: target.repoId,
        label: target.label,
        url: target.url,
        fileChecked: target.fileChecked,
        status: 'pending_or_restricted',
        httpStatus: headRes.status,
        gatedMode,
        message: detailMsg,
      };
    }

    return {
      repoId: target.repoId,
      label: target.label,
      url: target.url,
      fileChecked: target.fileChecked,
      status: 'error',
      httpStatus: headRes.status,
      gatedMode,
      message: xErrMsg || `Hugging Face mengembalikan HTTP ${headRes.status}.`,
    };
  } catch (err) {
    return {
      repoId: target.repoId,
      label: target.label,
      url: target.url,
      fileChecked: target.fileChecked,
      status: 'error',
      httpStatus: null,
      gatedMode,
      message:
        err instanceof Error
          ? `Gagal menghubungi Hugging Face: ${err.message}`
          : 'Gagal menghubungi Hugging Face.',
    };
  }
}

export async function checkHuggingFaceGatedAccess(
  overrideToken?: string
): Promise<HuggingFaceAccessStatus> {
  const { token, source } = await resolveCandidateHfToken(overrideToken);
  const checkedAt = new Date().toISOString();

  if (!token) {
    const repos = await Promise.all(
      TARGET_REPOS.map((repo) => checkSingleRepoAccess(repo, '', false, null))
    );
    return {
      hasToken: false,
      tokenSource: 'none',
      tokenValid: false,
      username: null,
      fullname: null,
      tokenType: null,
      canReadGatedRepos: null,
      checkedAt,
      repos,
    };
  }

  let tokenValid = false;
  let username: string | null = null;
  let fullname: string | null = null;
  let tokenType: string | null = null;
  let canReadGatedRepos: boolean | null = null;

  try {
    const whoRes = await fetch('https://huggingface.co/api/whoami-v2', {
      headers: { Authorization: `Bearer ${token}` },
      signal: AbortSignal.timeout(10000),
    });

    if (whoRes.ok) {
      const whoJson = (await whoRes.json()) as {
        name?: string;
        fullname?: string;
        auth?: {
          type?: string;
          accessToken?: {
            role?: string;
            fineGrained?: {
              canReadGatedRepos?: boolean;
            };
          };
        };
      };
      tokenValid = true;
      username = whoJson.name || null;
      fullname = whoJson.fullname || null;
      const role = whoJson.auth?.accessToken?.role || null;
      tokenType = role || whoJson.auth?.type || null;

      if (role === 'fineGrained') {
        const fgFlag = whoJson.auth?.accessToken?.fineGrained?.canReadGatedRepos;
        canReadGatedRepos = typeof fgFlag === 'boolean' ? fgFlag : null;
      } else if (role === 'read' || role === 'write') {
        canReadGatedRepos = true;
      }
    }
  } catch {
    // Keep tokenValid=false on network/auth failure
  }

  const repos = await Promise.all(
    TARGET_REPOS.map((repo) =>
      checkSingleRepoAccess(repo, token, tokenValid, canReadGatedRepos)
    )
  );

  return {
    hasToken: true,
    tokenSource: source,
    tokenValid,
    username,
    fullname,
    tokenType,
    canReadGatedRepos,
    checkedAt,
    repos,
  };
}
