import { useState, type FormEvent } from 'react';
import { ArrowRight, Loader2 } from 'lucide-react';
import { apiFetch, setAuthToken } from '../lib/api';
import type { User } from '../types';
import { BrandMark } from './BrandMark';

interface AuthViewProps {
  onAuthenticated: (user: User, token: string) => void;
  dbConfigured?: boolean;
  dbError?: string | null;
}

export function AuthView({
  onAuthenticated,
  dbConfigured = true,
  dbError = null,
}: AuthViewProps) {
  const [mode, setMode] = useState<'login' | 'register'>('login');
  const [email, setEmail] = useState('');
  const [name, setName] = useState('');
  const [password, setPassword] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    setLoading(true);
    try {
      const endpoint = mode === 'login' ? '/api/auth/login' : '/api/auth/register';
      const payload =
        mode === 'login' ? { email, password } : { email, name, password };
      const res = await apiFetch<{ user: User; token: string }>(endpoint, {
        method: 'POST',
        body: JSON.stringify(payload),
      });
      setAuthToken(res.token);
      onAuthenticated(res.user, res.token);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Authentication failed');
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="min-h-screen flex flex-col lg:flex-row bg-[#F8FAFC]">
      {/* Left Brand Panel matching Roboflow dark indigo rail aesthetic */}
      <div className="lg:w-[440px] shrink-0 bg-[#130F26] text-white p-8 lg:p-12 flex flex-col justify-between">
        <div>
          <div className="flex items-center gap-3">
            <BrandMark className="w-8 h-8" />
            <span className="font-display text-xl font-bold tracking-tight">
              DetectAnything
            </span>
          </div>

          <h1 className="font-display text-3xl font-bold tracking-tight mt-10 leading-tight text-balance">
            SAM Autodistill to YOLOv11 in one streamlined pipeline.
          </h1>
          <p className="text-slate-300 text-sm leading-relaxed mt-4">
            Upload your object dataset with chunked transfers, auto-label using natural language prompts, apply automated preprocessing and smart augmentation, and train production YOLO models with full metrics reports.
          </p>
        </div>

        <div className="mt-10 pt-6 border-t border-white/10 space-y-3 text-xs text-slate-300">
          <div className="flex items-center justify-between">
            <span>Base Foundation Teacher</span>
            <span className="font-mono text-[#D4FF00]">Grounding DINO + SAM</span>
          </div>
          <div className="flex items-center justify-between">
            <span>Target Architectures</span>
            <span className="font-mono text-teal-300">YOLOv11 · YOLOv8 · YOLOv5</span>
          </div>
          <div className="flex items-center justify-between">
            <span>Persistence & Storage</span>
            <span className="font-mono text-slate-200">PostgreSQL · RustFS</span>
          </div>
        </div>
      </div>

      {/* Right Form Panel */}
      <div className="flex-1 flex items-center justify-center p-6 lg:p-12">
        <div className="w-full max-w-md bg-white border border-slate-200 rounded-xl p-8">
          <div className="flex items-center justify-between mb-6">
            <div>
              <h2 className="font-display text-xl font-bold text-slate-900">
                {mode === 'login' ? 'Sign in to workspace' : 'Create your account'}
              </h2>
              <p className="text-xs text-slate-500 mt-1">
                {mode === 'login'
                  ? 'Access your datasets, annotations, and trained YOLO models.'
                  : 'Start training custom YOLO models with Autodistill.'}
              </p>
            </div>
          </div>

          {/* Segmented mode switcher */}
          <div className="grid grid-cols-2 gap-1 p-1 bg-slate-100 rounded-lg mb-6">
            <button
              type="button"
              onClick={() => {
                setMode('login');
                setError(null);
              }}
              className={`py-2 text-xs font-medium rounded-md transition-colors ${
                mode === 'login'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Sign In
            </button>
            <button
              type="button"
              onClick={() => {
                setMode('register');
                setError(null);
              }}
              className={`py-2 text-xs font-medium rounded-md transition-colors ${
                mode === 'register'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Create Account
            </button>
          </div>

          {!dbConfigured && (
            <div
              role="status"
              className="mb-4 rounded-lg border border-amber-200 bg-amber-50 px-3.5 py-2.5 text-xs text-amber-800"
            >
              <span className="font-semibold">PostgreSQL Setup Required:</span>{' '}
              Add <span className="font-mono">DB_HOST</span>,{' '}
              <span className="font-mono">DB_PORT</span>,{' '}
              <span className="font-mono">DB_NAME</span>,{' '}
              <span className="font-mono">DB_USER</span>, and{' '}
              <span className="font-mono">DB_PASSWORD</span> in{' '}
              <span className="font-semibold">Settings &gt; Secrets</span> to enable sign in and dataset persistence.
            </div>
          )}

          {dbConfigured && dbError && (
            <div
              role="alert"
              className="mb-4 rounded-lg border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs text-red-700"
            >
              Database connection issue: {dbError}
            </div>
          )}

          {error && (
            <div
              role="alert"
              className="mb-4 rounded-lg border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs text-red-700"
            >
              {error}
            </div>
          )}

          <form onSubmit={handleSubmit} className="space-y-4">
            {mode === 'register' && (
              <div>
                <label
                  htmlFor="auth-name"
                  className="block text-xs font-medium text-slate-700 mb-1.5"
                >
                  Full Name
                </label>
                <input
                  id="auth-name"
                  type="text"
                  required
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  placeholder="Muhammad Yunus"
                  className="w-full rounded-lg border border-slate-300 px-3.5 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-[#6927FF] focus:outline-none focus:ring-2 focus:ring-[#6927FF]/15"
                />
              </div>
            )}

            <div>
              <label
                htmlFor="auth-email"
                className="block text-xs font-medium text-slate-700 mb-1.5"
              >
                Email Address
              </label>
              <input
                id="auth-email"
                type="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="you@company.com"
                className="w-full rounded-lg border border-slate-300 px-3.5 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-[#6927FF] focus:outline-none focus:ring-2 focus:ring-[#6927FF]/15"
              />
            </div>

            <div>
              <label
                htmlFor="auth-password"
                className="block text-xs font-medium text-slate-700 mb-1.5"
              >
                Password
              </label>
              <input
                id="auth-password"
                type="password"
                required
                minLength={8}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="Minimum 8 characters"
                className="w-full rounded-lg border border-slate-300 px-3.5 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-[#6927FF] focus:outline-none focus:ring-2 focus:ring-[#6927FF]/15"
              />
            </div>

            <button
              type="submit"
              disabled={loading}
              className="w-full flex items-center justify-center gap-2 rounded-lg bg-[#6927FF] hover:bg-[#571CE0] disabled:opacity-60 text-white text-sm font-semibold py-2.5 px-4 transition-colors cursor-pointer"
            >
              {loading ? (
                <Loader2 className="w-4 h-4 animate-spin" />
              ) : (
                <>
                  <span>{mode === 'login' ? 'Sign In' : 'Create Workspace'}</span>
                  <ArrowRight className="w-4 h-4" />
                </>
              )}
            </button>
          </form>
        </div>
      </div>
    </div>
  );
}
