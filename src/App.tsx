import { useEffect, useState } from 'react';
import {
  FolderKanban,
  Plus,
  LogOut,
  ArrowLeft,
  LayoutDashboard,
  UploadCloud,
  Sparkles,
  HeartPulse,
  Layers,
  LineChart,
  Rocket,
  Menu,
  X,
  Loader2,
  Cpu,
} from 'lucide-react';
import { apiFetch, setAuthToken } from './lib/api';
import type {
  User,
  Project,
  Batch,
  DatasetImage,
  Annotation,
  DatasetVersion,
  TrainingRun,
  SmartPlan,
  StorageSummary,
} from './types';
import { BrandMark } from './components/BrandMark';
import { AuthView } from './components/AuthView';
import { ProjectsHome } from './components/ProjectsHome';
import { RuntimeModelsView } from './components/RuntimeModelsView';
import { AuthImage } from './components/AuthImage';
import { ProjectOverview } from './components/ProjectOverview';
import { UploadView } from './components/UploadView';
import { AnnotateView } from './components/AnnotateView';
import { DatasetHealthView } from './components/DatasetHealthView';
import { VersionsTrainView } from './components/VersionsTrainView';
import { TrainingReportView } from './components/TrainingReportView';
import { ExportDeployView } from './components/ExportDeployView';
import { ManualEditorModal } from './components/ManualEditorModal';

type ProjectTab =
  | 'overview'
  | 'upload'
  | 'annotate'
  | 'health'
  | 'versions'
  | 'report'
  | 'export';

interface ProjectWorkspacePayload {
  project: Project;
  batches: Batch[];
  images: DatasetImage[];
  annotations: Annotation[];
  versions: DatasetVersion[];
  trainingRuns: TrainingRun[];
  smartPlan: SmartPlan;
  storage: StorageSummary;
}

export default function App() {
  const [user, setUser] = useState<User | null>(null);
  const [authChecking, setAuthChecking] = useState(true);

  const [projects, setProjects] = useState<Project[]>([]);
  const [storage, setStorage] = useState<StorageSummary | null>(null);
  const [loadingProjects, setLoadingProjects] = useState(false);
  const [openNewModalFromRail, setOpenNewModalFromRail] = useState(false);

  const [selectedProjectId, setSelectedProjectId] = useState<string | null>(null);
  const [homeView, setHomeView] = useState<'projects' | 'runtime'>('projects');
  const [activeTab, setActiveTab] = useState<ProjectTab>('overview');
  const [workspace, setWorkspace] = useState<ProjectWorkspacePayload | null>(null);
  const [loadingWorkspace, setLoadingWorkspace] = useState(false);

  const [editorImageId, setEditorImageId] = useState<string | null>(null);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [exportVersionId, setExportVersionId] = useState<string | null>(null);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const [dbConfigured, setDbConfigured] = useState(true);
  const [dbError, setDbError] = useState<string | null>(null);

  // Restore session via HttpOnly cookie on initial load
  useEffect(() => {
    async function checkSession() {
      try {
        const health = await apiFetch<{
          databaseConfigured?: boolean;
          databaseConnected?: boolean;
          databaseError?: string | null;
        }>('/api/health').catch(() => null);
        if (health) {
          setDbConfigured(health.databaseConfigured !== false);
          setDbError(health.databaseError || null);
        }
        const res = await apiFetch<{ user: User; token?: string }>('/api/auth/me');
        if (res.token) setAuthToken(res.token);
        setUser(res.user);
      } catch {
        setUser(null);
      } finally {
        setAuthChecking(false);
      }
    }
    void checkSession();
  }, []);

  async function refreshProjects() {
    setLoadingProjects(true);
    try {
      const res = await apiFetch<{
        projects: Project[];
        storage: StorageSummary;
      }>('/api/projects');
      setProjects(res.projects);
      setStorage(res.storage);
    } finally {
      setLoadingProjects(false);
    }
  }

  async function refreshWorkspace(projId: string) {
    setLoadingWorkspace((prev) => (workspace?.project.id === projId ? prev : true));
    try {
      const res = await apiFetch<ProjectWorkspacePayload>(
        `/api/projects/${projId}`
      );
      setWorkspace(res);
      setStorage(res.storage);
    } finally {
      setLoadingWorkspace(false);
    }
  }

  useEffect(() => {
    if (user) {
      void refreshProjects();
    }
  }, [user?.id]);

  useEffect(() => {
    if (user && selectedProjectId) {
      void refreshWorkspace(selectedProjectId);
    } else {
      setWorkspace(null);
    }
  }, [user?.id, selectedProjectId]);

  async function handleLogout() {
    try {
      await apiFetch('/api/auth/logout', { method: 'POST', body: JSON.stringify({}) });
    } catch {
      // Ignore logout network issues
    }
    setAuthToken(null);
    setUser(null);
    setSelectedProjectId(null);
    setWorkspace(null);
    setProjects([]);
  }

  if (authChecking) {
    return (
      <div className="min-h-screen bg-[#F8FAFC] flex items-center justify-center text-slate-500 text-sm">
        <Loader2 className="w-5 h-5 animate-spin mr-2 text-[#6927FF]" />
        <span>Loading DetectAnything...</span>
      </div>
    );
  }

  if (!user) {
    return (
      <AuthView
        dbConfigured={dbConfigured}
        dbError={dbError}
        onAuthenticated={(u, tok) => {
          setAuthToken(tok);
          setUser(u);
        }}
      />
    );
  }

  const userInitials = user.name
    .split(' ')
    .map((p) => p[0])
    .join('')
    .slice(0, 2)
    .toUpperCase();

  const navGroups: Array<{
    section: string;
    items: Array<{
      id: ProjectTab;
      label: string;
      icon: typeof LayoutDashboard;
      badge?: string;
    }>;
  }> = [
    {
      section: 'Data',
      items: [
        { id: 'overview', label: 'Overview', icon: LayoutDashboard },
        { id: 'upload', label: 'Upload Data', icon: UploadCloud },
        { id: 'annotate', label: 'Annotate', icon: Sparkles },
        {
          id: 'health',
          label: 'Dataset',
          icon: HeartPulse,
          badge: workspace ? String(workspace.images.length) : undefined,
        },
      ],
    },
    {
      section: 'Models',
      items: [
        { id: 'versions', label: 'Versions & Train', icon: Layers },
        { id: 'report', label: 'Training Report', icon: LineChart },
      ],
    },
    {
      section: 'Deploy',
      items: [{ id: 'export', label: 'Export & Test', icon: Rocket }],
    },
  ];

  const renderProjectSidebarContent = () => {
    if (!workspace) return null;
    const thumbImg = workspace.images[0];
    return (
      <div className="flex flex-col h-full">
        <div className="p-3.5 border-b border-slate-100">
          <button
            type="button"
            onClick={() => {
              setSelectedProjectId(null);
              setHomeView('projects');
              setMobileSidebarOpen(false);
              void refreshProjects();
            }}
            className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-500 hover:text-slate-900 mb-3 cursor-pointer"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            <span>All Projects</span>
          </button>

          <div className="h-20 w-full rounded-lg overflow-hidden bg-slate-100 border border-slate-200 mb-2.5">
            {thumbImg ? (
              <AuthImage
                imageId={thumbImg.id}
                alt={workspace.project.name}
                className="w-full h-full object-cover"
              />
            ) : (
              <div className="w-full h-full flex items-center justify-center text-[11px] text-slate-400">
                No preview yet
              </div>
            )}
          </div>

          <h2 className="font-display text-sm font-bold text-slate-900 truncate">
            {workspace.project.name}
          </h2>
          <p className="text-[11px] text-slate-500 mt-0.5 truncate">
            {workspace.project.taskType === 'instance-segmentation'
              ? 'Instance Segmentation'
              : 'Object Detection'}
          </p>
        </div>

        <nav className="flex-1 overflow-y-auto p-3 space-y-5">
          {navGroups.map((group) => (
            <div key={group.section}>
              <div className="px-2.5 mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                {group.section}
              </div>
              <div className="space-y-1">
                {group.items.map((item) => {
                  const Icon = item.icon;
                  const active = activeTab === item.id;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      onClick={() => {
                        setActiveTab(item.id);
                        setMobileSidebarOpen(false);
                      }}
                      className={`w-full flex items-center justify-between gap-2 px-2.5 py-2 rounded-lg text-xs font-medium transition-colors cursor-pointer ${
                        active
                          ? 'bg-[#F5F3FF] text-[#5B21B6] border border-[#6927FF]/35'
                          : 'text-slate-600 hover:bg-slate-50 hover:text-slate-900 border border-transparent'
                      }`}
                    >
                      <span className="flex items-center gap-2.5 min-w-0">
                        <Icon
                          className={`w-4 h-4 shrink-0 ${
                            active ? 'text-[#6927FF]' : 'text-slate-400'
                          }`}
                        />
                        <span className="truncate">{item.label}</span>
                      </span>
                      {item.badge !== undefined && (
                        <span className="font-mono text-[11px] text-slate-400 tabular-nums">
                          {item.badge}
                        </span>
                      )}
                    </button>
                  );
                })}
              </div>
            </div>
          ))}
        </nav>
      </div>
    );
  };

  return (
    <div className="min-h-screen flex bg-[#F8FAFC] text-slate-900">
      {/* Left Primary Dark Rail (#130F26) matching Roboflow reference */}
      <aside className="hidden md:flex w-14 shrink-0 bg-[#130F26] text-white flex-col items-center py-3.5 justify-between z-30">
        <div className="flex flex-col items-center gap-3">
          <button
            type="button"
            onClick={() => {
              setSelectedProjectId(null);
              setHomeView('projects');
              void refreshProjects();
            }}
            title="DetectAnything Home"
            className="p-1 rounded-lg hover:bg-white/10 transition-colors cursor-pointer"
          >
            <BrandMark className="w-8 h-8" />
          </button>

          <div className="w-6 h-px bg-white/10 my-1" />

          <button
            type="button"
            onClick={() => {
              setSelectedProjectId(null);
              setHomeView('projects');
              void refreshProjects();
            }}
            title="Projects"
            className={`w-9 h-9 rounded-lg flex items-center justify-center transition-colors cursor-pointer ${
              !selectedProjectId && homeView === 'projects'
                ? 'bg-[#2E235C] text-white'
                : 'text-slate-400 hover:text-white hover:bg-white/10'
            }`}
          >
            <FolderKanban className="w-4 h-4" />
          </button>

          <button
            type="button"
            onClick={() => {
              setSelectedProjectId(null);
              setHomeView('runtime');
            }}
            title="Vision Runtime & Models"
            className={`w-9 h-9 rounded-lg flex items-center justify-center transition-colors cursor-pointer ${
              !selectedProjectId && homeView === 'runtime'
                ? 'bg-[#2E235C] text-white'
                : 'text-slate-400 hover:text-white hover:bg-white/10'
            }`}
          >
            <Cpu className="w-4 h-4" />
          </button>

          <button
            type="button"
            onClick={() => {
              setSelectedProjectId(null);
              setHomeView('projects');
              setOpenNewModalFromRail(true);
            }}
            title="New Project"
            className="w-9 h-9 rounded-lg flex items-center justify-center text-slate-400 hover:text-white hover:bg-white/10 transition-colors cursor-pointer"
          >
            <Plus className="w-4 h-4" />
          </button>
        </div>

        <div className="flex flex-col items-center gap-3">
          <div
            title={`${user.name} (${user.email})`}
            className="w-8 h-8 rounded-full bg-[#6927FF] text-white text-xs font-bold flex items-center justify-center select-none"
          >
            {userInitials}
          </div>
          <button
            type="button"
            onClick={handleLogout}
            title="Sign Out"
            className="w-9 h-9 rounded-lg flex items-center justify-center text-slate-400 hover:text-red-300 hover:bg-white/10 transition-colors cursor-pointer"
          >
            <LogOut className="w-4 h-4" />
          </button>
        </div>
      </aside>

      {/* Secondary Project Sidebar (Desktop) */}
      {selectedProjectId && workspace && (
        <aside className="hidden lg:block w-56 shrink-0 bg-white border-r border-slate-200">
          {renderProjectSidebarContent()}
        </aside>
      )}

      {/* Mobile Slide-Over Sidebar */}
      {mobileSidebarOpen && selectedProjectId && workspace && (
        <div className="fixed inset-0 z-40 lg:hidden flex">
          <div
            className="fixed inset-0 bg-slate-900/50"
            onClick={() => setMobileSidebarOpen(false)}
          />
          <aside className="relative w-64 max-w-[80vw] bg-white h-full z-50 border-r border-slate-200 flex flex-col">
            <div className="flex items-center justify-between px-4 py-3 border-b border-slate-100">
              <span className="font-display text-sm font-bold text-slate-900">
                DetectAnything
              </span>
              <button
                type="button"
                onClick={() => setMobileSidebarOpen(false)}
                aria-label="Close navigation"
                className="p-1 text-slate-500 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="flex-1 overflow-y-auto">
              {renderProjectSidebarContent()}
            </div>
          </aside>
        </div>
      )}

      {/* Right Main Area */}
      <div className="flex-1 flex flex-col min-w-0 min-h-screen">
        {/* Compact Mobile Top Bar */}
        <header className="md:hidden h-13 shrink-0 bg-[#130F26] text-white px-4 flex items-center justify-between">
          <div className="flex items-center gap-2.5 min-w-0">
            {selectedProjectId && (
              <button
                type="button"
                onClick={() => setMobileSidebarOpen(true)}
                aria-label="Open project menu"
                className="p-1.5 rounded-md hover:bg-white/10 cursor-pointer"
              >
                <Menu className="w-5 h-5" />
              </button>
            )}
            <button
              type="button"
              onClick={() => {
                setSelectedProjectId(null);
                setHomeView('projects');
              }}
              className="flex items-center gap-2 min-w-0 cursor-pointer"
            >
              <BrandMark className="w-6 h-6 shrink-0" />
              <span className="font-display text-sm font-bold truncate">
                {workspace?.project.name || 'DetectAnything'}
              </span>
            </button>
          </div>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => {
                setSelectedProjectId(null);
                setHomeView('runtime');
              }}
              aria-label="Vision Runtime & Models"
              title="Vision Runtime & Models"
              className={`p-1.5 rounded-md cursor-pointer ${
                !selectedProjectId && homeView === 'runtime'
                  ? 'bg-[#2E235C] text-white'
                  : 'text-slate-300 hover:text-white hover:bg-white/10'
              }`}
            >
              <Cpu className="w-4 h-4" />
            </button>
            <button
              type="button"
              onClick={handleLogout}
              aria-label="Sign out"
              className="p-1.5 text-slate-300 hover:text-white cursor-pointer"
            >
              <LogOut className="w-4 h-4" />
            </button>
          </div>
        </header>

        {/* Desktop Tablet-only Drawer Trigger when inside a project on md..lg */}
        {selectedProjectId && (
          <div className="hidden md:flex lg:hidden h-12 shrink-0 bg-white border-b border-slate-200 px-4 items-center justify-between">
            <button
              type="button"
              onClick={() => setMobileSidebarOpen(true)}
              className="inline-flex items-center gap-2 text-xs font-semibold text-slate-700 cursor-pointer"
            >
              <Menu className="w-4 h-4" />
              <span>{workspace?.project.name || 'Project Menu'}</span>
            </button>
            <span className="text-xs text-slate-500 capitalize">{activeTab}</span>
          </div>
        )}

        {/* Viewport Content */}
        {!selectedProjectId ? (
          homeView === 'runtime' ? (
            <RuntimeModelsView />
          ) : (
            <ProjectsHome
              projects={projects}
              storage={storage}
              loading={loadingProjects}
              onSelectProject={(id) => {
                setSelectedProjectId(id);
                setActiveTab('overview');
              }}
              onRefresh={refreshProjects}
              externalOpenNewModal={openNewModalFromRail}
              onCloseExternalModal={() => setOpenNewModalFromRail(false)}
            />
          )
        ) : loadingWorkspace && !workspace ? (
          <div className="flex-1 flex items-center justify-center text-slate-500 text-sm">
            <Loader2 className="w-5 h-5 animate-spin mr-2 text-[#6927FF]" />
            <span>Loading project workspace...</span>
          </div>
        ) : workspace ? (
          <main className="flex-1 overflow-y-auto p-5 sm:p-7 lg:p-8">
            <div className="max-w-6xl mx-auto">
              {activeTab === 'overview' && (
                <ProjectOverview
                  project={workspace.project}
                  images={workspace.images}
                  annotations={workspace.annotations}
                  latestRun={workspace.trainingRuns[0] || null}
                  storage={workspace.storage}
                  onNavigateTab={(t) => setActiveTab(t as ProjectTab)}
                  onRefresh={() => refreshWorkspace(workspace.project.id)}
                />
              )}

              {activeTab === 'upload' && (
                <UploadView
                  project={workspace.project}
                  images={workspace.images}
                  storage={workspace.storage}
                  onRefresh={() => refreshWorkspace(workspace.project.id)}
                  onProceedToAnnotate={() => setActiveTab('annotate')}
                />
              )}

              {activeTab === 'annotate' && (
                <AnnotateView
                  project={workspace.project}
                  images={workspace.images}
                  annotations={workspace.annotations}
                  onRefresh={() => refreshWorkspace(workspace.project.id)}
                  onOpenEditor={(imgId) => setEditorImageId(imgId)}
                  onProceedToTrain={() => setActiveTab('versions')}
                  onProjectDeleted={async () => {
                    setSelectedProjectId(null);
                    setWorkspace(null);
                    setHomeView('projects');
                    await refreshProjects();
                  }}
                />
              )}

              {activeTab === 'health' && (
                <DatasetHealthView
                  project={workspace.project}
                  images={workspace.images}
                  annotations={workspace.annotations}
                  onOpenEditor={(imgId) => setEditorImageId(imgId)}
                />
              )}

              {activeTab === 'versions' && (
                <VersionsTrainView
                  project={workspace.project}
                  images={workspace.images}
                  versions={workspace.versions}
                  trainingRuns={workspace.trainingRuns}
                  smartPlan={workspace.smartPlan}
                  onRefresh={() => refreshWorkspace(workspace.project.id)}
                  onTrainingStarted={(runId) => {
                    setSelectedRunId(runId);
                    setActiveTab('report');
                  }}
                  onExportVersion={(verId) => {
                    setExportVersionId(verId);
                    setActiveTab('export');
                  }}
                />
              )}

              {activeTab === 'report' && (
                <TrainingReportView
                  project={workspace.project}
                  versions={workspace.versions}
                  trainingRuns={workspace.trainingRuns}
                  annotations={workspace.annotations}
                  selectedRunId={selectedRunId}
                  onSelectRun={(id) => setSelectedRunId(id)}
                  onExportVersion={(verId) => {
                    setExportVersionId(verId);
                    setActiveTab('export');
                  }}
                  onGoToTrain={() => setActiveTab('versions')}
                  onRunFinished={() => refreshWorkspace(workspace.project.id)}
                />
              )}

              {activeTab === 'export' && (
                <ExportDeployView
                  project={workspace.project}
                  versions={workspace.versions}
                  trainingRuns={workspace.trainingRuns}
                  initialVersionId={exportVersionId}
                />
              )}
            </div>
          </main>
        ) : null}
      </div>

      {/* Dark-Canvas Manual Annotation Editor Overlay */}
      {editorImageId && workspace && (
        <ManualEditorModal
          project={workspace.project}
          images={workspace.images}
          allAnnotations={workspace.annotations}
          initialImageId={editorImageId}
          onClose={() => setEditorImageId(null)}
          onRefresh={() => refreshWorkspace(workspace.project.id)}
          onGoToTrain={() => setActiveTab('versions')}
        />
      )}
    </div>
  );
}
