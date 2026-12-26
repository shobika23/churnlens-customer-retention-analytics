import { useMemo, useState } from 'react';
import {
  BarChart3,
  BookOpen,
  Code2,
  Menu,
  SlidersHorizontal,
  X,
} from 'lucide-react';
import {
  DEFAULT_INPUTS,
  type CustomerFeatures,
  type ValidationIssue,
} from './ml/schema';
import {
  ModelUnavailableError,
  loadModel,
  predictCustomerChurn,
  type PredictionResult,
} from './ml/modelLoader';
import {
  PredictView,
  type PredictionHistoryItem,
} from './components/PredictView';
import { InsightsView } from './components/InsightsView';
import { ArchitectureView } from './components/ArchitectureView';
import { CodeExportView } from './components/CodeExportView';

type ActivePage = 'predict' | 'insights' | 'architecture' | 'code';

const NAV_ITEMS: { id: ActivePage; label: string; icon: typeof SlidersHorizontal }[] = [
  { id: 'predict', label: 'Predict Churn', icon: SlidersHorizontal },
  { id: 'insights', label: 'Model Insights', icon: BarChart3 },
  { id: 'architecture', label: 'Architecture', icon: BookOpen },
  { id: 'code', label: 'Streamlit Code', icon: Code2 },
];

export default function App() {
  const [activePage, setActivePage] = useState<ActivePage>('predict');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [inputs, setInputs] = useState<CustomerFeatures>({ ...DEFAULT_INPUTS });
  const [threshold, setThreshold] = useState<number>(0.5);
  const [simulateMissingModel, setSimulateMissingModel] = useState(false);
  const [result, setResult] = useState<PredictionResult | null>(() => {
    try {
      const m = loadModel(false);
      return predictCustomerChurn(DEFAULT_INPUTS, m, 0.5);
    } catch {
      return null;
    }
  });
  const [history, setHistory] = useState<PredictionHistoryItem[]>([]);

  // Cached model load (mirrors @st.cache_resource)
  const { model, modelError } = useMemo(() => {
    try {
      return { model: loadModel(simulateMissingModel), modelError: null };
    } catch (err) {
      return {
        model: null,
        modelError:
          err instanceof ModelUnavailableError
            ? err
            : new ModelUnavailableError('Unable to load the trained model artifact.'),
      };
    }
  }, [simulateMissingModel]);

  // Always retain reference artifact for insights/docs even if missing-file simulation is toggled
  const referenceModel = useMemo(() => loadModel(false), []);

  const handlePredict = (issues: ValidationIssue[]) => {
    const hasBlockingError = issues.some((i) => i.severity === 'error');
    if (hasBlockingError || !model) {
      return;
    }

    const nextResult = predictCustomerChurn(inputs, model, threshold);
    setResult(nextResult);
    setHistory((prev) => [
      {
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        timestamp: nextResult.timestamp,
        contract: inputs.contract,
        tenure: inputs.tenure,
        monthlyCharges: inputs.monthly_charges,
        supportTickets: inputs.support_tickets,
        churnProbability: nextResult.churnProbability,
        label: nextResult.label,
        predictedClass: nextResult.predictedClass,
      },
      ...prev.slice(0, 9),
    ]);
  };

  const handleReset = () => {
    const fresh = { ...DEFAULT_INPUTS };
    setInputs(fresh);
    if (model) {
      setResult(predictCustomerChurn(fresh, model, threshold));
    } else {
      setResult(null);
    }
  };

  const handleThresholdChange = (nextThreshold: number) => {
    setThreshold(nextThreshold);
    if (result && model) {
      setResult(predictCustomerChurn(inputs, model, nextThreshold));
    }
  };

  const handleSelectPage = (page: ActivePage) => {
    setActivePage(page);
    setMobileMenuOpen(false);
  };

  const activeNavLabel =
    NAV_ITEMS.find((item) => item.id === activePage)?.label ?? 'Predict Churn';

  return (
    <div className="min-h-screen bg-[#F7F8FA] text-slate-900 flex">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:flex lg:w-64 lg:flex-col lg:fixed lg:inset-y-0 bg-white border-r border-slate-200 px-5 py-6">
        <div className="px-2">
          <div className="text-lg font-bold tracking-tight text-slate-900 font-display whitespace-nowrap">
            ChurnLens
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Customer Retention Analytics
          </p>
        </div>

        <nav className="mt-8 space-y-1 flex-1" aria-label="Primary navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activePage === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handleSelectPage(item.id)}
                className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  isActive
                    ? 'bg-[#0F4C81]/8 text-[#0F4C81]'
                    : 'text-slate-600 hover:bg-slate-50 hover:text-slate-900'
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" />
                {item.label}
              </button>
            );
          })}
        </nav>

        {/* Sidebar Decision Threshold Control */}
        <div className="border-t border-slate-200 pt-5 px-1 space-y-4">
          <div>
            <div className="flex items-center justify-between mb-2">
              <label
                htmlFor="sidebar-threshold"
                className="text-xs font-medium text-slate-700"
              >
                Decision threshold
              </label>
              <span className="text-xs font-mono tabular-nums font-medium text-slate-900">
                {(threshold * 100).toFixed(0)}%
              </span>
            </div>
            <input
              id="sidebar-threshold"
              type="range"
              min={0.2}
              max={0.8}
              step={0.05}
              value={threshold}
              onChange={(e) => handleThresholdChange(Number(e.target.value))}
              className="ml-slider"
            />
            <p className="mt-1.5 text-xs text-slate-500 leading-snug">
              Accounts above this probability are flagged as likely to churn.
            </p>
          </div>

          <p className="text-xs text-slate-500 leading-relaxed border-t border-slate-100 pt-4">
            Educational demo using synthetic data. No personal information is collected.
          </p>
        </div>
      </aside>

      {/* Mobile Drawer Overlay */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-40 lg:hidden flex">
          <button
            type="button"
            aria-label="Close navigation menu"
            onClick={() => setMobileMenuOpen(false)}
            className="fixed inset-0 bg-slate-900/35"
          />
          <aside className="relative z-50 w-72 max-w-[82vw] bg-white border-r border-slate-200 px-5 py-5 flex flex-col">
            <div className="flex items-center justify-between">
              <span className="text-lg font-bold tracking-tight font-display text-slate-900">
                ChurnLens
              </span>
              <button
                type="button"
                aria-label="Close menu"
                onClick={() => setMobileMenuOpen(false)}
                className="p-2 rounded-lg text-slate-600 hover:bg-slate-100"
              >
                <X className="h-5 w-5" />
              </button>
            </div>
            <p className="mt-1 text-xs text-slate-500">Customer Retention Analytics</p>

            <nav className="mt-6 space-y-1 flex-1" aria-label="Mobile navigation">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const isActive = activePage === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => handleSelectPage(item.id)}
                    className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      isActive
                        ? 'bg-[#0F4C81]/8 text-[#0F4C81]'
                        : 'text-slate-600 hover:bg-slate-50 hover:text-slate-900'
                    }`}
                  >
                    <Icon className="h-4 w-4 shrink-0" />
                    {item.label}
                  </button>
                );
              })}
            </nav>

            <div className="border-t border-slate-200 pt-4">
              <div className="flex items-center justify-between mb-2">
                <label htmlFor="mobile-threshold" className="text-xs font-medium text-slate-700">
                  Decision threshold
                </label>
                <span className="text-xs font-mono tabular-nums text-slate-900">
                  {(threshold * 100).toFixed(0)}%
                </span>
              </div>
              <input
                id="mobile-threshold"
                type="range"
                min={0.2}
                max={0.8}
                step={0.05}
                value={threshold}
                onChange={(e) => handleThresholdChange(Number(e.target.value))}
                className="ml-slider"
              />
            </div>
          </aside>
        </div>
      )}

      {/* Main Content Shell */}
      <div className="flex-1 lg:pl-64 flex flex-col min-w-0">
        {/* Clean Contextual Top Bar */}
        <header className="sticky top-0 z-20 bg-white/90 backdrop-blur-sm border-b border-slate-200 px-4 sm:px-8 h-14 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              aria-label="Open navigation menu"
              onClick={() => setMobileMenuOpen(true)}
              className="lg:hidden p-2 -ml-2 rounded-lg text-slate-700 hover:bg-slate-100 shrink-0"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div className="flex items-center gap-2 text-sm truncate">
              <span className="text-slate-500 hidden sm:inline">ChurnLens</span>
              <span className="text-slate-300 hidden sm:inline" aria-hidden="true">
                /
              </span>
              <span className="font-medium text-slate-900 truncate">{activeNavLabel}</span>
            </div>
          </div>

          <button
            type="button"
            onClick={() => handleSelectPage(activePage === 'code' ? 'predict' : 'code')}
            className="px-3.5 py-1.5 rounded-lg border border-slate-200 bg-white text-xs font-medium text-slate-800 hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            {activePage === 'code' ? 'Back to predictor' : 'Get Streamlit code'}
          </button>
        </header>

        <main className="flex-1 px-4 sm:px-8 py-8 max-w-[1320px] w-full mx-auto">
          {activePage === 'predict' && (
            <PredictView
              inputs={inputs}
              onChangeInputs={setInputs}
              threshold={threshold}
              result={result}
              modelError={modelError}
              onPredict={handlePredict}
              onReset={handleReset}
              history={history}
              onClearHistory={() => setHistory([])}
              onDisableSimulation={() => setSimulateMissingModel(false)}
            />
          )}

          {activePage === 'insights' && <InsightsView model={referenceModel} />}

          {activePage === 'architecture' && (
            <ArchitectureView
              model={referenceModel}
              simulateMissingModel={simulateMissingModel}
              onToggleSimulateMissing={setSimulateMissingModel}
            />
          )}

          {activePage === 'code' && <CodeExportView />}
        </main>

        <footer className="border-t border-slate-200 bg-white px-4 sm:px-8 py-4">
          <div className="max-w-[1320px] mx-auto flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 text-xs text-slate-500">
            <span>ChurnLens · Customer Retention Analytics · Educational ML Demo</span>
            <span className="font-mono tabular-nums">
              Model AUC {referenceModel.metrics.roc_auc.toFixed(3)} · Accuracy{' '}
              {(referenceModel.metrics.accuracy * 100).toFixed(1)}% · n=
              {referenceModel.dataset.total_samples.toLocaleString()}
            </span>
          </div>
        </footer>
      </div>
    </div>
  );
}
