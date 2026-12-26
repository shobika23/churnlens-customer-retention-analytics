import { ArrowRight, CheckCircle2, Info, ShieldAlert } from 'lucide-react';
import { ENCODED_FEATURE_SPECS, RAW_FEATURE_ORDER, type ModelArtifact } from '../ml/schema';

interface ArchitectureViewProps {
  model: ModelArtifact;
  simulateMissingModel: boolean;
  onToggleSimulateMissing: (next: boolean) => void;
}

const PIPELINE_STEPS = [
  {
    step: '01. Dataset',
    file: 'train_model.py',
    description:
      'Generates 2,400 deterministic synthetic telecom accounts with realistic billing, contract, and support correlations. Zero personal data.',
  },
  {
    step: '02. Preprocess',
    file: 'ColumnTransformer',
    description:
      'Applies StandardScaler to the 4 numeric fields and OneHotEncoder(drop="first") to the 6 categorical fields into a locked 14-feature vector.',
  },
  {
    step: '03. Train & CV',
    file: 'LogisticRegression',
    description:
      'Runs stratified 80/20 split and 5-fold cross-validation to tune and evaluate L2-regularized Logistic Regression probabilities.',
  },
  {
    step: '04. Serialize',
    file: 'joblib.dump',
    description:
      'Saves the fitted preprocessing pipeline, classifier weights, and evaluation metrics together into model.joblib.',
  },
  {
    step: '05. Serve',
    file: '@st.cache_resource',
    description:
      'Loads the model once per server lifecycle, validates incoming controls, and computes predict_proba plus log-odds contributions.',
  },
];

export function ArchitectureView({
  model,
  simulateMissingModel,
  onToggleSimulateMissing,
}: ArchitectureViewProps) {
  return (
    <div className="space-y-8">
      <div className="border-b border-slate-200 pb-6">
        <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-slate-900">
          Architecture & Model Documentation
        </h1>
        <p className="mt-2 text-sm text-slate-600 max-w-2xl leading-relaxed">
          End-to-end machine learning workflow from deterministic dataset generation through
          Joblib serialization, cached loading, and explainable inference.
        </p>
      </div>

      {/* Visual ML Workflow Pipeline */}
      <section className="rounded-xl bg-white border border-slate-200 p-6">
        <h2 className="text-base font-semibold text-slate-900 mb-5">
          Machine learning pipeline workflow
        </h2>
        <div className="grid grid-cols-1 md:grid-cols-3 xl:grid-cols-5 gap-4">
          {PIPELINE_STEPS.map((item, idx) => (
            <div key={item.step} className="relative flex flex-col">
              <div className="flex items-center justify-between mb-2">
                <span className="text-sm font-semibold text-slate-900">{item.step}</span>
                {idx < PIPELINE_STEPS.length - 1 && (
                  <ArrowRight className="hidden xl:block h-4 w-4 text-slate-400 shrink-0" />
                )}
              </div>
              <div className="text-xs font-mono text-[#0F4C81] mb-2">{item.file}</div>
              <p className="text-xs text-slate-600 leading-relaxed">{item.description}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Dataset Summary + Missing Model Error Test */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        <section className="xl:col-span-7 rounded-xl bg-white border border-slate-200 p-6 space-y-4">
          <h2 className="text-base font-semibold text-slate-900">
            Training dataset & model summary
          </h2>
          <p className="text-sm text-slate-600 leading-relaxed">
            {model.dataset.description}
          </p>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 border-t border-slate-100 pt-4">
            <div>
              <div className="text-xs text-slate-500">Total records</div>
              <div className="mt-1 text-lg font-semibold font-mono tabular-nums text-slate-900">
                {model.dataset.total_samples.toLocaleString()}
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Train / test</div>
              <div className="mt-1 text-lg font-semibold font-mono tabular-nums text-slate-900">
                {model.dataset.train_samples} / {model.dataset.test_samples}
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Churn rate</div>
              <div className="mt-1 text-lg font-semibold font-mono tabular-nums text-slate-900">
                {(model.dataset.positive_class_rate * 100).toFixed(1)}%
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">CV ROC-AUC</div>
              <div className="mt-1 text-lg font-semibold font-mono tabular-nums text-slate-900">
                {model.metrics.cv_auc_mean.toFixed(3)}
              </div>
            </div>
          </div>
        </section>

        <section className="xl:col-span-5 rounded-xl bg-white border border-slate-200 p-6 space-y-4">
          <div className="flex items-start gap-3">
            <ShieldAlert className="h-5 w-5 text-amber-700 shrink-0 mt-0.5" />
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Missing-model error handling test
              </h2>
              <p className="mt-1 text-xs text-slate-600 leading-relaxed">
                Toggle this switch to simulate a missing <span className="font-mono">model.joblib</span> file
                and verify how the prediction view displays a friendly message without raw stack traces.
              </p>
            </div>
          </div>

          <div className="pt-2 flex items-center justify-between border-t border-slate-100">
            <span className="text-sm font-medium text-slate-700">
              {simulateMissingModel ? 'Simulating missing file' : 'Model artifact active'}
            </span>
            <button
              type="button"
              role="switch"
              aria-checked={simulateMissingModel}
              onClick={() => onToggleSimulateMissing(!simulateMissingModel)}
              className={`px-3.5 py-1.5 text-xs font-medium rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                simulateMissingModel
                  ? 'bg-amber-900 text-white hover:bg-amber-800'
                  : 'bg-slate-100 text-slate-800 hover:bg-slate-200'
              }`}
            >
              {simulateMissingModel ? 'Restore model' : 'Simulate missing file'}
            </button>
          </div>
        </section>
      </div>

      {/* Exact Feature Order Table */}
      <section className="rounded-xl bg-white border border-slate-200 overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-100">
          <h2 className="text-base font-semibold text-slate-900">
            Locked input & encoded feature order
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Both the live web model and the Streamlit Python script preserve this exact column order.
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-sm text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50/70 text-xs text-slate-500">
                <th className="py-2.5 px-6 font-medium">Raw order</th>
                <th className="py-2.5 px-4 font-medium">Input field</th>
                <th className="py-2.5 px-4 font-medium">UI control</th>
                <th className="py-2.5 px-6 font-medium">Encoded columns</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 text-xs">
              {RAW_FEATURE_ORDER.map((field, index) => {
                const encoded = ENCODED_FEATURE_SPECS.filter((s) => s.source === field);
                const controlLabel =
                  field === 'tenure' || field === 'monthly_charges' || field === 'support_tickets'
                    ? 'Range slider'
                    : field === 'total_charges'
                      ? 'Numeric input'
                      : field === 'contract' ||
                          field === 'internet_service' ||
                          field === 'payment_method'
                        ? 'Selectbox dropdown'
                        : 'Radio button group';
                return (
                  <tr key={field} className="hover:bg-slate-50/60">
                    <td className="py-2.5 px-6 font-mono tabular-nums text-slate-400">
                      {index + 1}
                    </td>
                    <td className="py-2.5 px-4 font-mono text-slate-900">{field}</td>
                    <td className="py-2.5 px-4 text-slate-700">{controlLabel}</td>
                    <td className="py-2.5 px-6 font-mono text-slate-600">
                      {encoded.length > 0
                        ? encoded.map((e) => e.name).join(', ')
                        : 'Reference category dropped (drop="first")'}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Educational Disclaimer & Privacy Statement */}
      <section className="rounded-xl bg-slate-100/70 border border-slate-200 p-6 flex flex-col sm:flex-row gap-4">
        <Info className="h-5 w-5 text-[#0F4C81] shrink-0 mt-0.5" />
        <div className="space-y-2 text-sm text-slate-700 leading-relaxed">
          <h2 className="font-semibold text-slate-900">
            Educational-use disclaimer & privacy commitment
          </h2>
          <p>
            This application was designed as an independent machine learning showcase
            demonstrating an end-to-end classification workflow using scikit-learn, Joblib,
            and Streamlit. Predictions are produced strictly from a deterministic synthetic
            benchmark dataset and should not be used for real-world commercial, credit, or
            automated retention decisions.
          </p>
          <p className="inline-flex items-center gap-1.5 text-xs text-slate-600">
            <CheckCircle2 className="h-3.5 w-3.5 text-green-700 shrink-0" />
            Zero personal data (no names, emails, phone numbers, or account IDs) is collected or transmitted.
          </p>
        </div>
      </section>
    </div>
  );
}
