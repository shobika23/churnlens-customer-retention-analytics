import {
  Area,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  Legend,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { ModelArtifact } from '../ml/schema';

interface InsightsViewProps {
  model: ModelArtifact;
}

export function InsightsView({ model }: InsightsViewProps) {
  const { metrics, dataset } = model;
  const cm = metrics.confusion_matrix;
  const totalTest = cm.tn + cm.fp + cm.fn + cm.tp;

  const rocData = model.roc_curve.map((pt) => ({
    fpr: pt.fpr,
    tpr: pt.tpr,
    baseline: pt.fpr,
    threshold: pt.threshold,
  }));

  const coefData = [...model.feature_importance].slice(0, 12).reverse();

  const contractData = model.contract_churn_rates.map((item) => ({
    category: item.category,
    churnPct: Number((item.churn_rate * 100).toFixed(1)),
    total: item.total,
  }));

  const kpis = [
    {
      label: 'Test accuracy',
      value: `${(metrics.accuracy * 100).toFixed(1)}%`,
      note: `5-fold CV ${(metrics.cv_accuracy_mean * 100).toFixed(1)}% ± ${(metrics.cv_accuracy_std * 100).toFixed(1)}%`,
    },
    {
      label: 'Precision',
      value: `${(metrics.precision * 100).toFixed(1)}%`,
      note: 'Correctly flagged churners',
    },
    {
      label: 'Recall',
      value: `${(metrics.recall * 100).toFixed(1)}%`,
      note: 'Actual churners captured',
    },
    {
      label: 'F1 score',
      value: `${(metrics.f1 * 100).toFixed(1)}%`,
      note: 'Harmonic mean of P & R',
    },
    {
      label: 'ROC-AUC',
      value: metrics.roc_auc.toFixed(3),
      note: `Log loss ${metrics.log_loss.toFixed(3)}`,
    },
  ];

  return (
    <div className="space-y-8">
      <div className="border-b border-slate-200 pb-6">
        <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-slate-900">
          Model Performance & Dataset Insights
        </h1>
        <p className="mt-2 text-sm text-slate-600">
          {model.algorithm} · Trained on{' '}
          <span className="font-mono tabular-nums text-slate-900">
            {dataset.train_samples.toLocaleString()}
          </span>{' '}
          accounts · Evaluated on{' '}
          <span className="font-mono tabular-nums text-slate-900">
            {dataset.test_samples.toLocaleString()}
          </span>{' '}
          stratified holdout test accounts (seed {model.random_seed})
        </p>
      </div>

      {/* Metrics Strip */}
      <div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-5 gap-4">
        {kpis.map((kpi) => (
          <div key={kpi.label} className="rounded-xl bg-white border border-slate-200 p-5">
            <div className="text-xs text-slate-500">{kpi.label}</div>
            <div className="mt-1.5 text-2xl font-semibold font-mono tabular-nums text-slate-900">
              {kpi.value}
            </div>
            <div className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
              {kpi.note}
            </div>
          </div>
        ))}
      </div>

      {/* Confusion Matrix + ROC Curve */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6 items-stretch">
        <section className="rounded-xl bg-white border border-slate-200 p-6 flex flex-col">
          <div className="mb-5">
            <h2 className="text-base font-semibold text-slate-900">
              Confusion matrix (holdout test set)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Classification outcomes across {totalTest} unseen accounts at 50% threshold.
            </p>
          </div>

          <div className="grid grid-cols-3 gap-2 text-center text-xs flex-1 items-center">
            <div />
            <div className="font-medium text-slate-500 pb-1">Predicted: Stay</div>
            <div className="font-medium text-slate-500 pb-1">Predicted: Churn</div>

            <div className="font-medium text-slate-500 text-right pr-3">Actual: Stay</div>
            <div className="rounded-lg bg-[#EFF6FF] border border-[#BFDBFE] p-5">
              <div className="text-xs text-[#0F4C81] font-medium">True negative</div>
              <div className="mt-1 text-2xl font-semibold font-mono tabular-nums text-slate-900">
                {cm.tn}
              </div>
              <div className="mt-0.5 text-xs text-slate-500 font-mono tabular-nums">
                {((cm.tn / totalTest) * 100).toFixed(1)}%
              </div>
            </div>
            <div className="rounded-lg bg-slate-50 border border-slate-200 p-5">
              <div className="text-xs text-slate-600 font-medium">False positive</div>
              <div className="mt-1 text-2xl font-semibold font-mono tabular-nums text-slate-900">
                {cm.fp}
              </div>
              <div className="mt-0.5 text-xs text-slate-500 font-mono tabular-nums">
                {((cm.fp / totalTest) * 100).toFixed(1)}%
              </div>
            </div>

            <div className="font-medium text-slate-500 text-right pr-3">Actual: Churn</div>
            <div className="rounded-lg bg-slate-50 border border-slate-200 p-5">
              <div className="text-xs text-slate-600 font-medium">False negative</div>
              <div className="mt-1 text-2xl font-semibold font-mono tabular-nums text-slate-900">
                {cm.fn}
              </div>
              <div className="mt-0.5 text-xs text-slate-500 font-mono tabular-nums">
                {((cm.fn / totalTest) * 100).toFixed(1)}%
              </div>
            </div>
            <div className="rounded-lg bg-[#0F4C81] border border-[#0F4C81] p-5 text-white">
              <div className="text-xs text-sky-100 font-medium">True positive</div>
              <div className="mt-1 text-2xl font-semibold font-mono tabular-nums">
                {cm.tp}
              </div>
              <div className="mt-0.5 text-xs text-sky-100 font-mono tabular-nums">
                {((cm.tp / totalTest) * 100).toFixed(1)}%
              </div>
            </div>
          </div>
        </section>

        <section className="rounded-xl bg-white border border-slate-200 p-6 flex flex-col">
          <div className="mb-4">
            <h2 className="text-base font-semibold text-slate-900">
              ROC curve (AUC {metrics.roc_auc.toFixed(3)})
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Trade-off between true positive rate and false positive rate across thresholds.
            </p>
          </div>
          <div className="h-[280px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={rocData} margin={{ top: 8, right: 16, left: 0, bottom: 16 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#F1F5F9" />
                <XAxis
                  type="number"
                  dataKey="fpr"
                  domain={[0, 1]}
                  tick={{ fontSize: 11, fill: '#64748B' }}
                  label={{
                    value: 'False positive rate',
                    position: 'insideBottom',
                    offset: -10,
                    fontSize: 11,
                    fill: '#64748B',
                  }}
                />
                <YAxis
                  type="number"
                  domain={[0, 1]}
                  tick={{ fontSize: 11, fill: '#64748B' }}
                  label={{
                    value: 'True positive rate',
                    angle: -90,
                    position: 'insideLeft',
                    offset: 12,
                    fontSize: 11,
                    fill: '#64748B',
                  }}
                />
                <Tooltip
                  formatter={(val, name) => [
                    Number(val).toFixed(3),
                    name === 'tpr' ? 'Model TPR' : 'Random baseline',
                  ]}
                  labelFormatter={(label) => `FPR: ${Number(label).toFixed(3)}`}
                  contentStyle={{ borderRadius: 8, border: '1px solid #E2E8F0', fontSize: 12 }}
                />
                <Area
                  type="monotone"
                  dataKey="tpr"
                  stroke="#0F4C81"
                  strokeWidth={2.5}
                  fill="#0F4C81"
                  fillOpacity={0.08}
                  dot={false}
                />
                <Line
                  type="linear"
                  dataKey="baseline"
                  stroke="#94A3B8"
                  strokeDasharray="5 5"
                  strokeWidth={1.5}
                  dot={false}
                />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {/* Global Feature Importance */}
      <section className="rounded-xl bg-white border border-slate-200 p-6 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-baseline sm:justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Global standardized coefficients
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Positive weights increase churn odds; negative weights strengthen customer retention.
            </p>
          </div>
          <div className="flex items-center gap-4 text-xs text-slate-600 shrink-0">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-sm bg-[#B91C1C]" />
              Increases churn
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-sm bg-[#0F4C81]" />
              Reduces churn
            </span>
          </div>
        </div>
        <div className="h-[360px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={coefData}
              layout="vertical"
              margin={{ top: 4, right: 24, left: 16, bottom: 8 }}
            >
              <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#F1F5F9" />
              <XAxis type="number" tick={{ fontSize: 11, fill: '#64748B' }} />
              <YAxis
                type="category"
                dataKey="label"
                width={175}
                tick={{ fontSize: 12, fill: '#334155' }}
                axisLine={false}
                tickLine={false}
              />
              <Tooltip
                formatter={(val) => [
                  `${Number(val) >= 0 ? '+' : ''}${Number(val).toFixed(4)}`,
                  'Standardized β',
                ]}
                contentStyle={{ borderRadius: 8, border: '1px solid #E2E8F0', fontSize: 12 }}
              />
              <Bar dataKey="coefficient" radius={[3, 3, 3, 3]} barSize={18}>
                {coefData.map((entry) => (
                  <Cell
                    key={entry.name}
                    fill={entry.coefficient >= 0 ? '#B91C1C' : '#0F4C81'}
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      {/* Dataset distributions */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        <section className="rounded-xl bg-white border border-slate-200 p-6">
          <h2 className="text-base font-semibold text-slate-900">
            Observed churn rate by contract
          </h2>
          <p className="text-xs text-slate-500 mt-0.5 mb-4">
            Across {dataset.total_samples.toLocaleString()} accounts (overall rate{' '}
            {(dataset.positive_class_rate * 100).toFixed(1)}%).
          </p>
          <div className="h-[240px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={contractData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#F1F5F9" />
                <XAxis dataKey="category" tick={{ fontSize: 12, fill: '#334155' }} />
                <YAxis
                  tickFormatter={(v) => `${v}%`}
                  tick={{ fontSize: 11, fill: '#64748B' }}
                  domain={[0, 60]}
                />
                <Tooltip
                  formatter={(v, _name, item) => [
                    `${Number(v).toFixed(1)}% (n=${item.payload.total})`,
                    'Churn rate',
                  ]}
                  contentStyle={{ borderRadius: 8, border: '1px solid #E2E8F0', fontSize: 12 }}
                />
                <Bar dataKey="churnPct" fill="#0F4C81" radius={[4, 4, 0, 0]} barSize={46} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="rounded-xl bg-white border border-slate-200 p-6">
          <h2 className="text-base font-semibold text-slate-900">
            Tenure distribution by outcome
          </h2>
          <p className="text-xs text-slate-500 mt-0.5 mb-4">
            Account counts grouped in 12-month tenure cohorts.
          </p>
          <div className="h-[240px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={model.tenure_distribution}
                margin={{ top: 8, right: 16, left: 0, bottom: 8 }}
              >
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#F1F5F9" />
                <XAxis dataKey="bucket" tick={{ fontSize: 12, fill: '#334155' }} />
                <YAxis tick={{ fontSize: 11, fill: '#64748B' }} />
                <Tooltip
                  contentStyle={{ borderRadius: 8, border: '1px solid #E2E8F0', fontSize: 12 }}
                />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar dataKey="retained" stackId="a" name="Retained" fill="#0F4C81" />
                <Bar
                  dataKey="churned"
                  stackId="a"
                  name="Churned"
                  fill="#B91C1C"
                  radius={[4, 4, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>
    </div>
  );
}
