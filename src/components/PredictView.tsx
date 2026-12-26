import { useState } from 'react';
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  RotateCcw,
  ShieldAlert,
  TrendingDown,
  TrendingUp,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  BINARY_OPTIONS,
  CONTRACT_OPTIONS,
  DEFAULT_INPUTS,
  ENCODED_FEATURE_SPECS,
  INTERNET_OPTIONS,
  PAYMENT_OPTIONS,
  PRESET_PROFILES,
  validateCustomerInput,
  type BinaryChoice,
  type ContractType,
  type CustomerFeatures,
  type InternetServiceType,
  type PaymentMethodType,
  type ValidationIssue,
} from '../ml/schema';
import {
  ModelUnavailableError,
  type PredictionResult,
} from '../ml/modelLoader';

export interface PredictionHistoryItem {
  id: string;
  timestamp: string;
  contract: ContractType;
  tenure: number;
  monthlyCharges: number;
  supportTickets: number;
  churnProbability: number;
  label: PredictionResult['label'];
  predictedClass: 0 | 1;
}

interface PredictViewProps {
  inputs: CustomerFeatures;
  onChangeInputs: (next: CustomerFeatures) => void;
  threshold: number;
  result: PredictionResult | null;
  modelError: ModelUnavailableError | null;
  onPredict: (issues: ValidationIssue[]) => void;
  onReset: () => void;
  history: PredictionHistoryItem[];
  onClearHistory: () => void;
  onDisableSimulation: () => void;
}

export function PredictView({
  inputs,
  onChangeInputs,
  threshold,
  result,
  modelError,
  onPredict,
  onReset,
  history,
  onClearHistory,
  onDisableSimulation,
}: PredictViewProps) {
  const [autoSyncTotal, setAutoSyncTotal] = useState(true);
  const [showVector, setShowVector] = useState(false);
  const [validationIssues, setValidationIssues] = useState<ValidationIssue[]>([]);

  const updateField = <K extends keyof CustomerFeatures>(
    field: K,
    value: CustomerFeatures[K],
  ) => {
    const next: CustomerFeatures = { ...inputs, [field]: value };
    if (autoSyncTotal && (field === 'tenure' || field === 'monthly_charges')) {
      next.total_charges = Number((next.tenure * next.monthly_charges).toFixed(2));
    }
    onChangeInputs(next);
    if (validationIssues.length > 0) {
      setValidationIssues(validateCustomerInput(next));
    }
  };

  const handlePredictClick = () => {
    const issues = validateCustomerInput(inputs);
    setValidationIssues(issues);
    onPredict(issues);
  };

  const handleResetClick = () => {
    setValidationIssues([]);
    setAutoSyncTotal(true);
    onReset();
  };

  const applyPreset = (presetValues: CustomerFeatures) => {
    setValidationIssues([]);
    onChangeInputs({ ...presetValues });
  };

  const errorIssues = validationIssues.filter((i) => i.severity === 'error');
  const warningIssues = validationIssues.filter((i) => i.severity === 'warning');

  const probChartData = result
    ? [
        {
          name: 'Likely to stay',
          probability: Number((result.retainProbability * 100).toFixed(1)),
          fill: '#15803D',
        },
        {
          name: 'Likely to churn',
          probability: Number((result.churnProbability * 100).toFixed(1)),
          fill: '#B91C1C',
        },
      ]
    : [];

  const contributionData = result
    ? result.contributions
        .slice(0, 8)
        .map((c) => ({
          name: c.label,
          contribution: c.contribution,
          rawValue: c.rawValue,
          direction: c.direction,
        }))
        .reverse()
    : [];

  return (
    <div className="space-y-8">
      {/* Page Intro */}
      <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between border-b border-slate-200 pb-6">
        <div className="max-w-2xl">
          <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-slate-900">
            Customer Churn Prediction
          </h1>
          <p className="mt-2 text-sm sm:text-base text-slate-600 leading-relaxed">
            Adjust subscription parameters below using sliders, dropdowns, and selection controls,
            then run the trained Logistic Regression model to inspect probability scores and key drivers.
          </p>
        </div>

        {/* Interactive preset selector */}
        <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-lg shrink-0 self-start lg:self-auto">
          {PRESET_PROFILES.map((preset) => (
            <button
              key={preset.id}
              type="button"
              onClick={() => applyPreset(preset.values)}
              title={preset.description}
              className="px-3 py-1.5 text-xs font-medium rounded-md text-slate-700 hover:bg-white hover:text-slate-900 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              {preset.label}
            </button>
          ))}
        </div>
      </div>

      {/* Friendly missing-model state (no stack trace) */}
      {modelError && (
        <div
          role="alert"
          className="rounded-xl border border-amber-200 bg-amber-50/70 p-6 flex flex-col sm:flex-row sm:items-center justify-between gap-4"
        >
          <div className="flex items-start gap-3">
            <ShieldAlert className="h-5 w-5 text-amber-700 shrink-0 mt-0.5" />
            <div>
              <h2 className="text-sm font-semibold text-amber-950">
                Model artifact unavailable
              </h2>
              <p className="mt-1 text-sm text-amber-900 leading-relaxed">
                {modelError.message}
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onDisableSimulation}
            className="px-4 py-2 text-xs font-medium rounded-lg bg-amber-900 text-white hover:bg-amber-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer self-start sm:self-center"
          >
            Restore model artifact
          </button>
        </div>
      )}

      {/* Main 2-column workspace */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Left: Input Controls */}
        <section className="xl:col-span-5 rounded-xl bg-white border border-slate-200 p-6 space-y-6">
          <div className="flex items-baseline justify-between">
            <h2 className="text-base font-semibold text-slate-900">
              Subscription profile
            </h2>
            <span className="text-xs text-slate-500 font-mono tabular-nums">
              10 features · 0 PII
            </span>
          </div>

          {/* Numeric Sliders */}
          <div className="space-y-5">
            <div>
              <div className="flex items-center justify-between mb-2">
                <label htmlFor="tenure" className="text-sm font-medium text-slate-700">
                  Tenure
                </label>
                <span className="text-sm font-mono tabular-nums font-medium text-slate-900">
                  {inputs.tenure} months
                </span>
              </div>
              <input
                id="tenure"
                type="range"
                min={0}
                max={72}
                step={1}
                value={inputs.tenure}
                onChange={(e) => updateField('tenure', Number(e.target.value))}
                className="ml-slider"
              />
              <div className="flex justify-between text-xs text-slate-400 font-mono mt-1">
                <span>0 mo</span>
                <span>36 mo</span>
                <span>72 mo</span>
              </div>
            </div>

            <div>
              <div className="flex items-center justify-between mb-2">
                <label htmlFor="monthly_charges" className="text-sm font-medium text-slate-700">
                  Monthly charges
                </label>
                <span className="text-sm font-mono tabular-nums font-medium text-slate-900">
                  ${inputs.monthly_charges.toFixed(2)}
                </span>
              </div>
              <input
                id="monthly_charges"
                type="range"
                min={18}
                max={120}
                step={0.5}
                value={inputs.monthly_charges}
                onChange={(e) => updateField('monthly_charges', Number(e.target.value))}
                className="ml-slider"
              />
              <div className="flex justify-between text-xs text-slate-400 font-mono mt-1">
                <span>$18</span>
                <span>$69</span>
                <span>$120</span>
              </div>
            </div>

            <div>
              <div className="flex items-center justify-between mb-2">
                <label htmlFor="support_tickets" className="text-sm font-medium text-slate-700">
                  Support tickets (90 days)
                </label>
                <span className="text-sm font-mono tabular-nums font-medium text-slate-900">
                  {inputs.support_tickets}
                </span>
              </div>
              <input
                id="support_tickets"
                type="range"
                min={0}
                max={10}
                step={1}
                value={inputs.support_tickets}
                onChange={(e) => updateField('support_tickets', Number(e.target.value))}
                className="ml-slider"
              />
              <div className="flex justify-between text-xs text-slate-400 font-mono mt-1">
                <span>0</span>
                <span>5</span>
                <span>10</span>
              </div>
            </div>

            <div>
              <div className="flex items-center justify-between mb-2">
                <label htmlFor="total_charges" className="text-sm font-medium text-slate-700">
                  Total charges ($)
                </label>
                <label className="flex items-center gap-1.5 text-xs text-slate-600 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={autoSyncTotal}
                    onChange={(e) => {
                      const checked = e.target.checked;
                      setAutoSyncTotal(checked);
                      if (checked) {
                        onChangeInputs({
                          ...inputs,
                          total_charges: Number((inputs.tenure * inputs.monthly_charges).toFixed(2)),
                        });
                      }
                    }}
                    className="rounded border-slate-300 text-[#0F4C81] focus:ring-[#0F4C81]"
                  />
                  Auto-sync with tenure
                </label>
              </div>
              <input
                id="total_charges"
                type="number"
                min={0}
                max={10000}
                step={25}
                value={inputs.total_charges}
                onChange={(e) => {
                  setAutoSyncTotal(false);
                  const val = e.target.value === '' ? 0 : Number(e.target.value);
                  updateField('total_charges', val);
                }}
                className="w-full rounded-lg border border-slate-200 bg-slate-50/50 px-3 py-2 text-sm font-mono tabular-nums text-slate-900 focus:border-[#0F4C81] focus:bg-white focus:outline-none focus:ring-2 focus:ring-[#0F4C81]/15 transition-colors"
              />
            </div>
          </div>

          <div className="border-t border-slate-100 pt-5 grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div>
              <label htmlFor="contract" className="block text-sm font-medium text-slate-700 mb-1.5">
                Contract type
              </label>
              <select
                id="contract"
                value={inputs.contract}
                onChange={(e) => updateField('contract', e.target.value as ContractType)}
                className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2.5 text-sm text-slate-900 focus:border-[#0F4C81] focus:outline-none focus:ring-2 focus:ring-[#0F4C81]/15"
              >
                {CONTRACT_OPTIONS.map((option) => (
                  <option key={option} value={option}>
                    {option}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label htmlFor="internet_service" className="block text-sm font-medium text-slate-700 mb-1.5">
                Internet service
              </label>
              <select
                id="internet_service"
                value={inputs.internet_service}
                onChange={(e) =>
                  updateField('internet_service', e.target.value as InternetServiceType)
                }
                className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2.5 text-sm text-slate-900 focus:border-[#0F4C81] focus:outline-none focus:ring-2 focus:ring-[#0F4C81]/15"
              >
                {INTERNET_OPTIONS.map((option) => (
                  <option key={option} value={option}>
                    {option}
                  </option>
                ))}
              </select>
            </div>

            <div className="sm:col-span-2">
              <label htmlFor="payment_method" className="block text-sm font-medium text-slate-700 mb-1.5">
                Payment method
              </label>
              <select
                id="payment_method"
                value={inputs.payment_method}
                onChange={(e) =>
                  updateField('payment_method', e.target.value as PaymentMethodType)
                }
                className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2.5 text-sm text-slate-900 focus:border-[#0F4C81] focus:outline-none focus:ring-2 focus:ring-[#0F4C81]/15"
              >
                {PAYMENT_OPTIONS.map((option) => (
                  <option key={option} value={option}>
                    {option}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {/* Radio Button Groups */}
          <div className="border-t border-slate-100 pt-5 grid grid-cols-1 sm:grid-cols-3 gap-4">
            {(
              [
                ['tech_support', 'Tech support'],
                ['paperless_billing', 'Paperless billing'],
                ['senior_citizen', 'Senior citizen'],
              ] as const
            ).map(([field, label]) => (
              <fieldset key={field}>
                <legend className="text-sm font-medium text-slate-700 mb-2">{label}</legend>
                <div className="grid grid-cols-2 gap-1 p-1 bg-slate-100 rounded-lg">
                  {BINARY_OPTIONS.map((option) => {
                    const checked = inputs[field] === option;
                    return (
                      <label
                        key={option}
                        className={`flex items-center justify-center rounded-md py-1.5 text-xs font-medium cursor-pointer transition-colors ${
                          checked
                            ? 'bg-white text-slate-900 shadow-sm'
                            : 'text-slate-600 hover:text-slate-900'
                        }`}
                      >
                        <input
                          type="radio"
                          name={field}
                          value={option}
                          checked={checked}
                          onChange={() => updateField(field, option as BinaryChoice)}
                          className="sr-only"
                        />
                        {option}
                      </label>
                    );
                  })}
                </div>
              </fieldset>
            ))}
          </div>

          {/* Validation messages */}
          {(errorIssues.length > 0 || warningIssues.length > 0) && (
            <div className="space-y-2">
              {errorIssues.map((issue, idx) => (
                <div
                  key={`err-${idx}`}
                  role="alert"
                  className="flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-800"
                >
                  <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
                  <span>{issue.message}</span>
                </div>
              ))}
              {warningIssues.map((issue, idx) => (
                <div
                  key={`warn-${idx}`}
                  className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900"
                >
                  <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" />
                  <span>{issue.message}</span>
                </div>
              ))}
            </div>
          )}

          {/* Action Buttons */}
          <div className="pt-2 flex items-center gap-3">
            <button
              type="button"
              onClick={handlePredictClick}
              disabled={Boolean(modelError)}
              className="flex-1 rounded-lg bg-[#0F4C81] px-5 py-2.5 text-sm font-medium text-white hover:bg-[#0C3D68] disabled:bg-slate-300 disabled:cursor-not-allowed transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0F4C81] focus-visible:ring-offset-2"
            >
              Predict
            </button>
            <button
              type="button"
              onClick={handleResetClick}
              className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-slate-200 bg-white px-4 py-2.5 text-sm font-medium text-slate-700 hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <RotateCcw className="h-4 w-4" />
              Reset
            </button>
          </div>
          <p className="text-xs text-slate-500">
            Default profile resets tenure to {DEFAULT_INPUTS.tenure} months, month-to-month fiber plan.
          </p>
        </section>

        {/* Right: Prediction Result & Explanations */}
        <section className="xl:col-span-7 space-y-6">
          {!result ? (
            <div className="rounded-xl bg-white border border-slate-200 p-10 text-center">
              <div className="mx-auto mb-4 h-11 w-11 rounded-full bg-slate-100 flex items-center justify-center text-slate-500">
                <TrendingUp className="h-5 w-5" />
              </div>
              <h2 className="text-lg font-semibold text-slate-900">Ready to score</h2>
              <p className="mt-2 text-sm text-slate-600 max-w-md mx-auto leading-relaxed">
                Choose a preset or configure the subscription fields on the left, then click{' '}
                <strong className="text-slate-900">Predict</strong> to compute class probabilities
                and feature contributions from the trained model.
              </p>
            </div>
          ) : (
            <>
              {/* Outcome Banner */}
              <div className="rounded-xl bg-white border border-slate-200 p-6 space-y-6">
                <div className="flex flex-col sm:flex-row sm:items-start sm:justify-between gap-4">
                  <div>
                    <div className="text-xs text-slate-500 flex items-center gap-2">
                      <span>Classification result</span>
                      <span aria-hidden="true">·</span>
                      <span>{result.riskBand}</span>
                      <span aria-hidden="true">·</span>
                      <span className="font-mono tabular-nums">{result.timestamp}</span>
                    </div>
                    <div className="mt-2 flex items-center gap-2.5">
                      {result.predictedClass === 1 ? (
                        <TrendingDown className="h-6 w-6 text-red-700 shrink-0" />
                      ) : (
                        <CheckCircle2 className="h-6 w-6 text-green-700 shrink-0" />
                      )}
                      <h2
                        className={`text-2xl font-semibold tracking-tight ${
                          result.predictedClass === 1 ? 'text-red-800' : 'text-green-800'
                        }`}
                      >
                        {result.label}
                      </h2>
                    </div>
                    <p className="mt-1.5 text-sm text-slate-600">
                      Evaluated at decision threshold{' '}
                      <span className="font-mono tabular-nums text-slate-900">
                        {(result.threshold * 100).toFixed(0)}%
                      </span>{' '}
                      · Log-odds{' '}
                      <span className="font-mono tabular-nums text-slate-900">
                        {result.logOdds >= 0 ? '+' : ''}
                        {result.logOdds.toFixed(2)}
                      </span>
                    </p>
                  </div>
                </div>

                {/* Probability Metrics Strip */}
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-6 border-t border-slate-100 pt-5">
                  <div>
                    <div className="text-xs text-slate-500">Churn probability</div>
                    <div className="mt-1 text-2xl font-semibold font-mono tabular-nums text-slate-900">
                      {(result.churnProbability * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div>
                    <div className="text-xs text-slate-500">Retention probability</div>
                    <div className="mt-1 text-2xl font-semibold font-mono tabular-nums text-slate-900">
                      {(result.retainProbability * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div>
                    <div className="text-xs text-slate-500">Predicted class</div>
                    <div className="mt-1 text-2xl font-semibold font-mono tabular-nums text-slate-900">
                      {result.predictedClass === 1 ? 'Churn (1)' : 'Stay (0)'}
                    </div>
                  </div>
                </div>

                {/* Probability Distribution Bar Chart */}
                <div className="border-t border-slate-100 pt-5">
                  <h3 className="text-sm font-semibold text-slate-900 mb-3">
                    Predicted class probabilities
                  </h3>
                  <div className="h-[132px] w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={probChartData}
                        layout="vertical"
                        margin={{ top: 4, right: 32, left: 16, bottom: 4 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#F1F5F9" />
                        <XAxis
                          type="number"
                          domain={[0, 100]}
                          tickFormatter={(v) => `${v}%`}
                          tick={{ fontSize: 12, fill: '#64748B' }}
                          axisLine={{ stroke: '#E2E8F0' }}
                        />
                        <YAxis
                          type="category"
                          dataKey="name"
                          width={108}
                          tick={{ fontSize: 12, fill: '#334155' }}
                          axisLine={false}
                          tickLine={false}
                        />
                        <Tooltip
                          formatter={(value) => [`${Number(value).toFixed(1)}%`, 'Probability']}
                          contentStyle={{
                            borderRadius: 8,
                            border: '1px solid #E2E8F0',
                            fontSize: 12,
                          }}
                        />
                        <ReferenceLine
                          x={result.threshold * 100}
                          stroke="#0F4C81"
                          strokeDasharray="4 4"
                          label={{
                            value: 'Threshold',
                            position: 'top',
                            fontSize: 11,
                            fill: '#0F4C81',
                          }}
                        />
                        <Bar dataKey="probability" radius={[0, 4, 4, 0]} barSize={24}>
                          {probChartData.map((entry) => (
                            <Cell key={entry.name} fill={entry.fill} />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>

              {/* Local Feature Contributions */}
              <div className="rounded-xl bg-white border border-slate-200 p-6 space-y-4">
                <div className="flex flex-col sm:flex-row sm:items-baseline sm:justify-between gap-2">
                  <div>
                    <h3 className="text-base font-semibold text-slate-900">
                      Key factors behind this prediction
                    </h3>
                    <p className="text-xs text-slate-500 mt-0.5">
                      Top 8 standardized contributions to churn log-odds relative to dataset average.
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

                <div className="h-[290px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={contributionData}
                      layout="vertical"
                      margin={{ top: 4, right: 24, left: 16, bottom: 8 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#F1F5F9" />
                      <XAxis
                        type="number"
                        tick={{ fontSize: 11, fill: '#64748B' }}
                        axisLine={{ stroke: '#E2E8F0' }}
                        tickFormatter={(v) => (v > 0 ? `+${v}` : String(v))}
                      />
                      <YAxis
                        type="category"
                        dataKey="name"
                        width={168}
                        tick={{ fontSize: 12, fill: '#334155' }}
                        axisLine={false}
                        tickLine={false}
                      />
                      <Tooltip
                        formatter={(value, _name, item) => [
                          `${Number(value) >= 0 ? '+' : ''}${Number(value).toFixed(3)} log-odds (input: ${item.payload.rawValue})`,
                          'Impact',
                        ]}
                        contentStyle={{
                          borderRadius: 8,
                          border: '1px solid #E2E8F0',
                          fontSize: 12,
                        }}
                      />
                      <ReferenceLine x={0} stroke="#64748B" />
                      <Bar dataKey="contribution" radius={[3, 3, 3, 3]} barSize={18}>
                        {contributionData.map((entry) => (
                          <Cell
                            key={entry.name}
                            fill={entry.contribution >= 0 ? '#B91C1C' : '#0F4C81'}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>

                {/* Exact feature vector inspector */}
                <div className="border-t border-slate-100 pt-3">
                  <button
                    type="button"
                    onClick={() => setShowVector((v) => !v)}
                    className="inline-flex items-center gap-1.5 text-xs font-medium text-[#0F4C81] hover:text-[#0C3D68] cursor-pointer"
                  >
                    {showVector ? (
                      <ChevronUp className="h-4 w-4" />
                    ) : (
                      <ChevronDown className="h-4 w-4" />
                    )}
                    {showVector
                      ? 'Hide encoded feature vector'
                      : 'Inspect exact encoded feature vector (14 dimensions)'}
                  </button>

                  {showVector && (
                    <div className="mt-3 overflow-x-auto">
                      <table className="w-full text-xs text-left border-collapse">
                        <thead>
                          <tr className="border-b border-slate-200 text-slate-500">
                            <th className="py-1.5 pr-3 font-medium">Idx</th>
                            <th className="py-1.5 pr-3 font-medium">Feature name</th>
                            <th className="py-1.5 text-right font-medium">Encoded value</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                          {ENCODED_FEATURE_SPECS.map((spec, idx) => (
                            <tr key={spec.name} className="hover:bg-slate-50/70">
                              <td className="py-1.5 pr-3 text-slate-400">{idx}</td>
                              <td className="py-1.5 pr-3 text-slate-700">{spec.name}</td>
                              <td className="py-1.5 text-right text-slate-900">
                                {result.featureVector[idx]}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              </div>
            </>
          )}
        </section>
      </div>

      {/* Recent Session Predictions Table */}
      {history.length > 0 && (
        <section className="rounded-xl bg-white border border-slate-200 overflow-hidden">
          <div className="flex items-center justify-between px-6 py-4 border-b border-slate-100">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Recent session predictions
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Compare profiles tested during this session (stored in browser memory only).
              </p>
            </div>
            <button
              type="button"
              onClick={onClearHistory}
              className="text-xs font-medium text-slate-600 hover:text-slate-900 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              Clear log
            </button>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-sm text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50/70 text-xs text-slate-500">
                  <th className="py-2.5 px-6 font-medium">Time</th>
                  <th className="py-2.5 px-4 font-medium">Contract</th>
                  <th className="py-2.5 px-4 text-right font-medium">Tenure</th>
                  <th className="py-2.5 px-4 text-right font-medium">Monthly</th>
                  <th className="py-2.5 px-4 text-right font-medium">Tickets</th>
                  <th className="py-2.5 px-4 text-right font-medium">Churn prob.</th>
                  <th className="py-2.5 px-6 font-medium">Outcome</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {history.map((row) => (
                  <tr key={row.id} className="hover:bg-slate-50/60 transition-colors">
                    <td className="py-2.5 px-6 text-xs font-mono tabular-nums text-slate-500">
                      {row.timestamp}
                    </td>
                    <td className="py-2.5 px-4 text-slate-800">{row.contract}</td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700">
                      {row.tenure} mo
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700">
                      ${row.monthlyCharges.toFixed(2)}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700">
                      {row.supportTickets}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums font-medium text-slate-900">
                      {(row.churnProbability * 100).toFixed(1)}%
                    </td>
                    <td
                      className={`py-2.5 px-6 font-medium text-xs ${
                        row.predictedClass === 1 ? 'text-red-700' : 'text-green-700'
                      }`}
                    >
                      {row.label}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
