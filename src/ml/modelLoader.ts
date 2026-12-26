import rawArtifact from './modelArtifact.json';
import {
  ENCODED_FEATURE_SPECS,
  encodeFeatures,
  type CustomerFeatures,
  type ModelArtifact,
} from './schema';

export interface FeatureContribution {
  name: string;
  label: string;
  rawValue: string;
  contribution: number;
  direction: 'increases_churn' | 'reduces_churn';
}

export interface PredictionResult {
  predictedClass: 0 | 1;
  label: 'Likely to churn' | 'Likely to stay';
  riskBand: 'Low risk' | 'Moderate watch' | 'High risk';
  churnProbability: number;
  retainProbability: number;
  logOdds: number;
  intercept: number;
  threshold: number;
  featureVector: number[];
  contributions: FeatureContribution[];
  timestamp: string;
}

export class ModelUnavailableError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ModelUnavailableError';
  }
}

// Mirrors @st.cache_resource: loaded and validated once per session.
let cachedModel: ModelArtifact | null = null;

export function loadModel(simulateMissing = false): ModelArtifact {
  if (simulateMissing) {
    throw new ModelUnavailableError(
      'The trained model file (model.joblib) could not be found in the project directory. Run the training script to generate the model artifact, or switch off the missing-file simulation to resume predictions.',
    );
  }

  if (cachedModel) {
    return cachedModel;
  }

  const candidate = rawArtifact as unknown as ModelArtifact;
  if (
    !candidate ||
    !Array.isArray(candidate.coefficients) ||
    !candidate.scaler ||
    !Array.isArray(candidate.scaler.means) ||
    !Array.isArray(candidate.scaler.stds) ||
    candidate.coefficients.length !== ENCODED_FEATURE_SPECS.length ||
    candidate.scaler.means.length !== ENCODED_FEATURE_SPECS.length ||
    candidate.scaler.stds.length !== ENCODED_FEATURE_SPECS.length
  ) {
    throw new ModelUnavailableError(
      'The saved model file appears incomplete or incompatible with the current input schema. Retrain the model to regenerate a valid artifact.',
    );
  }

  cachedModel = candidate;
  return cachedModel;
}

export function clearModelCache(): void {
  cachedModel = null;
}

function sigmoid(z: number): number {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

function formatRawValue(input: CustomerFeatures, source: keyof CustomerFeatures): string {
  const val = input[source];
  if (source === 'tenure') return `${val} mo`;
  if (source === 'monthly_charges') return `$${Number(val).toFixed(2)}`;
  if (source === 'total_charges') return `$${Number(val).toLocaleString(undefined, { maximumFractionDigits: 0 })}`;
  if (source === 'support_tickets') return `${val}`;
  return String(val);
}

export function predictCustomerChurn(
  input: CustomerFeatures,
  model: ModelArtifact,
  threshold = 0.5,
): PredictionResult {
  const vector = encodeFeatures(input);
  if (vector.length !== model.coefficients.length) {
    throw new ModelUnavailableError(
      'Input feature count does not match the model expected feature vector.',
    );
  }

  let logOdds = model.intercept;
  const contributions: FeatureContribution[] = [];

  for (let i = 0; i < vector.length; i++) {
    const mean = model.scaler.means[i];
    const std = model.scaler.stds[i];
    const coef = model.coefficients[i];
    const standardized = (vector[i] - mean) / std;
    const contrib = standardized * coef;
    logOdds += contrib;

    const spec = ENCODED_FEATURE_SPECS[i];
    contributions.push({
      name: spec.name,
      label: spec.label,
      rawValue: formatRawValue(input, spec.source),
      contribution: Number(contrib.toFixed(4)),
      direction: contrib >= 0 ? 'increases_churn' : 'reduces_churn',
    });
  }

  const churnProbability = sigmoid(logOdds);
  const retainProbability = 1 - churnProbability;
  const predictedClass: 0 | 1 = churnProbability >= threshold ? 1 : 0;

  let riskBand: PredictionResult['riskBand'] = 'Low risk';
  if (churnProbability >= 0.65) riskBand = 'High risk';
  else if (churnProbability >= 0.35) riskBand = 'Moderate watch';

  const sortedContributions = [...contributions].sort(
    (a, b) => Math.abs(b.contribution) - Math.abs(a.contribution),
  );

  return {
    predictedClass,
    label: predictedClass === 1 ? 'Likely to churn' : 'Likely to stay',
    riskBand,
    churnProbability,
    retainProbability,
    logOdds,
    intercept: model.intercept,
    threshold,
    featureVector: vector,
    contributions: sortedContributions,
    timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
  };
}
