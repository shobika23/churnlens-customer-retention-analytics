import fs from 'node:fs';
import path from 'node:path';
import {
  ENCODED_FEATURE_SPECS,
  RAW_FEATURE_ORDER,
  encodeFeatures,
  type BinaryChoice,
  type ContractType,
  type CustomerFeatures,
  type InternetServiceType,
  type ModelArtifact,
  type PaymentMethodType,
} from '../src/ml/schema.ts';

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sampleNormal(rng: () => number, mean = 0, std = 1): number {
  const u1 = Math.max(rng(), 1e-7);
  const u2 = rng();
  const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  return mean + z * std;
}

function sigmoid(z: number): number {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

interface SampleRow {
  features: CustomerFeatures;
  encoded: number[];
  label: 0 | 1;
}

function pickWeighted<T>(rng: () => number, items: readonly [T, number][]): T {
  const r = rng();
  let acc = 0;
  for (const [val, w] of items) {
    acc += w;
    if (r <= acc) return val;
  }
  return items[items.length - 1][0];
}

function generateDataset(n: number, seed: number): SampleRow[] {
  const rng = mulberry32(seed);
  const rows: SampleRow[] = [];

  for (let i = 0; i < n; i++) {
    const contract = pickWeighted<ContractType>(rng, [
      ['Month-to-month', 0.54],
      ['One year', 0.24],
      ['Two year', 0.22],
    ]);

    const tenureBase =
      contract === 'Two year'
        ? 46 + sampleNormal(rng, 0, 14)
        : contract === 'One year'
          ? 30 + sampleNormal(rng, 0, 14)
          : 15 + sampleNormal(rng, 0, 14);
    const tenure = Math.max(1, Math.min(72, Math.round(tenureBase)));

    const internet_service = pickWeighted<InternetServiceType>(rng, [
      ['Fiber optic', 0.44],
      ['DSL', 0.34],
      ['No', 0.22],
    ]);

    const tech_support: BinaryChoice =
      internet_service === 'No'
        ? 'No'
        : contract === 'Two year'
          ? pickWeighted(rng, [
              ['Yes', 0.56],
              ['No', 0.44],
            ])
          : pickWeighted(rng, [
              ['Yes', 0.31],
              ['No', 0.69],
            ]);

    const senior_citizen = pickWeighted<BinaryChoice>(rng, [
      ['No', 0.82],
      ['Yes', 0.18],
    ]);

    const paperless_billing = pickWeighted<BinaryChoice>(rng, [
      ['Yes', 0.59],
      ['No', 0.41],
    ]);

    const payment_method = pickWeighted<PaymentMethodType>(rng, [
      ['Electronic check', 0.34],
      ['Mailed check', 0.21],
      ['Bank transfer (automatic)', 0.23],
      ['Credit card (automatic)', 0.22],
    ]);

    const baseRate =
      internet_service === 'Fiber optic' ? 86 : internet_service === 'DSL' ? 56 : 24;
    const supportFee = tech_support === 'Yes' ? 8 : 0;
    const monthly_charges = Number(
      Math.max(18, Math.min(119.5, baseRate + supportFee + sampleNormal(rng, 0, 9.5))).toFixed(2),
    );

    const billingNoise = 0.94 + rng() * 0.12;
    const total_charges = Number(Math.max(0, tenure * monthly_charges * billingNoise).toFixed(2));

    const ticketLambda =
      (contract === 'Month-to-month' ? 1.8 : 0.9) +
      (internet_service === 'Fiber optic' ? 0.7 : 0.2) +
      (tech_support === 'Yes' ? -0.45 : 0.25);
    const support_tickets = Math.max(
      0,
      Math.min(10, Math.round(Math.max(0, ticketLambda + sampleNormal(rng, 0, 1.35)))),
    );

    // Underlying log-odds generating process with realistic noise
    let logOdds = -1.25;
    logOdds += -0.046 * (tenure - 24);
    logOdds += 0.022 * (monthly_charges - 62);
    logOdds += 0.44 * (support_tickets - 1.5);
    if (contract === 'One year') logOdds -= 0.78;
    if (contract === 'Two year') logOdds -= 1.68;
    if (internet_service === 'Fiber optic') logOdds += 0.68;
    if (internet_service === 'No') logOdds -= 0.72;
    if (payment_method === 'Electronic check') logOdds += 0.56;
    if (payment_method === 'Mailed check') logOdds += 0.14;
    if (payment_method === 'Credit card (automatic)') logOdds -= 0.16;
    if (tech_support === 'Yes') logOdds -= 0.62;
    if (paperless_billing === 'Yes') logOdds += 0.28;
    if (senior_citizen === 'Yes') logOdds += 0.34;
    logOdds += sampleNormal(rng, 0, 0.55);

    const prob = sigmoid(logOdds);
    const label: 0 | 1 = rng() < prob ? 1 : 0;

    const features: CustomerFeatures = {
      tenure,
      monthly_charges,
      total_charges,
      support_tickets,
      contract,
      internet_service,
      payment_method,
      tech_support,
      paperless_billing,
      senior_citizen,
    };

    rows.push({
      features,
      encoded: encodeFeatures(features),
      label,
    });
  }

  return rows;
}

function fitScaler(X: number[][]): { means: number[]; stds: number[] } {
  const n = X.length;
  const d = X[0].length;
  const means = new Array<number>(d).fill(0);
  const stds = new Array<number>(d).fill(0);

  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) means[j] += X[i][j];
  }
  for (let j = 0; j < d; j++) means[j] /= n;

  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) {
      const diff = X[i][j] - means[j];
      stds[j] += diff * diff;
    }
  }
  for (let j = 0; j < d; j++) {
    const s = Math.sqrt(stds[j] / n);
    stds[j] = s < 1e-8 ? 1 : s;
  }
  return { means, stds };
}

function transformX(X: number[][], means: number[], stds: number[]): number[][] {
  return X.map((row) => row.map((v, j) => (v - means[j]) / stds[j]));
}

function fitLogisticRegression(
  X: number[][],
  y: number[],
  lambda: number,
  epochs = 850,
  lr = 0.28,
): { weights: number[]; bias: number } {
  const n = X.length;
  const d = X[0].length;
  const weights = new Array<number>(d).fill(0);
  let bias = 0;

  for (let epoch = 0; epoch < epochs; epoch++) {
    const gradW = new Array<number>(d).fill(0);
    let gradB = 0;

    for (let i = 0; i < n; i++) {
      let z = bias;
      const row = X[i];
      for (let j = 0; j < d; j++) z += row[j] * weights[j];
      const err = sigmoid(z) - y[i];
      gradB += err;
      for (let j = 0; j < d; j++) gradW[j] += err * row[j];
    }

    const step = lr / (1 + epoch * 0.002);
    bias -= (step * gradB) / n;
    for (let j = 0; j < d; j++) {
      const reg = (lambda * weights[j]) / n;
      weights[j] -= step * (gradW[j] / n + reg);
    }
  }

  return { weights, bias };
}

function predictProbs(
  X: number[][],
  weights: number[],
  bias: number,
): number[] {
  return X.map((row) => {
    let z = bias;
    for (let j = 0; j < row.length; j++) z += row[j] * weights[j];
    return sigmoid(z);
  });
}

function computeAuc(yTrue: number[], probs: number[]): number {
  const pairs = yTrue.map((y, idx) => ({ y, p: probs[idx] }));
  pairs.sort((a, b) => b.p - a.p);
  let tp = 0;
  let fp = 0;
  const pos = yTrue.filter((v) => v === 1).length;
  const neg = yTrue.length - pos;
  if (pos === 0 || neg === 0) return 0.5;
  let prevTp = 0;
  let prevFp = 0;
  let auc = 0;
  for (let i = 0; i < pairs.length; i++) {
    if (pairs[i].y === 1) tp++;
    else fp++;
    if (i === pairs.length - 1 || pairs[i + 1].p !== pairs[i].p) {
      auc += ((fp - prevFp) * (tp + prevTp)) / 2;
      prevTp = tp;
      prevFp = fp;
    }
  }
  return auc / (pos * neg);
}

function buildRocCurve(
  yTrue: number[],
  probs: number[],
  steps = 40,
): { fpr: number; tpr: number; threshold: number }[] {
  const pos = yTrue.filter((v) => v === 1).length;
  const neg = yTrue.length - pos;
  const points: { fpr: number; tpr: number; threshold: number }[] = [];
  for (let s = steps; s >= 0; s--) {
    const threshold = s / steps;
    let tp = 0;
    let fp = 0;
    for (let i = 0; i < yTrue.length; i++) {
      if (probs[i] >= threshold) {
        if (yTrue[i] === 1) tp++;
        else fp++;
      }
    }
    points.push({
      fpr: Number((fp / neg).toFixed(4)),
      tpr: Number((tp / pos).toFixed(4)),
      threshold: Number(threshold.toFixed(2)),
    });
  }
  return points;
}

function evaluate(yTrue: number[], probs: number[], threshold = 0.5) {
  let tn = 0;
  let fp = 0;
  let fn = 0;
  let tp = 0;
  let loss = 0;

  for (let i = 0; i < yTrue.length; i++) {
    const p = Math.min(1 - 1e-7, Math.max(1e-7, probs[i]));
    loss += -(yTrue[i] * Math.log(p) + (1 - yTrue[i]) * Math.log(1 - p));
    const pred = probs[i] >= threshold ? 1 : 0;
    if (yTrue[i] === 1 && pred === 1) tp++;
    else if (yTrue[i] === 0 && pred === 1) fp++;
    else if (yTrue[i] === 1 && pred === 0) fn++;
    else tn++;
  }

  const accuracy = (tp + tn) / yTrue.length;
  const precision = tp + fp === 0 ? 0 : tp / (tp + fp);
  const recall = tp + fn === 0 ? 0 : tp / (tp + fn);
  const f1 = precision + recall === 0 ? 0 : (2 * precision * recall) / (precision + recall);
  const roc_auc = computeAuc(yTrue, probs);

  return {
    accuracy,
    precision,
    recall,
    f1,
    roc_auc,
    log_loss: loss / yTrue.length,
    confusion_matrix: { tn, fp, fn, tp },
  };
}

function stratifiedSplit(rows: SampleRow[], testRatio: number, seed: number) {
  const rng = mulberry32(seed);
  const shuffle = <T,>(arr: T[]) => {
    const copy = [...arr];
    for (let i = copy.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [copy[i], copy[j]] = [copy[j], copy[i]];
    }
    return copy;
  };
  const pos = shuffle(rows.filter((r) => r.label === 1));
  const neg = shuffle(rows.filter((r) => r.label === 0));
  const posTest = Math.round(pos.length * testRatio);
  const negTest = Math.round(neg.length * testRatio);
  return {
    train: shuffle([...pos.slice(posTest), ...neg.slice(negTest)]),
    test: shuffle([...pos.slice(0, posTest), ...neg.slice(0, negTest)]),
  };
}

const RANDOM_SEED = 42;
const TOTAL_SAMPLES = 2400;
const LAMBDA = 1.2;

const dataset = generateDataset(TOTAL_SAMPLES, RANDOM_SEED);
const { train, test } = stratifiedSplit(dataset, 0.2, RANDOM_SEED + 7);

// 5-fold cross-validation on training set
const folds = 5;
const cvAccs: number[] = [];
const cvAucs: number[] = [];
for (let f = 0; f < folds; f++) {
  const valRows = train.filter((_, i) => i % folds === f);
  const trRows = train.filter((_, i) => i % folds !== f);
  const trX = trRows.map((r) => r.encoded);
  const trY = trRows.map((r) => r.label);
  const valX = valRows.map((r) => r.encoded);
  const valY = valRows.map((r) => r.label);
  const sc = fitScaler(trX);
  const { weights, bias } = fitLogisticRegression(transformX(trX, sc.means, sc.stds), trY, LAMBDA);
  const probs = predictProbs(transformX(valX, sc.means, sc.stds), weights, bias);
  const m = evaluate(valY, probs);
  cvAccs.push(m.accuracy);
  cvAucs.push(m.roc_auc);
}
const cvAccMean = cvAccs.reduce((a, b) => a + b, 0) / folds;
const cvAccStd = Math.sqrt(cvAccs.reduce((a, b) => a + (b - cvAccMean) ** 2, 0) / folds);
const cvAucMean = cvAucs.reduce((a, b) => a + b, 0) / folds;

// Final model fit on full training split
const XTrainRaw = train.map((r) => r.encoded);
const yTrain = train.map((r) => r.label);
const XTestRaw = test.map((r) => r.encoded);
const yTest = test.map((r) => r.label);

const scaler = fitScaler(XTrainRaw);
const XTrain = transformX(XTrainRaw, scaler.means, scaler.stds);
const XTest = transformX(XTestRaw, scaler.means, scaler.stds);

const { weights, bias } = fitLogisticRegression(XTrain, yTrain, LAMBDA);
const testProbs = predictProbs(XTest, weights, bias);
const testMetrics = evaluate(yTest, testProbs);
const rocCurve = buildRocCurve(yTest, testProbs, 40);

const positiveCount = dataset.filter((r) => r.label === 1).length;
const negativeCount = dataset.length - positiveCount;

const contractCategories: ContractType[] = ['Month-to-month', 'One year', 'Two year'];
const contractRates = contractCategories.map((category) => {
  const subset = dataset.filter((r) => r.features.contract === category);
  const churned = subset.filter((r) => r.label === 1).length;
  return {
    category,
    total: subset.length,
    churn_rate: Number((churned / subset.length).toFixed(4)),
  };
});

const tenureBuckets: [string, number, number][] = [
  ['0–12m', 0, 12],
  ['13–24m', 13, 24],
  ['25–36m', 25, 36],
  ['37–48m', 37, 48],
  ['49–60m', 49, 60],
  ['61–72m', 61, 72],
];
const tenureDistribution = tenureBuckets.map(([bucket, lo, hi]) => {
  const subset = dataset.filter((r) => r.features.tenure >= lo && r.features.tenure <= hi);
  const churned = subset.filter((r) => r.label === 1).length;
  return {
    bucket,
    retained: subset.length - churned,
    churned,
  };
});

const featureImportance = ENCODED_FEATURE_SPECS.map((spec, idx) => ({
  name: spec.name,
  label: spec.label,
  coefficient: Number(weights[idx].toFixed(4)),
  abs_coefficient: Number(Math.abs(weights[idx]).toFixed(4)),
  direction: (weights[idx] >= 0 ? 'increases_churn' : 'reduces_churn') as
    | 'increases_churn'
    | 'reduces_churn',
})).sort((a, b) => b.abs_coefficient - a.abs_coefficient);

const artifact: ModelArtifact = {
  model_name: 'Telecom Customer Churn Classifier',
  algorithm: 'StandardScaler + One-Hot Encoding + L2 Logistic Regression',
  version: '1.0',
  trained_at: new Date().toISOString().split('T')[0],
  random_seed: RANDOM_SEED,
  regularization_lambda: LAMBDA,
  dataset: {
    name: 'Synthetic Telecom Subscription Benchmark',
    total_samples: TOTAL_SAMPLES,
    train_samples: train.length,
    test_samples: test.length,
    positive_class_rate: Number((positiveCount / TOTAL_SAMPLES).toFixed(4)),
    negative_class_count: negativeCount,
    positive_class_count: positiveCount,
    description:
      'Deterministic 2,400-account benchmark generated with seeded multivariate distributions modeling telecom billing, contract term, service tier, and support interactions. Contains zero personal data.',
  },
  raw_feature_order: [...RAW_FEATURE_ORDER],
  encoded_feature_names: ENCODED_FEATURE_SPECS.map((s) => s.name),
  scaler: {
    means: scaler.means.map((v) => Number(v.toFixed(6))),
    stds: scaler.stds.map((v) => Number(v.toFixed(6))),
  },
  coefficients: weights.map((v) => Number(v.toFixed(6))),
  intercept: Number(bias.toFixed(6)),
  metrics: {
    accuracy: Number(testMetrics.accuracy.toFixed(4)),
    precision: Number(testMetrics.precision.toFixed(4)),
    recall: Number(testMetrics.recall.toFixed(4)),
    f1: Number(testMetrics.f1.toFixed(4)),
    roc_auc: Number(testMetrics.roc_auc.toFixed(4)),
    log_loss: Number(testMetrics.log_loss.toFixed(4)),
    cv_accuracy_mean: Number(cvAccMean.toFixed(4)),
    cv_accuracy_std: Number(cvAccStd.toFixed(4)),
    cv_auc_mean: Number(cvAucMean.toFixed(4)),
    confusion_matrix: testMetrics.confusion_matrix,
  },
  roc_curve: rocCurve,
  feature_importance: featureImportance,
  contract_churn_rates: contractRates,
  tenure_distribution: tenureDistribution,
};

const outPath = path.resolve(process.cwd(), 'src/ml/modelArtifact.json');
fs.writeFileSync(outPath, JSON.stringify(artifact, null, 2) + '\n', 'utf8');
console.log('Trained model saved to', outPath);
console.log('Test metrics:', artifact.metrics);
console.log('Churn rate:', artifact.dataset.positive_class_rate);
