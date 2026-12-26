export type ContractType = 'Month-to-month' | 'One year' | 'Two year';
export type InternetServiceType = 'Fiber optic' | 'DSL' | 'No';
export type PaymentMethodType =
  | 'Electronic check'
  | 'Mailed check'
  | 'Bank transfer (automatic)'
  | 'Credit card (automatic)';
export type BinaryChoice = 'Yes' | 'No';

export interface CustomerFeatures {
  tenure: number;
  monthly_charges: number;
  total_charges: number;
  support_tickets: number;
  contract: ContractType;
  internet_service: InternetServiceType;
  payment_method: PaymentMethodType;
  tech_support: BinaryChoice;
  paperless_billing: BinaryChoice;
  senior_citizen: BinaryChoice;
}

export const RAW_FEATURE_ORDER: readonly (keyof CustomerFeatures)[] = [
  'tenure',
  'monthly_charges',
  'total_charges',
  'support_tickets',
  'contract',
  'internet_service',
  'payment_method',
  'tech_support',
  'paperless_billing',
  'senior_citizen',
] as const;

export const NUMERIC_FEATURES: readonly (
  | 'tenure'
  | 'monthly_charges'
  | 'total_charges'
  | 'support_tickets'
)[] = ['tenure', 'monthly_charges', 'total_charges', 'support_tickets'] as const;

export const CONTRACT_OPTIONS: readonly ContractType[] = [
  'Month-to-month',
  'One year',
  'Two year',
] as const;

export const INTERNET_OPTIONS: readonly InternetServiceType[] = [
  'Fiber optic',
  'DSL',
  'No',
] as const;

export const PAYMENT_OPTIONS: readonly PaymentMethodType[] = [
  'Electronic check',
  'Mailed check',
  'Bank transfer (automatic)',
  'Credit card (automatic)',
] as const;

export const BINARY_OPTIONS: readonly BinaryChoice[] = ['Yes', 'No'] as const;

export const DEFAULT_INPUTS: CustomerFeatures = {
  tenure: 18,
  monthly_charges: 74.5,
  total_charges: 1341.0,
  support_tickets: 2,
  contract: 'Month-to-month',
  internet_service: 'Fiber optic',
  payment_method: 'Electronic check',
  tech_support: 'No',
  paperless_billing: 'Yes',
  senior_citizen: 'No',
};

export interface PresetProfile {
  id: string;
  label: string;
  description: string;
  values: CustomerFeatures;
}

export const PRESET_PROFILES: readonly PresetProfile[] = [
  {
    id: 'high-risk',
    label: 'High churn risk',
    description: 'Short tenure, month-to-month fiber plan, frequent tickets.',
    values: {
      tenure: 4,
      monthly_charges: 96.0,
      total_charges: 384.0,
      support_tickets: 5,
      contract: 'Month-to-month',
      internet_service: 'Fiber optic',
      payment_method: 'Electronic check',
      tech_support: 'No',
      paperless_billing: 'Yes',
      senior_citizen: 'Yes',
    },
  },
  {
    id: 'borderline',
    label: 'Moderate watch',
    description: 'Mid-tenure DSL subscriber with occasional support requests.',
    values: {
      tenure: 20,
      monthly_charges: 64.5,
      total_charges: 1290.0,
      support_tickets: 3,
      contract: 'Month-to-month',
      internet_service: 'DSL',
      payment_method: 'Mailed check',
      tech_support: 'No',
      paperless_billing: 'No',
      senior_citizen: 'No',
    },
  },
  {
    id: 'loyal',
    label: 'Loyal subscriber',
    description: 'Long tenure, two-year contract, automatic billing, tech support.',
    values: {
      tenure: 56,
      monthly_charges: 68.0,
      total_charges: 3808.0,
      support_tickets: 0,
      contract: 'Two year',
      internet_service: 'DSL',
      payment_method: 'Bank transfer (automatic)',
      tech_support: 'Yes',
      paperless_billing: 'No',
      senior_citizen: 'No',
    },
  },
];

export interface EncodedFeatureSpec {
  name: string;
  label: string;
  source: keyof CustomerFeatures;
  kind: 'numeric' | 'categorical';
  category?: string;
}

export const ENCODED_FEATURE_SPECS: readonly EncodedFeatureSpec[] = [
  { name: 'tenure', label: 'Tenure (months)', source: 'tenure', kind: 'numeric' },
  {
    name: 'monthly_charges',
    label: 'Monthly charges ($)',
    source: 'monthly_charges',
    kind: 'numeric',
  },
  {
    name: 'total_charges',
    label: 'Total charges ($)',
    source: 'total_charges',
    kind: 'numeric',
  },
  {
    name: 'support_tickets',
    label: 'Support tickets (90d)',
    source: 'support_tickets',
    kind: 'numeric',
  },
  {
    name: 'contract_One year',
    label: 'Contract: One year',
    source: 'contract',
    kind: 'categorical',
    category: 'One year',
  },
  {
    name: 'contract_Two year',
    label: 'Contract: Two year',
    source: 'contract',
    kind: 'categorical',
    category: 'Two year',
  },
  {
    name: 'internet_service_Fiber optic',
    label: 'Internet: Fiber optic',
    source: 'internet_service',
    kind: 'categorical',
    category: 'Fiber optic',
  },
  {
    name: 'internet_service_No',
    label: 'Internet: None',
    source: 'internet_service',
    kind: 'categorical',
    category: 'No',
  },
  {
    name: 'payment_method_Credit card (automatic)',
    label: 'Payment: Credit card (auto)',
    source: 'payment_method',
    kind: 'categorical',
    category: 'Credit card (automatic)',
  },
  {
    name: 'payment_method_Electronic check',
    label: 'Payment: Electronic check',
    source: 'payment_method',
    kind: 'categorical',
    category: 'Electronic check',
  },
  {
    name: 'payment_method_Mailed check',
    label: 'Payment: Mailed check',
    source: 'payment_method',
    kind: 'categorical',
    category: 'Mailed check',
  },
  {
    name: 'tech_support_Yes',
    label: 'Tech support: Yes',
    source: 'tech_support',
    kind: 'categorical',
    category: 'Yes',
  },
  {
    name: 'paperless_billing_Yes',
    label: 'Paperless billing: Yes',
    source: 'paperless_billing',
    kind: 'categorical',
    category: 'Yes',
  },
  {
    name: 'senior_citizen_Yes',
    label: 'Senior citizen: Yes',
    source: 'senior_citizen',
    kind: 'categorical',
    category: 'Yes',
  },
] as const;

export function encodeFeatures(input: CustomerFeatures): number[] {
  return [
    input.tenure,
    input.monthly_charges,
    input.total_charges,
    input.support_tickets,
    input.contract === 'One year' ? 1 : 0,
    input.contract === 'Two year' ? 1 : 0,
    input.internet_service === 'Fiber optic' ? 1 : 0,
    input.internet_service === 'No' ? 1 : 0,
    input.payment_method === 'Credit card (automatic)' ? 1 : 0,
    input.payment_method === 'Electronic check' ? 1 : 0,
    input.payment_method === 'Mailed check' ? 1 : 0,
    input.tech_support === 'Yes' ? 1 : 0,
    input.paperless_billing === 'Yes' ? 1 : 0,
    input.senior_citizen === 'Yes' ? 1 : 0,
  ];
}

export interface ValidationIssue {
  field: keyof CustomerFeatures;
  message: string;
  severity: 'error' | 'warning';
}

export function validateCustomerInput(input: CustomerFeatures): ValidationIssue[] {
  const issues: ValidationIssue[] = [];

  if (!Number.isFinite(input.tenure) || input.tenure < 0 || input.tenure > 72) {
    issues.push({
      field: 'tenure',
      message: 'Tenure must be between 0 and 72 months.',
      severity: 'error',
    });
  }
  if (
    !Number.isFinite(input.monthly_charges) ||
    input.monthly_charges < 18 ||
    input.monthly_charges > 120
  ) {
    issues.push({
      field: 'monthly_charges',
      message: 'Monthly charges must be between $18 and $120.',
      severity: 'error',
    });
  }
  if (
    !Number.isFinite(input.total_charges) ||
    input.total_charges < 0 ||
    input.total_charges > 10000
  ) {
    issues.push({
      field: 'total_charges',
      message: 'Total charges must be between $0 and $10,000.',
      severity: 'error',
    });
  }
  if (
    !Number.isFinite(input.support_tickets) ||
    !Number.isInteger(input.support_tickets) ||
    input.support_tickets < 0 ||
    input.support_tickets > 10
  ) {
    issues.push({
      field: 'support_tickets',
      message: 'Support tickets must be a whole number from 0 to 10.',
      severity: 'error',
    });
  }
  if (!CONTRACT_OPTIONS.includes(input.contract)) {
    issues.push({
      field: 'contract',
      message: 'Select a valid contract type.',
      severity: 'error',
    });
  }
  if (!INTERNET_OPTIONS.includes(input.internet_service)) {
    issues.push({
      field: 'internet_service',
      message: 'Select a valid internet service option.',
      severity: 'error',
    });
  }
  if (!PAYMENT_OPTIONS.includes(input.payment_method)) {
    issues.push({
      field: 'payment_method',
      message: 'Select a valid payment method.',
      severity: 'error',
    });
  }
  if (!BINARY_OPTIONS.includes(input.tech_support)) {
    issues.push({
      field: 'tech_support',
      message: 'Choose Yes or No for tech support.',
      severity: 'error',
    });
  }
  if (!BINARY_OPTIONS.includes(input.paperless_billing)) {
    issues.push({
      field: 'paperless_billing',
      message: 'Choose Yes or No for paperless billing.',
      severity: 'error',
    });
  }
  if (!BINARY_OPTIONS.includes(input.senior_citizen)) {
    issues.push({
      field: 'senior_citizen',
      message: 'Choose Yes or No for senior citizen status.',
      severity: 'error',
    });
  }

  // Domain consistency warnings (non-blocking)
  if (
    Number.isFinite(input.tenure) &&
    Number.isFinite(input.monthly_charges) &&
    Number.isFinite(input.total_charges)
  ) {
    const expected = input.tenure * input.monthly_charges;
    if (input.tenure === 0 && input.total_charges > input.monthly_charges) {
      issues.push({
        field: 'total_charges',
        message:
          'New accounts (0 months tenure) typically have total charges at or below one billing cycle.',
        severity: 'warning',
      });
    } else if (expected > 200 && Math.abs(input.total_charges - expected) / expected > 0.45) {
      issues.push({
        field: 'total_charges',
        message: `Total charges differ noticeably from tenure × monthly rate (~$${Math.round(expected).toLocaleString()}). Prediction remains valid if reflecting historical discounts or plan changes.`,
        severity: 'warning',
      });
    }
  }

  return issues;
}

export interface ModelArtifact {
  model_name: string;
  algorithm: string;
  version: string;
  trained_at: string;
  random_seed: number;
  regularization_lambda: number;
  dataset: {
    name: string;
    total_samples: number;
    train_samples: number;
    test_samples: number;
    positive_class_rate: number;
    negative_class_count: number;
    positive_class_count: number;
    description: string;
  };
  raw_feature_order: string[];
  encoded_feature_names: string[];
  scaler: {
    means: number[];
    stds: number[];
  };
  coefficients: number[];
  intercept: number;
  metrics: {
    accuracy: number;
    precision: number;
    recall: number;
    f1: number;
    roc_auc: number;
    log_loss: number;
    cv_accuracy_mean: number;
    cv_accuracy_std: number;
    cv_auc_mean: number;
    confusion_matrix: {
      tn: number;
      fp: number;
      fn: number;
      tp: number;
    };
  };
  roc_curve: { fpr: number; tpr: number; threshold: number }[];
  feature_importance: {
    name: string;
    label: string;
    coefficient: number;
    abs_coefficient: number;
    direction: 'increases_churn' | 'reduces_churn';
  }[];
  contract_churn_rates: {
    category: string;
    total: number;
    churn_rate: number;
  }[];
  tenure_distribution: {
    bucket: string;
    retained: number;
    churned: number;
  }[];
}
