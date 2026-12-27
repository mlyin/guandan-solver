import { FEATURE_DIM } from './features.js';

export interface LayerWeights {
  weight: number[][]; // [outDim][inDim]
  bias: number[];     // [outDim]
}

export interface TrainingCheckpoint {
  episode: number;
  valueLoss: number;
  outcomeLoss: number;
  winRateVsHeuristic: number;
  avgLevelGainVsHeuristic: number;
}

export interface ModelWeightsFile {
  version: string;
  architecture: string;
  inputDim: number;
  hiddenDim: number;
  trainedEpisodes: number;
  trainingSamples: number;
  trainedAt: string;
  benchmark: {
    gamesPlayed: number;
    winRateVsGreedy: number;
    winRateVsHeuristic: number;
    avgLevelGainVsHeuristic: number;
    doubleWinRateVsHeuristic: number;
    winRateVsV3?: number;
    avgLevelGainVsV3?: number;
  };
  trainingHistory: TrainingCheckpoint[];
  featureMean: number[];
  featureStd: number[];
  layers: {
    fc1: LayerWeights;
    fc2: LayerWeights;
    fc3: LayerWeights;
    valueHead: LayerWeights;   // 1 output -> expected level gain in [-4, 4]
    outcomeHead: LayerWeights; // 6 outputs -> logits for [1-2W, 1-3W, 1-4W, 1-4L, 1-3L, 1-2L]
  };
}

export interface NeuralPrediction {
  /** Expected level gain in [-4, +4] */
  expectedLevelGain: number;
  /** Probability my team wins the hand (1-2, 1-3, or 1-4) */
  winProb: number;
  /** Exact probabilities for the 6 Pagat outcomes */
  probs: {
    win12: number;
    win13: number;
    win14: number;
    loss14: number;
    loss13: number;
    loss12: number;
  };
}

function linear(x: Float32Array, layer: LayerWeights): Float32Array {
  const outDim = layer.bias.length;
  const out = new Float32Array(outDim);
  const w = layer.weight;
  const b = layer.bias;
  for (let i = 0; i < outDim; i++) {
    const row = w[i];
    let sum = b[i];
    for (let j = 0; j < row.length; j++) {
      sum += row[j] * x[j];
    }
    out[i] = sum;
  }
  return out;
}

function siluInPlace(x: Float32Array): Float32Array {
  for (let i = 0; i < x.length; i++) {
    const v = x[i];
    x[i] = v / (1 + Math.exp(-v));
  }
  return x;
}

function softmax(logits: Float32Array): Float32Array {
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }
  const exps = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - maxVal);
    exps[i] = e;
    sum += e;
  }
  for (let i = 0; i < logits.length; i++) {
    exps[i] /= sum;
  }
  return exps;
}

/**
 * Zero-dependency inference engine for the PyTorch-trained DanZero Residual MLP.
 * Matches `ml/model.py` exact forward pass (input norm -> fc1+SiLU -> fc2+SiLU+res -> fc3+SiLU+res -> heads).
 */
export class GuanDanNeuralNet {
  public readonly meta: ModelWeightsFile;

  constructor(weights: ModelWeightsFile) {
    if (weights.inputDim !== FEATURE_DIM) {
      throw new Error(`Model inputDim ${weights.inputDim} != expected ${FEATURE_DIM}`);
    }
    this.meta = weights;
  }

  public predict(rawFeatures: Float32Array): NeuralPrediction {
    const { featureMean, featureStd, layers, inputDim } = this.meta;
    if (rawFeatures.length < inputDim) {
      throw new Error(`Feature length ${rawFeatures.length} < model inputDim ${inputDim}`);
    }
    const x = new Float32Array(inputDim);
    for (let i = 0; i < inputDim; i++) {
      const std = featureStd[i] > 1e-6 ? featureStd[i] : 1.0;
      x[i] = (rawFeatures[i] - featureMean[i]) / std;
    }

    // Layer 1: Linear + SiLU
    const h1 = siluInPlace(linear(x, layers.fc1));

    // Layer 2: Residual block (Linear + SiLU + skip)
    const h2 = siluInPlace(linear(h1, layers.fc2));
    for (let i = 0; i < h2.length; i++) h2[i] += h1[i];

    // Layer 3: Residual block (Linear + SiLU + skip)
    const h3 = siluInPlace(linear(h2, layers.fc3));
    for (let i = 0; i < h3.length; i++) h3[i] += h2[i];

    // Heads
    const valOut = linear(h3, layers.valueHead);
    const expectedLevelGain = Math.max(-4, Math.min(4, valOut[0]));

    const logits = linear(h3, layers.outcomeHead);
    const p = softmax(logits);
    const winProb = p[0] + p[1] + p[2];

    return {
      expectedLevelGain,
      winProb,
      probs: {
        win12: p[0],
        win13: p[1],
        win14: p[2],
        loss14: p[3],
        loss13: p[4],
        loss12: p[5],
      },
    };
  }
}
