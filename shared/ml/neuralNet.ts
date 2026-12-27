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
    winRateVsV4?: number;
    avgLevelGainVsV4?: number;
    winRateVsMaster?: number;
    avgLevelGainVsMaster?: number;
    gamesVsMaster?: number;
    eloGainVsMaster?: number;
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
    /** Optional DanZero-v5 Cross-Action Set Context + State Value Head */
    ctxProj?: LayerWeights;    // [hiddenDim][2 * hiddenDim]
    stateFc?: LayerWeights;    // [stateHidden][2 * hiddenDim]
    stateHead?: LayerWeights;  // [1][stateHidden]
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

interface FlatLayer {
  w: Float64Array; // row-major [outDim * inDim]
  b: Float64Array; // [outDim]
  inDim: number;
  outDim: number;
}

function flattenLayer(layer: LayerWeights): FlatLayer {
  const outDim = layer.bias.length;
  const inDim = outDim > 0 ? layer.weight[0].length : 0;
  const w = new Float64Array(outDim * inDim);
  const b = new Float64Array(outDim);
  for (let i = 0; i < outDim; i++) {
    b[i] = layer.bias[i];
    const row = layer.weight[i];
    const base = i * inDim;
    for (let j = 0; j < inDim; j++) {
      w[base + j] = row[j];
    }
  }
  return { w, b, inDim, outDim };
}

function linearInto(x: Float64Array, layer: FlatLayer, out: Float64Array): void {
  const { w, b, inDim, outDim } = layer;
  const inDim4 = inDim & ~3;
  for (let i = 0; i < outDim; i++) {
    let sum = b[i];
    const base = i * inDim;
    let j = 0;
    for (; j < inDim4; j += 4) {
      const o = base + j;
      sum +=
        w[o] * x[j] +
        w[o + 1] * x[j + 1] +
        w[o + 2] * x[j + 2] +
        w[o + 3] * x[j + 3];
    }
    for (; j < inDim; j++) {
      sum += w[base + j] * x[j];
    }
    out[i] = sum;
  }
}

function linearSliceInto(
  xFlat: Float64Array,
  xOffset: number,
  layer: FlatLayer,
  out: Float64Array
): void {
  const { w, b, inDim, outDim } = layer;
  const inDim4 = inDim & ~3;
  for (let i = 0; i < outDim; i++) {
    let sum = b[i];
    const base = i * inDim;
    let j = 0;
    for (; j < inDim4; j += 4) {
      const o = base + j;
      const xo = xOffset + j;
      sum +=
        w[o] * xFlat[xo] +
        w[o + 1] * xFlat[xo + 1] +
        w[o + 2] * xFlat[xo + 2] +
        w[o + 3] * xFlat[xo + 3];
    }
    for (; j < inDim; j++) {
      sum += w[base + j] * xFlat[xOffset + j];
    }
    out[i] = sum;
  }
}

function siluInPlace(x: Float64Array): void {
  for (let i = 0; i < x.length; i++) {
    const v = x[i];
    x[i] = v / (1 + Math.exp(-v));
  }
}

function siluResidualInPlace(dst: Float64Array, skip: Float64Array): void {
  for (let i = 0; i < dst.length; i++) {
    const v = dst[i];
    dst[i] = v / (1 + Math.exp(-v)) + skip[i];
  }
}

function siluResidualWithCtxInPlace(
  dst: Float64Array,
  ctxAdd: Float64Array,
  skipFlat: Float64Array,
  skipOffset: number
): void {
  const n = dst.length;
  for (let i = 0; i < n; i++) {
    const v = dst[i] + ctxAdd[i];
    dst[i] = v / (1 + Math.exp(-v)) + skipFlat[skipOffset + i];
  }
}

function softmaxInto(logits: Float64Array, out: Float64Array): void {
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - maxVal);
    out[i] = e;
    sum += e;
  }
  const invSum = 1 / sum;
  for (let i = 0; i < logits.length; i++) {
    out[i] *= invSum;
  }
}

/**
 * Zero-dependency inference engine supporting BOTH:
 * - DanZero-v4 (128D Residual MLP)
 * - DanZero-v5 (192D Cross-Action Set-Context ResNet + State-Value Head V(s))
 * Matches `ml/model.py` exact forward pass using flattened contiguous Float64Arrays & reusable scratch buffers.
 */
export class GuanDanNeuralNet {
  public readonly meta: ModelWeightsFile;
  public readonly inputDim: number;
  public readonly hiddenDim: number;
  public readonly hasCrossActionContext: boolean;

  private readonly mean: Float64Array;
  private readonly invStd: Float64Array;
  private readonly fc1: FlatLayer;
  private readonly fc2: FlatLayer;
  private readonly fc3: FlatLayer;
  private readonly valueHead: FlatLayer;
  private readonly outcomeHead: FlatLayer;
  private readonly ctxProj: FlatLayer | null;
  private readonly stateFc: FlatLayer | null;
  private readonly stateHead: FlatLayer | null;

  private readonly xBuf: Float64Array;
  private readonly h1Buf: Float64Array;
  private readonly h2Buf: Float64Array;
  private readonly h3Buf: Float64Array;
  private readonly valBuf: Float64Array;
  private readonly logitsBuf: Float64Array;
  private readonly probsBuf: Float64Array;
  private readonly ctxInBuf: Float64Array;
  private readonly ctxAddBuf: Float64Array;
  private readonly stateHidBuf: Float64Array;
  private readonly stateValBuf: Float64Array;
  private h2SetBuf: Float64Array;

  constructor(weights: ModelWeightsFile) {
    if (weights.inputDim > FEATURE_DIM || weights.inputDim <= 0) {
      throw new Error(`Model inputDim ${weights.inputDim} out of supported range (1..${FEATURE_DIM})`);
    }
    this.meta = weights;
    this.inputDim = weights.inputDim;
    this.hiddenDim = weights.hiddenDim;
    this.mean = new Float64Array(this.inputDim);
    this.invStd = new Float64Array(this.inputDim);
    for (let i = 0; i < this.inputDim; i++) {
      this.mean[i] = weights.featureMean[i];
      const s = weights.featureStd[i];
      this.invStd[i] = s > 1e-6 ? 1.0 / s : 1.0;
    }
    this.fc1 = flattenLayer(weights.layers.fc1);
    this.fc2 = flattenLayer(weights.layers.fc2);
    this.fc3 = flattenLayer(weights.layers.fc3);
    this.valueHead = flattenLayer(weights.layers.valueHead);
    this.outcomeHead = flattenLayer(weights.layers.outcomeHead);

    this.ctxProj = weights.layers.ctxProj ? flattenLayer(weights.layers.ctxProj) : null;
    this.stateFc = weights.layers.stateFc ? flattenLayer(weights.layers.stateFc) : null;
    this.stateHead = weights.layers.stateHead ? flattenLayer(weights.layers.stateHead) : null;
    this.hasCrossActionContext = this.ctxProj !== null;

    this.xBuf = new Float64Array(this.inputDim);
    this.h1Buf = new Float64Array(this.fc1.outDim);
    this.h2Buf = new Float64Array(this.fc2.outDim);
    this.h3Buf = new Float64Array(this.fc3.outDim);
    this.valBuf = new Float64Array(this.valueHead.outDim);
    this.logitsBuf = new Float64Array(this.outcomeHead.outDim);
    this.probsBuf = new Float64Array(this.outcomeHead.outDim);
    this.ctxInBuf = new Float64Array(this.fc2.outDim * 2);
    this.ctxAddBuf = new Float64Array(this.fc3.outDim);
    this.stateHidBuf = new Float64Array(this.stateFc ? this.stateFc.outDim : 1);
    this.stateValBuf = new Float64Array(1);
    this.h2SetBuf = new Float64Array(this.fc2.outDim * 64);
  }

  private ensureH2SetCapacity(m: number): void {
    const need = m * this.hiddenDim;
    if (this.h2SetBuf.length < need) {
      this.h2SetBuf = new Float64Array(Math.max(need, this.h2SetBuf.length * 2));
    }
  }

  private encodeToH2(rawFeatures: Float32Array, outFlat: Float64Array, outOffset: number): void {
    const n = this.inputDim;
    if (rawFeatures.length < n) {
      throw new Error(`Feature length ${rawFeatures.length} < model inputDim ${n}`);
    }
    const x = this.xBuf;
    const mean = this.mean;
    const invStd = this.invStd;
    for (let i = 0; i < n; i++) {
      x[i] = (rawFeatures[i] - mean[i]) * invStd[i];
    }

    linearInto(x, this.fc1, this.h1Buf);
    siluInPlace(this.h1Buf);

    linearInto(this.h1Buf, this.fc2, this.h2Buf);
    const H = this.hiddenDim;
    const h1 = this.h1Buf;
    const h2 = this.h2Buf;
    for (let i = 0; i < H; i++) {
      const v = h2[i];
      outFlat[outOffset + i] = v / (1 + Math.exp(-v)) + h1[i];
    }
  }

  private forwardSingleTrunk(rawFeatures: Float32Array): void {
    this.encodeToH2(rawFeatures, this.h2Buf, 0);
    if (this.ctxProj !== null) {
      const H = this.hiddenDim;
      for (let i = 0; i < H; i++) {
        const v = this.h2Buf[i];
        this.ctxInBuf[i] = v;
        this.ctxInBuf[H + i] = v;
      }
      linearInto(this.ctxInBuf, this.ctxProj, this.ctxAddBuf);
      linearInto(this.h2Buf, this.fc3, this.h3Buf);
      siluResidualWithCtxInPlace(this.h3Buf, this.ctxAddBuf, this.h2Buf, 0);
    } else {
      linearInto(this.h2Buf, this.fc3, this.h3Buf);
      siluResidualInPlace(this.h3Buf, this.h2Buf);
    }
  }

  private computeContextPool(m: number): number {
    const H = this.hiddenDim;
    const h2All = this.h2SetBuf;
    const ctxIn = this.ctxInBuf;
    const invM = 1.0 / m;

    // Initialize with action 0
    for (let i = 0; i < H; i++) {
      const v = h2All[i];
      ctxIn[i] = v;
      ctxIn[H + i] = v;
    }
    for (let a = 1; a < m; a++) {
      const off = a * H;
      for (let i = 0; i < H; i++) {
        const v = h2All[off + i];
        ctxIn[i] += v;
        if (v > ctxIn[H + i]) ctxIn[H + i] = v;
      }
    }
    for (let i = 0; i < H; i++) {
      ctxIn[i] *= invM;
    }

    linearInto(ctxIn, this.ctxProj!, this.ctxAddBuf);

    if (this.stateFc !== null && this.stateHead !== null) {
      linearInto(ctxIn, this.stateFc, this.stateHidBuf);
      siluInPlace(this.stateHidBuf);
      linearInto(this.stateHidBuf, this.stateHead, this.stateValBuf);
      const sv = this.stateValBuf[0];
      return sv > 4 ? 4 : sv < -4 ? -4 : sv;
    }
    return 0;
  }

  /** Fast Q-value-only forward pass for a single action. */
  public predictQ(rawFeatures: Float32Array): number {
    this.forwardSingleTrunk(rawFeatures);
    linearInto(this.h3Buf, this.valueHead, this.valBuf);
    const v = this.valBuf[0];
    return v > 4 ? 4 : v < -4 ? -4 : v;
  }

  /** Full single-action prediction (Q + 6-outcome probabilities). */
  public predict(rawFeatures: Float32Array): NeuralPrediction {
    this.forwardSingleTrunk(rawFeatures);
    return this.readHeadsFromH3();
  }

  /**
   * Evaluate the ENTIRE set of M legal candidate actions simultaneously with full
   * Cross-Action Set Context (DanZero-v5) and State-Value head V(s).
   * Falls back seamlessly to per-action forward passes for DanZero-v4 weights!
   */
  public predictSetQ(allFeatures: Float32Array[]): { qValues: Float64Array; stateValue: number } {
    const m = allFeatures.length;
    const qValues = new Float64Array(m);
    if (m === 0) return { qValues, stateValue: 0 };

    if (!this.hasCrossActionContext) {
      let maxQ = -Infinity;
      for (let a = 0; a < m; a++) {
        const q = this.predictQ(allFeatures[a]);
        qValues[a] = q;
        if (q > maxQ) maxQ = q;
      }
      return { qValues, stateValue: maxQ };
    }

    this.ensureH2SetCapacity(m);
    const H = this.hiddenDim;
    for (let a = 0; a < m; a++) {
      this.encodeToH2(allFeatures[a], this.h2SetBuf, a * H);
    }

    const stateValue = this.computeContextPool(m);
    const h2All = this.h2SetBuf;
    const ctxAdd = this.ctxAddBuf;

    for (let a = 0; a < m; a++) {
      const off = a * H;
      linearSliceInto(h2All, off, this.fc3, this.h3Buf);
      siluResidualWithCtxInPlace(this.h3Buf, ctxAdd, h2All, off);
      linearInto(this.h3Buf, this.valueHead, this.valBuf);
      const v = this.valBuf[0];
      qValues[a] = v > 4 ? 4 : v < -4 ? -4 : v;
    }

    return { qValues, stateValue };
  }

  /** Full set evaluation returning both per-action NeuralPredictions and V(s). */
  public predictSet(allFeatures: Float32Array[]): { preds: NeuralPrediction[]; stateValue: number } {
    const m = allFeatures.length;
    const preds: NeuralPrediction[] = new Array(m);
    if (m === 0) return { preds, stateValue: 0 };

    if (!this.hasCrossActionContext) {
      let maxQ = -Infinity;
      for (let a = 0; a < m; a++) {
        const p = this.predict(allFeatures[a]);
        preds[a] = p;
        if (p.expectedLevelGain > maxQ) maxQ = p.expectedLevelGain;
      }
      return { preds, stateValue: maxQ };
    }

    this.ensureH2SetCapacity(m);
    const H = this.hiddenDim;
    for (let a = 0; a < m; a++) {
      this.encodeToH2(allFeatures[a], this.h2SetBuf, a * H);
    }

    const stateValue = this.computeContextPool(m);
    const h2All = this.h2SetBuf;
    const ctxAdd = this.ctxAddBuf;

    for (let a = 0; a < m; a++) {
      const off = a * H;
      linearSliceInto(h2All, off, this.fc3, this.h3Buf);
      siluResidualWithCtxInPlace(this.h3Buf, ctxAdd, h2All, off);
      preds[a] = this.readHeadsFromH3();
    }

    return { preds, stateValue };
  }

  private readHeadsFromH3(): NeuralPrediction {
    linearInto(this.h3Buf, this.valueHead, this.valBuf);
    const v = this.valBuf[0];
    const expectedLevelGain = v > 4 ? 4 : v < -4 ? -4 : v;

    linearInto(this.h3Buf, this.outcomeHead, this.logitsBuf);
    softmaxInto(this.logitsBuf, this.probsBuf);
    const p = this.probsBuf;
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
