/**
 * infer.js — Pure-JavaScript Multi-Architecture Inference Engine
 * Supports SimpleRNN, LSTM, and Bidirectional LSTM with GloVe 200d + Dual Pooling (Avg + Max).
 * Zero external dependencies. Matches Python preprocessing and Keras Float32 tensor math.
 */
(function (global) {
  "use strict";

  const EMOJI_MAP = {
    "😡": " angry face ",
    "🤬": " angry face ",
    "😤": " face with steam from nose ",
    "😭": " loudly crying face ",
    "😢": " crying face ",
    "😞": " disappointed face ",
    "😒": " unamused face ",
    "🙄": " face with rolling eyes ",
    "💔": " broken heart ",
    "👎": " thumbs down ",
    "😊": " smiling face ",
    "😄": " grinning face ",
    "😀": " grinning face ",
    "😂": " face with tears of joy ",
    "😍": " heart eyes ",
    "❤️": " red heart ",
    "❤": " red heart ",
    "👍": " thumbs up ",
    "🙏": " folded hands ",
    "🎉": " party popper ",
    "🔥": " fire ",
    "✈️": " airplane ",
    "✈": " airplane "
  };

  function decodeF32(tensorObj) {
    const bin = atob(tensorObj.b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) {
      bytes[i] = bin.charCodeAt(i);
    }
    return {
      shape: tensorObj.shape,
      data: new Float32Array(bytes.buffer)
    };
  }

  /**
   * Exact JS port of Python `clean_tweet()` preprocessing.
   */
  function cleanTweet(text) {
    let t = String(text ?? "").replace(/&amp;/g, " and ");
    for (const [em, rep] of Object.entries(EMOJI_MAP)) {
      t = t.split(em).join(rep);
    }
    t = t.replace(/@[A-Za-z0-9_]+/g, " user ");
    t = t.replace(/https?:\/\/\S+|www\.\S+/g, " url ");
    t = t.replace(/#(\w+)/g, (_, tag) => {
      const parts = tag.match(/[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\b)|\d+/g);
      return parts ? parts.join(" ") : tag;
    });
    t = t.toLowerCase().replace(/’/g, "'");
    t = t.replace(/\bcan't\b/g, "cannot");
    t = t.replace(/\bwon't\b/g, "will not");
    t = t.replace(/n't\b/g, " not");
    t = t.replace(/'re\b/g, " are");
    t = t.replace(/'ve\b/g, " have");
    t = t.replace(/'ll\b/g, " will");
    t = t.replace(/'d\b/g, " would");
    t = t.replace(/'m\b/g, " am");
    t = t.replace(/([!?])/g, " $1 ");
    t = t.replace(/[^a-z!? ]/g, " ");
    return t.replace(/\s+/g, " ").trim();
  }

  function sigmoid(x) {
    return x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x));
  }

  function softmax(logits) {
    let maxVal = -Infinity;
    for (let i = 0; i < logits.length; i++) {
      if (logits[i] > maxVal) maxVal = logits[i];
    }
    const exps = new Float64Array(logits.length);
    let sum = 0;
    for (let i = 0; i < logits.length; i++) {
      exps[i] = Math.exp(logits[i] - maxVal);
      sum += exps[i];
    }
    return Array.from(exps, (v) => (sum > 0 ? v / sum : 1 / logits.length));
  }

  function runSimpleRNN(embSeq, T, D, layer) {
    const units = layer.bias.shape[0];
    const kx = layer.kernel.data;
    const kh = layer.recurrent_kernel.data;
    const b = layer.bias.data;
    const out = new Float32Array(T * units);
    let hPrev = new Float32Array(units);

    for (let t = 0; t < T; t++) {
      const xOff = t * D;
      const hCurr = new Float32Array(units);
      for (let u = 0; u < units; u++) {
        let acc = b[u];
        for (let d = 0; d < D; d++) acc += embSeq[xOff + d] * kx[d * units + u];
        for (let p = 0; p < units; p++) acc += hPrev[p] * kh[p * units + u];
        const v = Math.tanh(acc);
        hCurr[u] = v;
        out[t * units + u] = v;
      }
      hPrev = hCurr;
    }
    return { seq: out, dim: units };
  }

  function runLSTM(embSeq, T, D, layer, reverse = false) {
    const units = layer.bias.shape[0] / 4;
    const u4 = units * 4;
    const kx = layer.kernel.data;
    const kh = layer.recurrent_kernel.data;
    const b = layer.bias.data;
    const out = new Float32Array(T * units);
    let hPrev = new Float32Array(units);
    let cPrev = new Float32Array(units);

    for (let step = 0; step < T; step++) {
      const t = reverse ? T - 1 - step : step;
      const xOff = t * D;
      const gates = new Float32Array(u4);
      for (let g = 0; g < u4; g++) gates[g] = b[g];

      for (let d = 0; d < D; d++) {
        const xv = embSeq[xOff + d];
        if (xv === 0) continue;
        const row = d * u4;
        for (let g = 0; g < u4; g++) gates[g] += xv * kx[row + g];
      }

      for (let p = 0; p < units; p++) {
        const hv = hPrev[p];
        if (hv === 0) continue;
        const row = p * u4;
        for (let g = 0; g < u4; g++) gates[g] += hv * kh[row + g];
      }

      const hCurr = new Float32Array(units);
      const cCurr = new Float32Array(units);
      for (let u = 0; u < units; u++) {
        const iGate = sigmoid(gates[u]);
        const fGate = sigmoid(gates[units + u]);
        const cCand = Math.tanh(gates[2 * units + u]);
        const oGate = sigmoid(gates[3 * units + u]);
        const cVal = fGate * cPrev[u] + iGate * cCand;
        const hVal = oGate * Math.tanh(cVal);
        cCurr[u] = cVal;
        hCurr[u] = hVal;
        out[t * units + u] = hVal;
      }
      hPrev = hCurr;
      cPrev = cCurr;
    }
    return { seq: out, dim: units };
  }

  function dualPool(seq, T, dim) {
    const pooled = new Float32Array(dim * 2);
    for (let d = 0; d < dim; d++) {
      let sum = 0;
      let maxVal = -Infinity;
      for (let t = 0; t < T; t++) {
        const v = seq[t * dim + d];
        sum += v;
        if (v > maxVal) maxVal = v;
      }
      pooled[d] = sum / T;
      pooled[dim + d] = maxVal;
    }
    return pooled;
  }

  function denseForward(x, layer, relu) {
    const [inDim, outDim] = layer.kernel.shape;
    const w = layer.kernel.data;
    const b = layer.bias.data;
    const out = new Float32Array(outDim);
    for (let o = 0; o < outDim; o++) {
      let acc = b[o];
      for (let i = 0; i < inDim; i++) acc += x[i] * w[i * outDim + o];
      out[o] = relu ? Math.max(0, acc) : acc;
    }
    return out;
  }

  class SentimentEngine {
    constructor(modelData) {
      this.cfg = modelData.config;
      this.winner = modelData.winner || "BiLSTM";
      this.vocab = modelData.vocab;
      this.sharedEmb = decodeF32(modelData.shared_embedding);
      this.models = {};

      for (const [name, m] of Object.entries(modelData.models)) {
        const parsed = {
          type: m.type,
          emb: m.uses_shared_embedding ? this.sharedEmb : decodeF32(m.embedding),
          dense1: { kernel: decodeF32(m.dense1.kernel), bias: decodeF32(m.dense1.bias) },
          dense2: { kernel: decodeF32(m.dense2.kernel), bias: decodeF32(m.dense2.bias) }
        };
        if (m.type === "SimpleRNN") {
          parsed.rnn = {
            kernel: decodeF32(m.rnn.kernel),
            recurrent_kernel: decodeF32(m.rnn.recurrent_kernel),
            bias: decodeF32(m.rnn.bias)
          };
        } else if (m.type === "LSTM") {
          parsed.lstm = {
            kernel: decodeF32(m.lstm.kernel),
            recurrent_kernel: decodeF32(m.lstm.recurrent_kernel),
            bias: decodeF32(m.lstm.bias)
          };
        } else if (m.type === "BiLSTM") {
          parsed.forward = {
            kernel: decodeF32(m.bilstm.forward.kernel),
            recurrent_kernel: decodeF32(m.bilstm.forward.recurrent_kernel),
            bias: decodeF32(m.bilstm.forward.bias)
          };
          parsed.backward = {
            kernel: decodeF32(m.bilstm.backward.kernel),
            recurrent_kernel: decodeF32(m.bilstm.backward.recurrent_kernel),
            bias: decodeF32(m.bilstm.backward.bias)
          };
        }
        this.models[name] = parsed;
      }
    }

    tokenize(rawText) {
      const cleaned = cleanTweet(rawText);
      const words = cleaned ? cleaned.split(" ") : [];
      const truncated = words.length > this.cfg.max_len;
      // Keras pad_sequences defaults to truncating='pre' & padding='pre'
      const activeWords = words.slice(-this.cfg.max_len);

      let unknown = 0;
      const mapped = activeWords.map((word) => {
        const rawId = this.vocab[word];
        const known = rawId !== undefined && rawId < this.cfg.max_words;
        const id = known ? rawId : this.cfg.unk_id;
        if (!known) unknown += 1;
        return { word, id, known };
      });

      const activeIds = mapped.map((m) => m.id);
      const paddedIds = new Array(this.cfg.max_len - activeIds.length).fill(0).concat(activeIds);

      return {
        cleaned,
        words: activeWords,
        mapped,
        truncated,
        unknown,
        tokenIds: paddedIds
      };
    }

    predictFromIds(tokenIds, archName = "BiLSTM") {
      const m = this.models[archName] || this.models[this.winner];
      const T = this.cfg.max_len;
      const D = m.emb.shape[1];
      const embSeq = new Float32Array(T * D);

      for (let t = 0; t < T; t++) {
        const id = tokenIds[t];
        const srcOff = id * D;
        const dstOff = t * D;
        for (let d = 0; d < D; d++) {
          embSeq[dstOff + d] = m.emb.data[srcOff + d];
        }
      }

      let seqOut, seqDim;
      if (m.type === "SimpleRNN") {
        const r = runSimpleRNN(embSeq, T, D, m.rnn);
        seqOut = r.seq;
        seqDim = r.dim;
      } else if (m.type === "LSTM") {
        const r = runLSTM(embSeq, T, D, m.lstm, false);
        seqOut = r.seq;
        seqDim = r.dim;
      } else {
        const fwd = runLSTM(embSeq, T, D, m.forward, false);
        const bwd = runLSTM(embSeq, T, D, m.backward, true);
        const u = fwd.dim;
        seqDim = u * 2;
        seqOut = new Float32Array(T * seqDim);
        for (let t = 0; t < T; t++) {
          for (let i = 0; i < u; i++) {
            seqOut[t * seqDim + i] = fwd.seq[t * u + i];
            seqOut[t * seqDim + u + i] = bwd.seq[t * u + i];
          }
        }
      }

      const pooled = dualPool(seqOut, T, seqDim);
      const h1 = denseForward(pooled, m.dense1, true);
      const logits = denseForward(h1, m.dense2, false);
      const probs = softmax(logits);

      let bestIdx = 0;
      for (let i = 1; i < probs.length; i++) {
        if (probs[i] > probs[bestIdx]) bestIdx = i;
      }

      return {
        label: this.cfg.classes[bestIdx],
        confidence: probs[bestIdx],
        probs,
        probabilities: {
          negative: probs[0],
          neutral: probs[1],
          positive: probs[2]
        }
      };
    }

    predict(rawText, archName = "BiLSTM") {
      const tok = this.tokenize(rawText);
      if (tok.mapped.length === 0) {
        return {
          ...tok,
          label: "neutral",
          confidence: 0,
          probs: [0, 0, 0],
          probabilities: { negative: 0, neutral: 0, positive: 0 }
        };
      }
      const res = this.predictFromIds(tok.tokenIds, archName);
      return { ...tok, ...res };
    }

    verifyParity(parityData) {
      let maxDiff = 0;
      const samples = parityData && Array.isArray(parityData.samples) ? parityData.samples : [];
      for (const sample of samples) {
        for (const arch of Object.keys(this.models)) {
          const jsRes = this.predictFromIds(sample.token_ids, arch);
          const pyProbs = sample.probs[arch];
          for (let i = 0; i < 3; i++) {
            const diff = Math.abs(jsRes.probs[i] - pyProbs[i]);
            if (diff > maxDiff) maxDiff = diff;
          }
        }
      }
      return {
        passed: maxDiff <= (parityData.tolerance || 1e-4),
        maxDiff,
        sampleCount: samples.length
      };
    }
  }

  global.SentimentEngine = SentimentEngine;
  global.cleanTweet = cleanTweet;
})(typeof window !== "undefined" ? window : globalThis);