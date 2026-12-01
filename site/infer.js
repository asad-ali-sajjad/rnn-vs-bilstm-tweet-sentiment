/**
 * infer.js — Pure-JavaScript BiLSTM inference engine for rnn-vs-bilstm-tweet-sentiment
 * Zero external dependencies. Matches Python preprocessing, Keras Embedding(mask_zero=True),
 * Bidirectional LSTM (forward + backward), and Dense Softmax classification.
 */
(function (global) {
  "use strict";

  const DEFAULT_LABELS = ["negative", "neutral", "positive"];
  const DEFAULT_MAXLEN = 40;
  const DEFAULT_UNK_ID = 1;

  const EMOJI_MAP = {
    "😀": "emopos",
    "😂": "emolaugh",
    "😍": "emopos",
    "😊": "emopos",
    "👍": "emopos",
    "🔥": "emofire",
    "😭": "emocry",
    "😢": "emoneg",
    "😡": "emoneg",
    "👎": "emoneg",
    "💔": "emoneg",
  };

  /**
   * Exact JS port of Python `clean(t)` from the training notebook.
   */
  function cleanTweet(text, emojiMap = EMOJI_MAP) {
    let t = String(text ?? "")
      .toLowerCase()
      .replace(/&amp;/g, " and ");

    for (const [emoji, token] of Object.entries(emojiMap)) {
      t = t.split(emoji).join(` ${token} `);
    }

    t = t.replace(/https?:\/\/\S+|www\.\S+/g, " ");
    t = t.replace(/@[a-z0-9_]+/g, " ");
    t = t.replace(/[’']/g, "");
    t = t.replace(/[^a-z0-9!?]+/g, " ");
    t = t.replace(/([a-z!?])\1{2,}/g, "$1$1");
    t = t.replace(/([!?])/g, " $1 ");

    const trimmed = t.trim();
    return trimmed ? trimmed.split(/\s+/) : [];
  }

  function sigmoid(x) {
    if (x >= 0) {
      const z = Math.exp(-x);
      return 1 / (1 + z);
    }
    const z = Math.exp(x);
    return z / (1 + z);
  }

  function softmax(logits) {
    let maxVal = -Infinity;
    for (let i = 0; i < logits.length; i++) {
      if (logits[i] > maxVal) maxVal = logits[i];
    }
    const exps = new Float64Array(logits.length);
    let sum = 0;
    for (let i = 0; i < logits.length; i++) {
      const e = Math.exp(logits[i] - maxVal);
      exps[i] = e;
      sum += e;
    }
    const probs = new Array(logits.length);
    for (let i = 0; i < logits.length; i++) {
      probs[i] = sum > 0 ? exps[i] / sum : 1 / logits.length;
    }
    return probs;
  }

  function transpose2D(mat) {
    const rows = mat.length;
    const cols = mat[0].length;
    const out = new Array(cols);
    for (let c = 0; c < cols; c++) {
      const row = new Float64Array(rows);
      for (let r = 0; r < rows; r++) {
        row[r] = mat[r][c];
      }
      out[c] = row;
    }
    return out;
  }

  function normalizeBias(rawBias, expectedLen) {
    if (!Array.isArray(rawBias)) {
      throw new Error("LSTM bias vector is missing or invalid in model.json.");
    }
    // Handle PyTorch-style concatenated [bias_ih, bias_hh] of length 8*H if present
    if (rawBias.length === expectedLen * 2) {
      const merged = new Float64Array(expectedLen);
      for (let i = 0; i < expectedLen; i++) {
        merged[i] = rawBias[i] + rawBias[i + expectedLen];
      }
      return merged;
    }
    return Float64Array.from(rawBias);
  }

  function normalizeLSTM(layerObj, embDim) {
    if (!layerObj || typeof layerObj !== "object") {
      throw new Error("Missing LSTM weights (forward/backward) in model.json.");
    }

    let W = layerObj.kernel || layerObj.W || layerObj.W_i || layerObj.Wi || layerObj[0];
    let U = layerObj.recurrent_kernel || layerObj.U || layerObj.W_h || layerObj.Wh || layerObj[1];
    const bRaw = layerObj.bias || layerObj.b || layerObj[2];

    if (!Array.isArray(W) || !Array.isArray(U)) {
      throw new Error("Invalid LSTM kernel/recurrent_kernel matrices in model.json.");
    }

    // Ensure W has shape [embDim, 4 * units]
    if (W.length !== embDim && W[0] && W[0].length === embDim) {
      W = transpose2D(W);
    }

    const fourH = W[0].length;
    const units = fourH >> 2;
    if (units * 4 !== fourH) {
      throw new Error(`Unexpected LSTM gate dimension ${fourH}; expected multiple of 4.`);
    }

    // Ensure U has shape [units, 4 * units]
    if (U.length !== units && U[0] && U[0].length === units) {
      U = transpose2D(U);
    }

    const b = normalizeBias(bRaw, fourH);

    // Flatten W and U to contiguous Float64Arrays for fast inner loops
    const wFlat = new Float64Array(embDim * fourH);
    for (let d = 0; d < embDim; d++) {
      const row = W[d];
      const offset = d * fourH;
      for (let g = 0; g < fourH; g++) {
        wFlat[offset + g] = row[g];
      }
    }

    const uFlat = new Float64Array(units * fourH);
    for (let u = 0; u < units; u++) {
      const row = U[u];
      const offset = u * fourH;
      for (let g = 0; g < fourH; g++) {
        uFlat[offset + g] = row[g];
      }
    }

    return { units, fourH, embDim, wFlat, uFlat, b };
  }

  function normalizeDense(denseObj, inDim, numClasses) {
    if (!denseObj || typeof denseObj !== "object") {
      throw new Error("Missing Dense output layer weights in model.json.");
    }

    let W = denseObj.kernel || denseObj.W || denseObj.weights || denseObj[0];
    const bRaw = denseObj.bias || denseObj.b || denseObj[1];

    if (!Array.isArray(W) || !Array.isArray(bRaw)) {
      throw new Error("Invalid Dense kernel/bias in model.json.");
    }

    // Ensure W has shape [inDim, numClasses]
    if (W.length !== inDim && W[0] && W[0].length === inDim) {
      W = transpose2D(W);
    }

    return {
      W: W.map((row) => Float64Array.from(row)),
      b: Float64Array.from(bRaw.slice(0, numClasses)),
    };
  }

  /**
   * Runs a Keras-compatible LSTM pass over `seqEmbeddings` (array of Float64Array[embDim]).
   * Keras LSTM gate order: [input (i), forget (f), cell (c), output (o)].
   */
  function runLSTM(seqEmbeddings, lstm, goBackwards) {
    const { units, fourH, embDim, wFlat, uFlat, b } = lstm;
    const h = new Float64Array(units);
    const c = new Float64Array(units);
    const gates = new Float64Array(fourH);

    const len = seqEmbeddings.length;
    const start = goBackwards ? len - 1 : 0;
    const end = goBackwards ? -1 : len;
    const step = goBackwards ? -1 : 1;

    for (let t = start; t !== end; t += step) {
      const x = seqEmbeddings[t];

      // Initialize gates with bias
      for (let g = 0; g < fourH; g++) {
        gates[g] = b[g];
      }

      // Accumulate x * W
      for (let d = 0; d < embDim; d++) {
        const xd = x[d];
        if (xd === 0) continue;
        const wOffset = d * fourH;
        for (let g = 0; g < fourH; g++) {
          gates[g] += xd * wFlat[wOffset + g];
        }
      }

      // Accumulate h_{t-1} * U
      for (let j = 0; j < units; j++) {
        const hj = h[j];
        if (hj === 0) continue;
        const uOffset = j * fourH;
        for (let g = 0; g < fourH; g++) {
          gates[g] += hj * uFlat[uOffset + g];
        }
      }

      // Update cell and hidden state
      const fOffset = units;
      const cOffset = units * 2;
      const oOffset = units * 3;

      for (let j = 0; j < units; j++) {
        const iGate = sigmoid(gates[j]);
        const fGate = sigmoid(gates[fOffset + j]);
        const cCand = Math.tanh(gates[cOffset + j]);
        const oGate = sigmoid(gates[oOffset + j]);

        const cNext = fGate * c[j] + iGate * cCand;
        c[j] = cNext;
        h[j] = oGate * Math.tanh(cNext);
      }
    }

    return h;
  }

  function extractWeights(model) {
    const rawVocab = model.vocab || model.stoi || model.word_index || model.vocabulary;
    if (!rawVocab || typeof rawVocab !== "object") {
      throw new Error(
        `Vocabulary not found in model.json (keys: ${Object.keys(model).join(", ")}).`
      );
    }

    // Support both Array vocabularies (['<pad>', '<unk>', 'to', ...]) and Object maps ({ word: id })
    const vocab = Object.create(null);
    if (Array.isArray(rawVocab)) {
      for (let i = 0; i < rawVocab.length; i++) {
        vocab[String(rawVocab[i])] = i;
      }
    } else {
      for (const [word, id] of Object.entries(rawVocab)) {
        vocab[word] = Number(id);
      }
    }

    const emojiMap =
      model.emoji && typeof model.emoji === "object" && !Array.isArray(model.emoji)
        ? model.emoji
        : EMOJI_MAP;

    let embRaw =
      model.embedding ||
      model.emb ||
      model.E ||
      (model.weights && !Array.isArray(model.weights) && (model.weights.embedding || model.weights.emb));

    let fwdRaw =
      model.forward ||
      model.fwd ||
      model.lstm_fwd ||
      model.forward_lstm ||
      (model.bilstm && (model.bilstm.forward || model.bilstm.fwd)) ||
      (model.weights && !Array.isArray(model.weights) && (model.weights.forward || model.weights.fwd));

    let bwdRaw =
      model.backward ||
      model.bwd ||
      model.lstm_bwd ||
      model.backward_lstm ||
      (model.bilstm && (model.bilstm.backward || model.bilstm.bwd)) ||
      (model.weights && !Array.isArray(model.weights) && (model.weights.backward || model.weights.bwd));

    let denseRaw =
      model.dense ||
      model.fc ||
      model.classifier ||
      model.output ||
      (model.weights && !Array.isArray(model.weights) && (model.weights.dense || model.weights.fc));

    // Support flat top-level keys (fwd_kernel / fwd_W, etc.)
    if (!fwdRaw && (model.fwd_kernel || model.fwd_W)) {
      fwdRaw = {
        kernel: model.fwd_kernel || model.fwd_W,
        recurrent_kernel: model.fwd_recurrent_kernel || model.fwd_U,
        bias: model.fwd_bias || model.fwd_b,
      };
    }
    if (!bwdRaw && (model.bwd_kernel || model.bwd_W)) {
      bwdRaw = {
        kernel: model.bwd_kernel || model.bwd_W,
        recurrent_kernel: model.bwd_recurrent_kernel || model.bwd_U,
        bias: model.bwd_bias || model.bwd_b,
      };
    }
    if (!denseRaw && (model.dense_kernel || model.dense_W)) {
      denseRaw = {
        kernel: model.dense_kernel || model.dense_W,
        bias: model.dense_bias || model.dense_b,
      };
    }

    // Support raw Keras model.get_weights() list of 9 tensors
    if (Array.isArray(model.weights) && model.weights.length >= 9) {
      embRaw = model.weights[0];
      fwdRaw = { kernel: model.weights[1], recurrent_kernel: model.weights[2], bias: model.weights[3] };
      bwdRaw = { kernel: model.weights[4], recurrent_kernel: model.weights[5], bias: model.weights[6] };
      denseRaw = { kernel: model.weights[7], bias: model.weights[8] };
    }

    if (!Array.isArray(embRaw) || !embRaw.length) {
      throw new Error(
        `Embedding matrix not found in model.json (keys: ${Object.keys(model).join(", ")}).`
      );
    }

    const embDim = embRaw[0].length;
    const embedding = embRaw.map((row) => Float64Array.from(row));
    const forward = normalizeLSTM(fwdRaw, embDim);
    const backward = normalizeLSTM(bwdRaw, embDim);
    const labels =
      Array.isArray(model.labels) && model.labels.length === 3
        ? model.labels
        : DEFAULT_LABELS;
    const dense = normalizeDense(denseRaw, forward.units + backward.units, labels.length);

    return {
      vocab,
      emojiMap,
      embedding,
      forward,
      backward,
      dense,
      labels,
      maxlen: Number.isFinite(model.maxlen) ? model.maxlen : DEFAULT_MAXLEN,
      unkId: Number.isFinite(model.unk_id) ? model.unk_id : DEFAULT_UNK_ID,
    };
  }

  /**
   * Factory expected by index.html: const predict = createModel(model);
   */
  function createModel(model) {
    if (!model || typeof model !== "object") {
      throw new Error("createModel requires a parsed model.json object.");
    }

    const { vocab, emojiMap, embedding, forward, backward, dense, labels, maxlen, unkId } =
      extractWeights(model);
    const vocabSize = embedding.length;

    return function predict(text) {
      const cleaned = cleanTweet(text, emojiMap);
      const truncated = cleaned.length > maxlen;
      const sliced = cleaned.slice(0, maxlen);

      if (sliced.length === 0) {
        return {
          probs: [0, 0, 0],
          tokens: 0,
          mapped: [],
          truncated: false,
          unknown: 0,
        };
      }

      let unknown = 0;
      const mapped = new Array(sliced.length);
      const seqEmbeddings = new Array(sliced.length);

      for (let i = 0; i < sliced.length; i++) {
        const word = sliced[i];
        const known = word in vocab;
        const id = known ? vocab[word] : unkId;
        if (!known) unknown += 1;

        mapped[i] = { word, id, known };
        const safeId = id >= 0 && id < vocabSize ? id : unkId;
        seqEmbeddings[i] = embedding[safeId];
      }

      // Keras Embedding(mask_zero=True) skips trailing pad tokens in both directions
      const hFwd = runLSTM(seqEmbeddings, forward, false);
      const hBwd = runLSTM(seqEmbeddings, backward, true);

      // Concatenate [hFwd, hBwd] -> Dense(3) -> Softmax
      const numClasses = labels.length;
      const logits = new Float64Array(numClasses);
      for (let c = 0; c < numClasses; c++) {
        logits[c] = dense.b[c];
      }

      const fwdUnits = hFwd.length;
      for (let j = 0; j < fwdUnits; j++) {
        const v = hFwd[j];
        const wRow = dense.W[j];
        for (let c = 0; c < numClasses; c++) {
          logits[c] += v * wRow[c];
        }
      }

      const bwdUnits = hBwd.length;
      for (let j = 0; j < bwdUnits; j++) {
        const v = hBwd[j];
        const wRow = dense.W[fwdUnits + j];
        for (let c = 0; c < numClasses; c++) {
          logits[c] += v * wRow[c];
        }
      }

      const probs = softmax(logits);

      return {
        probs,
        tokens: mapped.length,
        mapped,
        truncated,
        unknown,
      };
    };
  }

  global.createModel = createModel;
  global.cleanTweet = cleanTweet;
})(typeof window !== "undefined" ? window : globalThis);