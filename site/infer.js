const sigmoid = v => 1 / (1 + Math.exp(-v));

function clean(text, emoji) {
  let t = String(text).toLowerCase().replace(/&amp;/g, " and ");
  for (const [e, w] of Object.entries(emoji)) t = t.split(e).join(" " + w + " ");
  return t
    .replace(/https?:\/\/\S+|www\.\S+/g, " ")
    .replace(/@[a-z0-9_]+/g, " ")
    .replace(/[’']/g, "")
    .replace(/[^a-z0-9!?]+/g, " ")
    .replace(/([a-z!?])\1{2,}/g, "$1$1")
    .replace(/([!?])/g, " $1 ")
    .split(/\s+/).filter(Boolean);
}

// Keras weight order: input gate, forget gate, candidate, output gate
function runLSTM(xs, p) {
  const n = p.b.length / 4;
  let h = new Array(n).fill(0), c = new Array(n).fill(0);
  for (const x of xs) {
    const z = p.b.slice();
    x.forEach((v, i) => { for (let j = 0; j < 4 * n; j++) z[j] += v * p.W[i][j]; });
    h.forEach((v, i) => { for (let j = 0; j < 4 * n; j++) z[j] += v * p.U[i][j]; });
    const nextH = [], nextC = [];
    for (let k = 0; k < n; k++) {
      const input = sigmoid(z[k]), forget = sigmoid(z[n + k]);
      const cand = Math.tanh(z[2 * n + k]), output = sigmoid(z[3 * n + k]);
      nextC[k] = forget * c[k] + input * cand;
      nextH[k] = output * Math.tanh(nextC[k]);
    }
    h = nextH; c = nextC;
  }
  return h;
}

function createModel(m) {
  const stoi = new Map(m.vocab.map((w, i) => [w, i]));
  return function predict(text) {
    const tokens = clean(text, m.emoji).slice(0, m.maxlen);
    const mapped = tokens.map(w => ({
      word: w,
      id: stoi.has(w) ? stoi.get(w) : 1,
      known: stoi.has(w)
    }));
    let ids = mapped.map(t => t.id);
    const unknown = mapped.filter(t => !t.known).length;
    if (!ids.length) ids = [1];

    const xs = ids.map(i => m.emb[i]);
    const features = runLSTM(xs, m.fwd).concat(runLSTM(xs.slice().reverse(), m.bwd));
    const logits = m.dense.b.map((b, k) =>
      features.reduce((s, v, i) => s + v * m.dense.W[i][k], b)
    );
    const max = Math.max(...logits);
    const exp = logits.map(v => Math.exp(v - max));
    const sum = exp.reduce((a, b) => a + b, 0);

    return {
      probs: exp.map(v => v / sum),
      tokens: tokens.length,
      unknown,
      mapped
    };
  };
}