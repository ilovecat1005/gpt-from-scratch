// model.js — 純 JavaScript GPT 推論（含 KV cache），不使用任何 ML 套件。
// 數學與 Python 版 model.py 逐項對齊：pre-norm、因果注意力、GELU tanh 近似。
// tests/test_web.mjs 會把這裡的 logits 與 Python 版逐字比對。

function float16ToFloat32(bits) {
  const sign = (bits & 0x8000) >> 15;
  const exp = (bits & 0x7c00) >> 10;
  const frac = bits & 0x03ff;
  if (exp === 0) return (sign ? -1 : 1) * (frac / 1024) * Math.pow(2, -14);
  if (exp === 31) return frac ? NaN : (sign ? -Infinity : Infinity);
  return (sign ? -1 : 1) * (1 + frac / 1024) * Math.pow(2, exp - 15);
}

export function parseWeights(config, buffer) {
  const tensors = {};
  for (const spec of config.tensors) {
    const count = spec.shape.reduce((a, b) => a * b, 1);
    const out = new Float32Array(count);
    if (spec.dtype === "float16") {
      const view = new Uint16Array(buffer, spec.offset, count);
      for (let i = 0; i < count; i++) out[i] = float16ToFloat32(view[i]);
    } else if (spec.dtype === "float32") {
      out.set(new Float32Array(buffer, spec.offset, count));
    } else {
      throw new Error(`不支援的權重型別 ${spec.dtype}`);
    }
    tensors[spec.name] = { data: out, shape: spec.shape };
  }
  return tensors;
}

function linear(x, weight, bias) {
  const [rows, cols] = weight.shape;
  const out = new Float32Array(cols);
  for (let j = 0; j < cols; j++) out[j] = bias.data[j];
  for (let i = 0; i < rows; i++) {
    const xi = x[i];
    if (xi === 0) continue;
    const base = i * cols;
    for (let j = 0; j < cols; j++) out[j] += xi * weight.data[base + j];
  }
  return out;
}

function layerNorm(x, g, b) {
  const n = x.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;
  let variance = 0;
  for (let i = 0; i < n; i++) variance += (x[i] - mean) ** 2;
  variance /= n;
  const inv = 1 / Math.sqrt(variance + 1e-5);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = (x[i] - mean) * inv * g.data[i] + b.data[i];
  return out;
}

function gelu(x) {
  const c = Math.sqrt(2 / Math.PI);
  const out = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) {
    const v = x[i];
    out[i] = 0.5 * v * (1 + Math.tanh(c * (v + 0.044715 * v ** 3)));
  }
  return out;
}

export class PoetryModel {
  constructor(config, tensors) {
    this.config = config;
    this.t = tensors;
    this.reset();
  }

  reset() {
    this.pos = 0;
    this.cache = Array.from({ length: this.config.n_layer }, () => ({ k: [], v: [] }));
  }

  // 餵入一個 token，回傳下一個位置的 logits 與每層每 head 的注意力權重。
  step(tokenId) {
    const { n_embd, n_head, n_layer, block_size } = this.config;
    if (this.pos >= block_size) throw new Error("超過 block_size，請先 reset 或截斷上下文");
    const dh = n_embd / n_head;
    let x = new Float32Array(n_embd);
    const tok = this.t["tok_emb.weight"].data;
    const posEmb = this.t["pos_emb.weight"].data;
    for (let i = 0; i < n_embd; i++) {
      x[i] = tok[tokenId * n_embd + i] + posEmb[this.pos * n_embd + i];
    }
    const attentions = [];
    for (let layer = 0; layer < n_layer; layer++) {
      const p = `blocks.${layer}`;
      const h = layerNorm(x, this.t[`${p}.ln1.g`], this.t[`${p}.ln1.b`]);
      const qkv = linear(h, this.t[`${p}.attn.qkv.W`], this.t[`${p}.attn.qkv.b`]);
      // qkv 布局與 Python 版相同：reshape(3, n_head, dh)，q 在前、k 中、v 後
      const cache = this.cache[layer];
      cache.k.push(qkv.slice(n_embd, 2 * n_embd));
      cache.v.push(qkv.slice(2 * n_embd, 3 * n_embd));
      const attnOut = new Float32Array(n_embd);
      const layerAttn = [];
      for (let head = 0; head < n_head; head++) {
        const scores = new Float32Array(cache.k.length);
        for (let j = 0; j < cache.k.length; j++) {
          let dot = 0;
          for (let d = 0; d < dh; d++) {
            dot += qkv[head * dh + d] * cache.k[j][head * dh + d];
          }
          scores[j] = dot / Math.sqrt(dh);
        }
        const max = Math.max(...scores);
        let sum = 0;
        const weights = new Float32Array(scores.length);
        for (let j = 0; j < scores.length; j++) {
          weights[j] = Math.exp(scores[j] - max);
          sum += weights[j];
        }
        for (let j = 0; j < weights.length; j++) weights[j] /= sum;
        layerAttn.push(weights);
        for (let d = 0; d < dh; d++) {
          let acc = 0;
          for (let j = 0; j < cache.v.length; j++) {
            acc += weights[j] * cache.v[j][head * dh + d];
          }
          attnOut[head * dh + d] = acc;
        }
      }
      attentions.push(layerAttn);
      const proj = linear(attnOut, this.t[`${p}.attn.proj.W`], this.t[`${p}.attn.proj.b`]);
      for (let i = 0; i < n_embd; i++) x[i] += proj[i];
      const h2 = layerNorm(x, this.t[`${p}.ln2.g`], this.t[`${p}.ln2.b`]);
      const fc = gelu(linear(h2, this.t[`${p}.mlp.fc.W`], this.t[`${p}.mlp.fc.b`]));
      const mlpOut = linear(fc, this.t[`${p}.mlp.proj.W`], this.t[`${p}.mlp.proj.b`]);
      for (let i = 0; i < n_embd; i++) x[i] += mlpOut[i];
    }
    this.pos += 1;
    const final = layerNorm(x, this.t["ln_f.g"], this.t["ln_f.b"]);
    const logits = linear(final, this.t["head.W"], this.t["head.b"]);
    return { logits, attentions };
  }

  // 一次餵完整段，回傳每個位置的 logits（測試與重算用）。
  forwardAll(tokenIds) {
    this.reset();
    return tokenIds.map((id) => this.step(id).logits);
  }
}
