// generate.js — 生成邏輯：格式由程式控制（句長、標點、藏頭字），
// 模型只負責在每個位置給出下一個字的機率分布。畫面上有明說這一點。

export function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const PUNCTUATION = new Set([..."，。、；：？！「」『』《》〈〉…—·﹐﹑﹒﹔﹕﹖﹗ \n\t"]);

export function isPunctuation(ch) {
  return PUNCTUATION.has(ch);
}

// 依模式排出版面：每個位置是「給定字」「標點」或「模型生成」。
export function buildPlan({ mode, prompt, lineLength }) {
  const chars = [...prompt];
  const positions = [];
  if (mode === "acrostic") {
    chars.forEach((head, line) => {
      positions.push({ kind: "given", char: head, line });
      for (let i = 1; i < lineLength; i++) positions.push({ kind: "generate", line });
      positions.push({ kind: "punctuation", char: line % 2 === 0 ? "，" : "。", line });
    });
  } else {
    const lines = 4;
    let placed = 0;
    for (let line = 0; line < lines; line++) {
      for (let i = 0; i < lineLength; i++) {
        if (placed < chars.length) positions.push({ kind: "given", char: chars[placed++], line });
        else positions.push({ kind: "generate", line });
      }
      positions.push({ kind: "punctuation", char: line % 2 === 0 ? "，" : "。", line });
    }
    // 開頭比一首詩還長時，多的字照樣顯示在最後（不默默丟掉）
    while (placed < chars.length) positions.push({ kind: "given", char: chars[placed++], line: lines });
  }
  if (positions.length && positions[positions.length - 1].kind === "punctuation") {
    positions[positions.length - 1].char = "。";
  }
  return positions;
}

export function distribution(logits, vocab, temperature, { maskPunctuation = true } = {}) {
  const scaled = new Float32Array(logits.length);
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    scaled[i] = maskPunctuation && isPunctuation(vocab[i]) ? -Infinity : logits[i] / temperature;
    if (scaled[i] > max) max = scaled[i];
  }
  let sum = 0;
  const probs = new Float32Array(logits.length);
  for (let i = 0; i < logits.length; i++) {
    probs[i] = scaled[i] === -Infinity ? 0 : Math.exp(scaled[i] - max);
    sum += probs[i];
  }
  for (let i = 0; i < probs.length; i++) probs[i] /= sum;
  return probs;
}

export function topCandidates(probs, vocab, count = 8) {
  return [...probs.keys()]
    .sort((a, b) => probs[b] - probs[a])
    .slice(0, count)
    .map((id) => ({ id, char: vocab[id], prob: probs[id] }));
}

function sampleId(probs, rng) {
  let r = rng();
  for (let i = 0; i < probs.length; i++) {
    r -= probs[i];
    if (r <= 0) return i;
  }
  return probs.length - 1;
}

// 用模型依計畫生成。prefixIds 是改選後保留的前段（逐字元 id），
// 之後的位置重新生成；同輸入、同種子、同改選結果一致。
export function generatePoem(model, vocab, stoi, plan, { temperature = 0.8, seed = 1, prefixIds = null } = {}) {
  const rng = mulberry32(seed);
  model.reset();
  const tokens = [];
  let pendingLogits = null;
  for (let index = 0; index < plan.length; index++) {
    const position = plan[index];
    let id;
    let candidates = null;
    if (pendingLogits) {
      const probs = distribution(pendingLogits, vocab, temperature);
      candidates = topCandidates(probs, vocab);
      if (position.kind === "generate" && !(prefixIds && index < prefixIds.length)) {
        id = sampleId(probs, rng);
      }
    }
    if (id === undefined) {
      if (prefixIds && index < prefixIds.length) id = prefixIds[index];
      else id = stoi.get(position.char);
    }
    if (id === undefined) throw new Error(`字彙表裡沒有「${position.char}」`);
    const { logits, attentions } = model.step(id);
    pendingLogits = logits;
    tokens.push({
      id,
      char: vocab[id],
      kind: prefixIds && index < prefixIds.length && position.kind === "generate" ? "chosen" : position.kind,
      line: position.line,
      candidates,
      attentions: attentions.map((layer) => layer.map((head) => [...head])),
    });
  }
  return tokens;
}

export function validatePrompt(prompt, vocabSet, mode) {
  const chars = [...prompt.trim()];
  if (mode === "acrostic" && ![4, 8].includes(chars.length)) {
    return "藏頭詩請輸入 4 個字或 8 個字，每個字作一句的開頭。";
  }
  if (mode === "continue" && (chars.length < 1 || chars.length > 10)) {
    return "接著寫請輸入 1 到 10 個字的開頭。";
  }
  const missing = chars.filter((ch) => !vocabSet.has(ch));
  if (missing.length) {
    return `字彙表裡沒有這些字：${[...new Set(missing)].join("、")}。模型沒學過它們，換個字試試。`;
  }
  const punct = chars.filter((ch) => isPunctuation(ch));
  if (punct.length) return "開頭請不要放標點，標點位置由程式排。";
  return null;
}
