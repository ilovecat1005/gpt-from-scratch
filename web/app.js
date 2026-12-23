// app.js — 畫面邏輯。推論在 worker.js 裡跑，這裡只負責互動與呈現。

const $ = (id) => document.getElementById(id);
const worker = new Worker("worker.js", { type: "module" });
let nextId = 1;
const pending = new Map();
worker.onmessage = (event) => {
  const { id, ok, result, error } = event.data;
  const entry = pending.get(id);
  pending.delete(id);
  if (!entry) return;
  if (ok) entry.resolve(result);
  else entry.reject(new Error(error));
};
function callWorker(type, payload) {
  return new Promise((resolve, reject) => {
    const id = nextId++;
    pending.set(id, { resolve, reject });
    worker.postMessage({ id, type, payload });
  });
}

const state = {
  mode: "continue",
  lineLength: 5,
  tokens: [],
  selected: -1,
  config: null,
};

function settings() {
  return {
    mode: state.mode,
    prompt: $("prompt").value.trim(),
    lineLength: state.lineLength,
    temperature: Number($("temperature").value),
    seed: Number($("seed").value) || 0,
  };
}

function poemText(tokens) {
  const lines = [];
  for (const token of tokens) {
    lines[token.line] = (lines[token.line] || "") + token.char;
  }
  return lines.filter(Boolean).join("\n");
}

function renderPoem() {
  const poem = $("poem");
  poem.textContent = "";
  const lines = new Map();
  state.tokens.forEach((token, index) => {
    if (!lines.has(token.line)) {
      const line = document.createElement("span");
      line.className = "line";
      lines.set(token.line, line);
      poem.append(line);
    }
    const button = document.createElement("button");
    button.type = "button";
    button.className = `token ${token.kind}`;
    button.textContent = token.char;
    button.dataset.index = index;
    button.setAttribute("aria-label", `第 ${index + 1} 個字「${token.char}」，查看候選與注意力`);
    if (index === state.selected) button.classList.add("selected");
    button.addEventListener("click", () => selectToken(index));
    lines.get(token.line).append(button);
  });
  applyAttentionShading();
}

function applyAttentionShading() {
  const buttons = $("poem").querySelectorAll(".token");
  buttons.forEach((button) => { button.style.background = ""; });
  if (state.selected < 0) return;
  const token = state.tokens[state.selected];
  const layer = Number($("attn-layer").value || 0);
  const head = Number($("attn-head").value || 0);
  const weights = token.attentions?.[layer]?.[head];
  if (!weights) return;
  const max = Math.max(...weights, 0.0001);
  weights.forEach((weight, index) => {
    const button = buttons[index];
    if (button) {
      button.style.background = `rgba(154, 59, 38, ${(0.55 * weight / max).toFixed(3)})`;
    }
  });
}

function selectToken(index) {
  state.selected = index;
  const token = state.tokens[index];
  renderPoem();
  const detail = $("detail");
  detail.hidden = false;
  $("detail-title").textContent = `「${token.char}」是怎麼選出來的`;
  const note = $("detail-note");
  const box = $("candidates");
  box.textContent = "";
  if (!token.candidates) {
    note.textContent = "這是第一個字，前面沒有上下文，模型沒有參與選擇。";
    return;
  }
  if (token.kind === "given") note.textContent = "這是你給的字。下面是模型在這個位置原本的候選分布。";
  else if (token.kind === "punctuation") note.textContent = "標點位置由程式排定。下面是模型在這個位置原本想填的字。";
  else if (token.kind === "chosen") note.textContent = "這是你改選的字。下面是模型當時的候選分布，點任一候選可從那裡重新生成。";
  else note.textContent = "下面是模型當時機率最高的八個候選。點任一候選，會保留前面的字、從那裡重新生成。";
  for (const candidate of token.candidates) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "candidate";
    const char = document.createElement("span");
    char.textContent = candidate.char;
    const bar = document.createElement("span");
    bar.className = "bar";
    const fill = document.createElement("i");
    fill.style.width = `${Math.max(1, candidate.prob * 100)}%`;
    bar.append(fill);
    const pct = document.createElement("span");
    pct.textContent = candidate.prob < 0.001
      ? `${(candidate.prob * 100).toFixed(2)}%`
      : `${(candidate.prob * 100).toFixed(1)}%`;
    button.append(char, bar, pct);
    button.addEventListener("click", () => regenerateFrom(index, candidate.id));
    box.append(button);
  }
}

async function generate(prefixIds = null) {
  $("error").textContent = "";
  $("status").textContent = "生成中";
  try {
    const payload = settings();
    if (prefixIds) payload.prefixIds = prefixIds;
    const { tokens } = await callWorker("generate", payload);
    state.tokens = tokens;
    state.selected = -1;
    $("detail").hidden = true;
    renderPoem();
    $("status").textContent = `生成完成：${poemText(tokens).replaceAll("\n", "，")}`;
  } catch (error) {
    $("error").textContent = error.message;
    $("status").textContent = error.message;
  }
}

function regenerateFrom(index, candidateId) {
  const prefixIds = state.tokens.slice(0, index).map((t) => t.id);
  prefixIds.push(candidateId);
  generate(prefixIds);
}

function setMode(mode) {
  state.mode = mode;
  $("mode-continue").setAttribute("aria-pressed", String(mode === "continue"));
  $("mode-acrostic").setAttribute("aria-pressed", String(mode === "acrostic"));
  $("prompt-label").textContent = mode === "acrostic"
    ? "藏頭字（4 個或 8 個，每字作一句開頭）"
    : "開頭（1 到 10 個字）";
  if (mode === "acrostic" && ![4, 8].includes([...$("prompt").value.trim()].length)) {
    $("prompt").value = "春夏秋冬";
  }
}

function setLineLength(length) {
  state.lineLength = length;
  $("len-5").setAttribute("aria-pressed", String(length === 5));
  $("len-7").setAttribute("aria-pressed", String(length === 7));
}

$("mode-continue").addEventListener("click", () => setMode("continue"));
$("mode-acrostic").addEventListener("click", () => setMode("acrostic"));
$("len-5").addEventListener("click", () => setLineLength(5));
$("len-7").addEventListener("click", () => setLineLength(7));
$("temperature").addEventListener("input", (event) => {
  $("temperature-value").textContent = Number(event.target.value).toFixed(2).replace(/0$/, "");
});
$("generate").addEventListener("click", () => generate());
$("featured").addEventListener("click", () => {
  setMode("acrostic");
  setLineLength(5);
  $("prompt").value = "山水花月";
  $("temperature").value = "0.7";
  $("temperature-value").textContent = "0.7";
  $("seed").value = "9";
  generate();
});
$("prompt").addEventListener("keydown", (event) => {
  if (event.key === "Enter") generate();
});
$("copy").addEventListener("click", async () => {
  if (!state.tokens.length) return;
  await navigator.clipboard.writeText(poemText(state.tokens));
  $("status").textContent = "已複製這首詩";
});
$("attn-layer").addEventListener("change", applyAttentionShading);
$("attn-head").addEventListener("change", applyAttentionShading);
$("theme").addEventListener("click", () => {
  const root = document.documentElement;
  const dark = root.dataset.theme === "dark"
    || (!root.dataset.theme && matchMedia("(prefers-color-scheme: dark)").matches);
  root.dataset.theme = dark ? "light" : "dark";
  $("theme").textContent = dark ? "深色" : "淺色";
  $("theme").setAttribute("aria-pressed", String(!dark));
});

$("compare").addEventListener("click", async () => {
  $("error").textContent = "";
  try {
    const result = await callWorker("compare", settings());
    const meta = state.config.meta || {};
    const snapshots = state.config.snapshots || {};
    const labels = {
      step0: `第 0 步（還沒訓練）`,
      mid: `中段（第 ${snapshots.mid?.step ?? "?"} 步）`,
      best: `最佳（第 ${meta.best_step ?? "?"} 步，驗證 loss ${meta.best_val_loss ?? "?"}）`,
    };
    const box = $("compare-results");
    box.textContent = "";
    for (const variant of ["step0", "mid", "best"]) {
      const article = document.createElement("article");
      const heading = document.createElement("h3");
      heading.textContent = labels[variant];
      const pre = document.createElement("pre");
      pre.textContent = poemText(result[variant]);
      article.append(heading, pre);
      box.append(article);
    }
  } catch (error) {
    $("error").textContent = error.message;
  }
});

(async () => {
  try {
    const { config, vocabSize } = await callWorker("init", {});
    state.config = config;
    const meta = config.meta || {};
    $("model-info").textContent =
      `模型 ${config.n_layer} 層、${config.n_embd} 維、字彙 ${vocabSize} 字；`
      + `最佳驗證 loss ${meta.best_val_loss ?? "未知"}（第 ${meta.best_step ?? "?"} 步）。`
      + `對照：bigram 驗證 loss 6.3895。`;
    $("about").textContent =
      `這個模型在瀏覽器裡即時運算，權重以 float16 載入。訓練與驗證以整首詩切分，`
      + `驗證 loss 是沒看過的詩上的數字，不是訓練 loss。`;
    for (let i = 0; i < config.n_layer; i++) {
      $("attn-layer").append(new Option(`第 ${i + 1} 層`, i));
    }
    for (let i = 0; i < config.n_head; i++) {
      $("attn-head").append(new Option(`Head ${i + 1}`, i));
    }
    await generate();
  } catch (error) {
    $("error").textContent = `模型載入失敗：${error.message}`;
  }
})();
