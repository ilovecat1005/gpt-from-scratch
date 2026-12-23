// worker.js — 在背景執行緒跑推論，生成時畫面不卡住。
import { PoetryModel, parseWeights } from "./model.js";
import { buildPlan, generatePoem, validatePrompt } from "./generate.js";

let config = null;
let vocab = null;
let stoi = null;
const models = {};

async function loadModel(variant) {
  if (models[variant]) return models[variant];
  const file = variant === "best" ? "model/weights.bin" : `model/weights-${variant}.bin`;
  const response = await fetch(file);
  if (!response.ok) throw new Error(`權重載入失敗（${file}）`);
  const buffer = await response.arrayBuffer();
  models[variant] = new PoetryModel(config, parseWeights(config, buffer));
  return models[variant];
}

async function init() {
  config = await (await fetch("model/config.json")).json();
  vocab = await (await fetch("model/vocab.json")).json();
  stoi = new Map(vocab.map((ch, i) => [ch, i]));
  await loadModel("best");
  return { config, vocabSize: vocab.length };
}

self.onmessage = async (event) => {
  const { id, type, payload } = event.data;
  try {
    let result;
    if (type === "init") {
      result = await init();
    } else if (type === "generate") {
      const error = validatePrompt(payload.prompt, new Set(vocab), payload.mode);
      if (error) throw new Error(error);
      const model = await loadModel(payload.variant || "best");
      const plan = buildPlan(payload);
      result = { tokens: generatePoem(model, vocab, stoi, plan, payload) };
    } else if (type === "compare") {
      const error = validatePrompt(payload.prompt, new Set(vocab), payload.mode);
      if (error) throw new Error(error);
      const plan = buildPlan(payload);
      result = {};
      for (const variant of ["step0", "mid", "best"]) {
        const model = await loadModel(variant);
        result[variant] = generatePoem(model, vocab, stoi, plan, payload);
      }
    } else {
      throw new Error(`不認識的訊息 ${type}`);
    }
    self.postMessage({ id, ok: true, result });
  } catch (error) {
    self.postMessage({ id, ok: false, error: String(error.message || error) });
  }
};
