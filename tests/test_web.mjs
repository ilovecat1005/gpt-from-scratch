// test_web.mjs — 瀏覽器推論的正確性：與 Python 版 logits 比對、KV cache 一致性、
// 藏頭詩格式、生成速度。執行：node --test tests/test_web.mjs
import { test } from "node:test";
import assert from "node:assert";
import { readFileSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { PoetryModel, parseWeights } from "../web/model.js";
import { buildPlan, generatePoem, mulberry32 } from "../web/generate.js";

const config = JSON.parse(readFileSync(new URL("../web/model/config.json", import.meta.url)));
const vocab = JSON.parse(readFileSync(new URL("../web/model/vocab.json", import.meta.url)));
const stoi = new Map(vocab.map((ch, i) => [ch, i]));
const weights = readFileSync(new URL("../web/model/weights.bin", import.meta.url));
const buffer = weights.buffer.slice(weights.byteOffset, weights.byteOffset + weights.byteLength);

function freshModel() {
  return new PoetryModel(config, parseWeights(config, buffer));
}

const PROMPTS = [
  "春", "春風", "明月光", "白日依山盡", "秦川雄帝宅", "江", "江山", "秋風起",
  "花開", "月落烏啼", "山重水複", "海內存知己", "天涯", "故人", "西辭黃鶴樓",
  "煙花三月", "孤帆遠影", "碧空盡", "唯見長江", "天際流",
];

test("JS logits 與 Python 版一致（20 段固定輸入）", () => {
  const inputs = PROMPTS.map((s) => [...s].map((ch) => stoi.get(ch)));
  const model = freshModel();
  const jsLogits = inputs.map((ids) => [...model.forwardAll(ids).at(-1)]);
  const python = spawnSync("python3", ["tests/reference_logits.py"], {
    input: JSON.stringify({ inputs }),
    encoding: "utf-8",
    maxBuffer: 64 * 1024 * 1024,
  });
  assert.strictEqual(python.status, 0, python.stderr);
  const { logits: pyLogits } = JSON.parse(python.stdout);
  let maxDiff = 0;
  for (let i = 0; i < inputs.length; i++) {
    for (let j = 0; j < jsLogits[i].length; j++) {
      maxDiff = Math.max(maxDiff, Math.abs(jsLogits[i][j] - pyLogits[i][j]));
    }
  }
  console.log(`JS vs Python logits 最大誤差 ${maxDiff.toExponential(2)}`);
  assert.ok(maxDiff < 0.001, `最大誤差 ${maxDiff} 超過 0.001`);
});

test("KV cache 與不用 cache 結果相同", () => {
  const ids = [..."白日依山盡黃河入海流"].map((ch) => stoi.get(ch));
  const model = freshModel();
  const cached = model.forwardAll(ids).at(-1);
  let uncached = null;
  for (let end = 1; end <= ids.length; end++) {
    uncached = freshModel().forwardAll(ids.slice(0, end)).at(-1);
  }
  let maxDiff = 0;
  for (let j = 0; j < cached.length; j++) {
    maxDiff = Math.max(maxDiff, Math.abs(cached[j] - uncached[j]));
  }
  assert.ok(maxDiff < 1e-6, `KV cache 差異 ${maxDiff}`);
});

test("藏頭詩 100 次句首字與句長正確", () => {
  const model = freshModel();
  const rng = mulberry32(42);
  const pool = [..."春夏秋冬山水花月風雲江海天日星辰松竹梅蘭菊桃李杏梨"];
  for (let trial = 0; trial < 100; trial++) {
    const lineLength = trial % 2 === 0 ? 5 : 7;
    const heads = Array.from({ length: 4 }, () => pool[Math.floor(rng() * pool.length)]).join("");
    const plan = buildPlan({ mode: "acrostic", prompt: heads, lineLength });
    const tokens = generatePoem(model, vocab, stoi, plan, { temperature: 0.8, seed: trial + 1 });
    const lines = [];
    for (const token of tokens) {
      lines[token.line] = (lines[token.line] || "") + token.char;
    }
    assert.strictEqual(lines.length, 4);
    lines.forEach((line, i) => {
      assert.strictEqual([...line].length, lineLength + 1, `第 ${i} 句長度錯誤：${line}`);
      assert.strictEqual([...line][0], [...heads][i], `第 ${i} 句句首錯誤：${line}`);
    });
  }
});

test("同輸入同種子結果相同，生成速度達標", () => {
  const plan = buildPlan({ mode: "acrostic", prompt: "春夏秋冬", lineLength: 7 });
  const a = generatePoem(freshModel(), vocab, stoi, plan, { temperature: 0.8, seed: 7 });
  const b = generatePoem(freshModel(), vocab, stoi, plan, { temperature: 0.8, seed: 7 });
  assert.strictEqual(a.map((t) => t.char).join(""), b.map((t) => t.char).join(""));
  const start = performance.now();
  const rounds = 5;
  for (let i = 0; i < rounds; i++) {
    generatePoem(freshModel(), vocab, stoi, plan, { temperature: 0.8, seed: i + 1 });
  }
  const charsPerSecond = (rounds * plan.length) / ((performance.now() - start) / 1000);
  console.log(`生成速度 ${charsPerSecond.toFixed(1)} 字/秒（本機 Node ${process.version}）`);
  assert.ok(charsPerSecond >= 20, `速度 ${charsPerSecond.toFixed(1)} 字/秒低於目標 20`);
});
