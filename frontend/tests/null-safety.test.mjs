import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import vm from "node:vm";
import { fileURLToPath } from "node:url";
import ts from "typescript";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const frontendRoot = path.resolve(__dirname, "..");

function loadTsModule(relPath, extraRequires = {}) {
  const fullPath = path.join(frontendRoot, relPath);
  const source = fs.readFileSync(fullPath, "utf8");
  const { outputText } = ts.transpileModule(source, {
    compilerOptions: {
      module: ts.ModuleKind.CommonJS,
      target: ts.ScriptTarget.ES2020,
      esModuleInterop: true,
    },
  });
  const mod = { exports: {} };
  const fn = new vm.Script(outputText, { filename: fullPath });
  const context = vm.createContext({
    module: mod,
    exports: mod.exports,
    require: (id) => {
      if (id in extraRequires) return extraRequires[id];
      if (id.startsWith("./")) {
        const sibling = path.relative(frontendRoot, path.resolve(path.dirname(fullPath), `${id}.ts`));
        return loadTsModule(sibling, extraRequires);
      }
      throw new Error(`Unexpected import ${id}`);
    },
  });
  fn.runInContext(context);
  return mod.exports;
}

test("format helpers never throw on null, undefined, NaN, or Infinity and never fabricate zero", () => {
  const fmt = loadTsModule("src/lib/format.ts");

  assert.equal(fmt.isFiniteNumber(0), true);
  assert.equal(fmt.isFiniteNumber(null), false);
  assert.equal(fmt.isFiniteNumber(undefined), false);
  assert.equal(fmt.isFiniteNumber(Number.NaN), false);
  assert.equal(fmt.isFiniteNumber(Number.POSITIVE_INFINITY), false);

  assert.equal(fmt.formatFixed(null, 2), "Unavailable");
  assert.equal(fmt.formatFixed(undefined, 2, "—"), "—");
  assert.equal(fmt.formatFixed(Number.NaN, 3), "Unavailable");
  assert.equal(fmt.formatFixed(0, 2), "0.00");
  assert.equal(fmt.formatFixed(0.0809, 2), "0.08");

  assert.equal(fmt.formatPercent(null, 1), "Unavailable");
  assert.equal(fmt.formatPercent(undefined, 1, "—"), "—");
  assert.equal(fmt.formatPercent(0.9817, 1), "98.2%");
  assert.equal(fmt.safeBarValue(null, 100), 0);
  assert.equal(fmt.safeBarValue(0.5, 100), 50);
});

test("nullable hybrid PredictionResponse contract summarizes unsupported fields cleanly", () => {
  const contract = loadTsModule("src/lib/nullable-contract.ts");
  const summary = contract.summarizeNullablePrediction(contract.SAMPLE_NULLABLE_HYBRID_PREDICTION);

  assert.equal(summary.hiaProb, "98.2%");
  assert.equal(summary.epistemicHobStd, "Unavailable");
  assert.equal(summary.aleatoricHiaStd, "Unavailable");
  assert.equal(summary.aleatoricHobStd, "Unavailable");
  assert.equal(summary.hiaContinuous, "Unavailable");
  assert.equal(summary.hobContinuous, "Unavailable");
  assert.equal(summary.hiaFinite, true);
  assert.equal(Math.round(summary.hiaBar * 100) / 100, 98.17);
});
