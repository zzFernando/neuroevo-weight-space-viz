import assert from "node:assert/strict";
import { readdirSync } from "node:fs";
import test from "node:test";
import { T } from "../src/lib/i18n.js";
import { ALGOS, SEEDS, TASKS, checkAgainstRun, decodeView, encodeView, publishedRun } from "../src/lib/permalink.js";

const view = {
  run: { task: "moons", algo: "ga-low", seed: "7" }, gen: 120,
  color: "fit", win: "early", markers: "orig", shade: "disp", flow: false, commonArrowScale: true, panel: "field",
  sel: { g: 118, i: 4 }, pin: { ix: 3, iy: 0 },
};

test("a view survives encoding and decoding", () => {
  const fragment = encodeView(view);
  assert.equal(fragment, "run=moons_ga-low_7&gen=120&color=fit&period=early&markers=orig&bg=disp&panel=field&flow=0&scale=common&ind=118.5&cell=4.1");
  assert.deepEqual(decodeView(`#${fragment}`), view);
  // the defaults, without a selection or a pinned cell
  const plain = { run: { task: "mnist-h4", algo: "cma", seed: "42" }, gen: 0, color: "gen", win: "all", markers: "hex", shade: "occ", flow: true, commonArrowScale: false, panel: "map", sel: null, pin: null };
  const { sel, pin, ...decoded } = plain;
  assert.deepEqual(decodeView(encodeView(plain)), decoded);
});

test("a run opened from disk is written as run=local with the rest of the view", () => {
  const fragment = encodeView({ ...view, run: null });
  assert.match(fragment, /^run=local&gen=120&/);
  const { run, ...rest } = view;
  assert.deepEqual(decodeView(fragment), { ...rest, local: true });
});

test("the generation is left out until a run is loaded", () => {
  assert.doesNotMatch(encodeView({ ...view, gen: undefined }), /gen=/);
});

test("an empty or foreign fragment sets nothing", () => {
  for (const fragment of [undefined, null, "", "#", "#section-2", "#a=1&b=2", "%%%", "#run"]) assert.deepEqual(decodeView(fragment), {}, String(fragment));
});

test("invalid values are dropped one by one and the valid ones are kept", () => {
  const decoded = decodeView("#run=moons_ga_42&gen=-3&color=red&period=EARLY&markers=hex&bg=&flow=yes&scale=1&panel=field&ind=1.0&cell=0.5");
  assert.deepEqual(decoded, { run: { task: "moons", algo: "ga", seed: "42" }, markers: "hex", panel: "field" });
  for (const gen of ["1.5", "1e3", "0x10", " 3", "3 ", "9999999", "Infinity"]) {
    assert.equal(decodeView(`run=moons_ga_42&gen=${encodeURIComponent(gen)}`).gen, undefined, gen);
  }
  for (const ind of ["3", "3.", ".4", "3.4.5", "a.b", "-1.2", "3.0"]) {
    assert.equal(decodeView(`run=moons_ga_42&ind=${ind}`).sel, undefined, ind);
  }
  for (const cell of ["0.1", "1.0", "1", "1,2", "1.2.3"]) {
    assert.equal(decodeView(`run=moons_ga_42&cell=${cell}`).pin, undefined, cell);
  }
  // generation 0 and the first individual are valid
  assert.deepEqual(decodeView("run=moons_ga_42&gen=0&ind=0.1").sel, { g: 0, i: 0 });
});

test("a run that was not published is dropped with its generation, individual and cell", () => {
  for (const run of ["blobs_ga-low_42", "mnist_cma_7", "moons_ga_1", "moons_ga", "moons__42", "Moons_ga_42", "moons_ga_42_x", "moons_ga_42 "]) {
    assert.deepEqual(decodeView(`run=${encodeURIComponent(run)}&gen=3&ind=3.1&cell=1.1&period=late`), { win: "late" }, run);
  }
  // without a run the display options still apply
  assert.deepEqual(decodeView("gen=3&period=middle"), { win: "middle" });
});

test("the published runs are the files of the data release", () => {
  const listed = [];
  for (const task of TASKS) for (const algo of ALGOS) for (const seed of SEEDS) if (publishedRun(task, algo, seed)) listed.push(`${task}_${algo}_${seed}`);
  assert.equal(listed.length, 63);
  // the lists match the controls of the viewer
  assert.deepEqual(TASKS, Object.keys(T.en.tasks));
  assert.deepEqual(ALGOS, Object.keys(T.en.algos));
  let files;
  try { files = readdirSync(new URL("../../site/data/", import.meta.url)); } catch { return; }
  const runs = files.filter((f) => /^[a-z0-9-]+_[a-z0-9-]+_\d+\.json$/.test(f) && !f.startsWith("data_")).map((f) => f.slice(0, -5));
  assert.deepEqual(listed.sort(), runs.sort());
});

test("the generation, individual and cell are checked against the loaded run", () => {
  const count = Array(9).fill(0);
  count[1 * 3 + 2] = 4;  // cell column 3, row 2 has data
  const run = { T: 10, N: 5, grid: 3, windows: { all: { count } } };
  assert.deepEqual(checkAgainstRun({ gen: 9, sel: { g: 9, i: 4 }, pin: { ix: 2, iy: 1 } }, run), { gen: 9, sel: { g: 9, i: 4 }, pin: { ix: 2, iy: 1 } });
  assert.deepEqual(checkAgainstRun({ gen: 10, sel: { g: 10, i: 0 }, pin: { ix: 3, iy: 0 } }, run), {});
  assert.deepEqual(checkAgainstRun({ sel: { g: 0, i: 5 } }, run), {});
  // a cell inside the grid without displacements in any period cannot be pinned
  assert.deepEqual(checkAgainstRun({ pin: { ix: 0, iy: 0 } }, run), {});
  assert.deepEqual(checkAgainstRun({}, run), {});
});
