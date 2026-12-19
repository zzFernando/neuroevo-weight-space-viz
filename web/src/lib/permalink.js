// Permalink of the view state, kept in the fragment of the URL (#run=moons_ga_42&gen=120&...).
// The fragment is never sent to the server, so the link survives the redirects and URL rules of
// the hosting and the <base> element that index.html adds under /population-field.
// Individuals and cells are written as the viewer numbers them (from 1); generations from 0.
// Every value is checked: an unknown key, an invalid value or one out of range is dropped, and the
// viewer keeps its default for it.

export const TASKS = ["moons", "blobs", "circles", "mnist", "mnist-h4"];
export const ALGOS = ["ga", "ga-low", "ga-high", "openes", "cma", "sepcma"];
export const SEEDS = ["42", "7", "123"];
const CHOICES = {
  color: ["gen", "fit"],
  win: ["all", "early", "middle", "late"],
  markers: ["hex", "orig"],
  shade: ["occ", "disp"],
  panel: ["map", "field"],
};
// key in the URL for each piece of state
const KEYS = { color: "color", win: "period", markers: "markers", shade: "bg", panel: "panel" };
export const LOCAL = "local";

// the published runs: SimpleGA with low and high mutation exists only for Make Moons, and full
// CMA-ES does not exist for MNIST h16
export function publishedRun(task, algo, seed) {
  if (!TASKS.includes(task) || !ALGOS.includes(algo) || !SEEDS.includes(seed)) return false;
  if (algo.startsWith("ga-") && task !== "moons") return false;
  return !(task === "mnist" && algo === "cma");
}

const natural = (s) => (/^\d{1,6}$/.test(s) ? Number(s) : null);
// "a.b": two whole numbers, the first counted from first and the second from 1; returned from 0
function pair(s, first) {
  const m = /^(\d{1,6})\.(\d{1,6})$/.exec(s ?? "");
  if (!m || +m[1] < first || +m[2] < 1) return null;
  return [+m[1] - first, +m[2] - 1];
}

// The state as a fragment without "#". `run` is null for a run opened from disk, which cannot be
// linked; the fragment then says so with run=local and keeps the rest of the state.
export function encodeView(s) {
  const q = new URLSearchParams();
  q.set("run", s.run ? `${s.run.task}_${s.run.algo}_${s.run.seed}` : LOCAL);
  if (Number.isInteger(s.gen)) q.set("gen", String(s.gen));
  for (const k of Object.keys(KEYS)) q.set(KEYS[k], s[k]);
  q.set("flow", s.flow ? "1" : "0");
  q.set("scale", s.commonArrowScale ? "common" : "period");
  if (s.sel) q.set("ind", `${s.sel.g}.${s.sel.i + 1}`);
  if (s.pin) q.set("cell", `${s.pin.ix + 1}.${s.pin.iy + 1}`);
  return q.toString();
}

// The fields that the fragment sets validly. The run-dependent fields (gen, sel, pin) are only
// checked for their form here; checkAgainstRun checks their range once the run is loaded.
export function decodeView(fragment) {
  const q = new URLSearchParams(String(fragment ?? "").replace(/^#/, ""));
  const out = {};
  const run = q.get("run");
  if (run === LOCAL) out.local = true;
  else if (run) {
    const [task, algo, seed, extra] = run.split("_");
    if (extra === undefined && publishedRun(task, algo, seed)) out.run = { task, algo, seed };
  }
  for (const k of Object.keys(KEYS)) {
    const v = q.get(KEYS[k]);
    if (CHOICES[k].includes(v)) out[k] = v;
  }
  const flow = q.get("flow");
  if (flow === "1" || flow === "0") out.flow = flow === "1";
  const scale = q.get("scale");
  if (scale === "common" || scale === "period") out.commonArrowScale = scale === "common";
  // the generation, individual and cell belong to the run of the link: without a valid run they
  // are dropped
  if (!out.run && !out.local) return out;
  const gen = natural(q.get("gen"));
  if (gen !== null) out.gen = gen;
  // the selected individual: its generation (from 0) and its number in it (from 1)
  const ind = pair(q.get("ind"), 0);
  if (ind) out.sel = { g: ind[0], i: ind[1] };
  // the pinned cell: its column and row (from 1)
  const cell = pair(q.get("cell"), 1);
  if (cell) out.pin = { ix: cell[0], iy: cell[1] };
  return out;
}

// The run-dependent fields of a decoded link that fit the loaded run (T generations of N
// individuals on a grid × grid field); the others are dropped. A cell is kept only where the run
// has displacements in some period, as a cell can be pinned only there.
export function checkAgainstRun(link, { T, N, grid, windows }) {
  const out = {};
  if (link.gen !== undefined && link.gen < T) out.gen = link.gen;
  if (link.sel && link.sel.g < T && link.sel.i < N) out.sel = link.sel;
  const p = link.pin;
  if (p && p.ix < grid && p.iy < grid && windows?.all?.count?.[p.iy * grid + p.ix] > 0) out.pin = p;
  return out;
}
