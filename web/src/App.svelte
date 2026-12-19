<script>
  import { onMount, untrack } from "svelte";
  import { compactRendering, wideLayout } from "./lib/device.js";
  import { T } from "./lib/i18n.js";
  import { arrowScaleMaximum, drawMap, drawField, drawCurve } from "./lib/draw.js";
  import { nextCell, NAV_KEYS } from "./lib/cellnav.js";
  import { cellAcrossPeriods, clickTarget, togglesPin } from "./lib/cellpin.js";
  import Backdrop from "./lib/Backdrop.svelte";
  import Header from "./lib/Header.svelte";
  import RunControls from "./lib/RunControls.svelte";
  import SummaryCards from "./lib/SummaryCards.svelte";
  import MapCard from "./lib/MapCard.svelte";
  import FieldCard from "./lib/FieldCard.svelte";
  import PlayerCard from "./lib/PlayerCard.svelte";
  import ReadingGuide from "./lib/ReadingGuide.svelte";
  import Sheet from "./lib/Sheet.svelte";
  import GenerationBar from "./lib/GenerationBar.svelte";
  import Detail from "./lib/Detail.svelte";
  import Seg from "./lib/Seg.svelte";
  import { readMnist, dequantize } from "./lib/mnist.js";
  import { checkAgainstRun, decodeView, encodeView } from "./lib/permalink.js";
  import { detectFeatures, droppedFiles, extremeOf, MNIST_BYTES, openRunFiles, sideFileNames, validDataset } from "./lib/runfile.js";
  import schema from "../../schema/run.schema.json";
  const WB = import.meta.env.VITE_WEIGHTS_BASE || "weights/";
  // fetch that rejects on HTTP errors, so a missing file reaches .catch instead of being parsed
  const get = (url, opts) => fetch(url, opts).then((r) => { if (!r.ok) throw new Error(`${r.status} ${url}`); return r; });

  function initialLanguage() {
    try {
      const saved = localStorage.lang;
      if (saved === "pt" || saved === "en") return saved;
    } catch {}
    return navigator.language?.startsWith("pt") ? "pt" : "en";
  }

  let lang = $state(initialLanguage());
  let dark = $state(document.documentElement.classList.contains("dark"));
  // A link to a view (permalink.js) sets the run and the display options at once; its generation,
  // individual and cell wait for the run (`linked`), against which they are checked. The language
  // and the theme are preferences of the reader and are not part of the link.
  const link = decodeView(location.hash);
  // the run-dependent part of the link, applied to the first run loaded: the published run of the
  // link, or for a link made with a run opened from disk (run=local) the first run opened from disk
  let linked = link.local || link.gen !== undefined || link.sel || link.pin ? link : null;
  // shown in the run controls until a run is opened from disk
  let linkedLocal = $state(!!link.local);
  let task = $state(link.run?.task ?? "moons"), algo = $state(link.run?.algo ?? "ga"), seed = $state(link.run?.seed ?? "42");
  let commonArrowScale = $state(link.commonArrowScale ?? false), referenceLength = $state(0);
  let color = $state(link.color ?? "gen"), win = $state(link.win ?? "all"), markers = $state(link.markers ?? "hex"), flow = $state(link.flow ?? true), shade = $state(link.shade ?? "occ");
  let gen = $state(0), playing = $state(false), speed = $state("1");
  let D = $state(null), status = $state("loading"), hover = $state(null), tip = $state(null);
  let sel = $state(null), wbuf = $state(null), dataset = $state(null), mapGeo = null, wmn = $state(null), wmnFor = $state(""), wfail = $state(false);
  // dfail: the 2D dataset could not be read or is malformed; only the decision map is then hidden
  let dfail = $state(false);
  const wcache = new Map(), dcache = new Map();
  // A run opened from disk (runfile.js): { data, name, title, files, features }. It replaces the
  // published run chosen by task, algo and seed, which are kept so that closing it returns there.
  // Its side files are read from the File objects and never enter the caches of the published runs.
  let localMnist = null;  // the MNIST subset of the local run, read once
  let local = $state.raw(null), opening = $state(false), openError = $state(null), localCount = 0, localKey = $state("");
  const runKey = $derived(local ? localKey : `${task}_${algo}_${seed}`);
  const mnistRun = $derived(local ? local.data.hid !== undefined : task.startsWith("mnist"));
  const features = $derived(D ? (local ? local.features : detectFeatures(D)) : null);
  async function openFiles(list) {
    if (!list.length || opening) return;
    opening = true; openError = null;
    let opened;
    try { opened = await openRunFiles(list, schema); } catch { opened = { error: { code: "read" } }; }
    opening = false;
    if (opened.error) {
      openError = opened.error;
      if (!wide) openControls();  // the message is shown with the run controls
      return;
    }
    playing = false;
    if (linked && !linked.local) linked = null;  // a link to a published run does not apply here
    localKey = `local${++localCount}`;
    local = opened;
    controlsOpen = false;
  }
  function closeLocal() { local = null; openError = null; }
  // drag and drop of files or a folder anywhere on the page
  let dragDepth = 0, dragging = $state(false);
  const carriesFiles = (e) => e.dataTransfer?.types?.includes("Files");
  function onDragEnter(e) { if (!carriesFiles(e)) return; e.preventDefault(); dragDepth++; dragging = true; }
  function onDragLeave(e) { if (!carriesFiles(e)) return; if (--dragDepth <= 0) { dragDepth = 0; dragging = false; } }
  function onDragOver(e) { if (carriesFiles(e)) { e.preventDefault(); e.dataTransfer.dropEffect = "copy"; } }
  function onDrop(e) {
    if (!carriesFiles(e)) return;
    e.preventDefault();
    dragDepth = 0; dragging = false;
    // the entries of the drop must be taken before the handler returns
    droppedFiles(e.dataTransfer).then(openFiles, () => { openError = { code: "read" }; });
  }
  const mnistDownloads = new Map();

  function loadMnistDataset(seed) {
    const id = `mnist_${seed}`;
    if (dcache.has(id)) return Promise.resolve(dcache.get(id));
    if (!mnistDownloads.has(id)) {
      const download = get(`data/mnist_data_${seed}.bin`)
        .then((r) => r.arrayBuffer())
        .then((buf) => {
          const data = { ...readMnist(buf), key: id, buf };
          dcache.set(id, data);
          return data;
        })
        .finally(() => mnistDownloads.delete(id));
      mnistDownloads.set(id, download);
    }
    return mnistDownloads.get(id);
  }

  // below lg the run controls live in a bottom sheet and the long texts start collapsed
  let wide = $state(wideLayout.matches), controlsOpen = $state(false), controlsButton = $state();
  // below lg the selected individual is shown in a sheet: a non-modal peek above the generation
  // bar, which keeps the map and the bar usable, or expanded to a modal sheet
  let detailExpanded = $state(false), barHeight = $state(0);
  // peek height: a third of the small viewport, but at least the sheet header and the actions
  const PEEK = "max(36svh, 10rem)";
  const detailOpen = $derived(!wide && !!sel && !!D);
  $effect(() => { if (!detailOpen) detailExpanded = false; });
  $effect(() => {
    const update = () => { wide = wideLayout.matches; if (wide) controlsOpen = false; };
    wideLayout.addEventListener("change", update);
    return () => wideLayout.removeEventListener("change", update);
  });
  // Below lg one panel, the joint map or the displacement field, takes the space under the run
  // summary; a switch selects it. The selection and an inspected cell are kept across switches.
  let panel = $state(link.panel ?? "map");
  const shows = (p) => wide || panel === p;
  // the panel shown is scrolled to the top so that it stays in view above the half-height sheet
  function openControls() {
    const view = panel === "map" ? mapEl : fieldEl;
    if (view) scrollTo({ top: scrollY + view.getBoundingClientRect().top - 8, behavior: "instant" });
    controlsOpen = true;
  }
  // the task and the algorithm may be truncated on a narrow screen; the seed and the period, on which
  // the map and the field depend, stay visible
  const runName = $derived(local ? local.title : `${t.tasks[task]} · ${t.algos[algo]}`);
  const runSettings = $derived(local ? ` · ${t.windows[win]}` : ` · ${t.seed} ${seed} · ${t.windows[win]}`);

  let mapEl = $state(), fieldEl = $state(), curveEl = $state(), fieldGeo = null;
  const arrowMaximum = $derived(D ? arrowScaleMaximum(D.windows, win, commonArrowScale) : 0);
  const t = $derived(T[lang]);
  const moons = $derived(task === "moons");
  const lastGen = $derived(D ? D.T - 1 : 0);

  $effect(() => {
    document.documentElement.lang = lang === "pt" ? "pt-BR" : "en";
    document.title = t.title;
    try { localStorage.lang = lang; } catch {}
  });
  $effect(() => {
    document.documentElement.classList.toggle("dark", dark);
    try { localStorage.theme = dark ? "dark" : "light"; } catch {}
  });
  $effect(() => { if ((!moons && algo.startsWith("ga-")) || (task === "mnist" && algo === "cma")) algo = "ga"; });

  $effect(() => { runKey; sel = null; wbuf = null; dataset = null; wmn = null; wfail = false; dfail = false; pin = null; pinMsg = ""; });  // a new run clears the selection and the pinned cell

  // weights (int16) and dataset are fetched only when an individual is selected
  $effect(() => {
    if (!sel || mnistRun) return;  // MNIST is handled below
    if (local) return readLocalSideFiles();
    const id = `${task}_${algo}_${seed}`, did = `${task}_${seed}`;
    let live = true; wfail = false; dfail = false;
    const fail = () => { if (live) wfail = true; };
    (wcache.has(id) ? Promise.resolve(wcache.get(id)) : get(`data/${id}.w.bin`).then((r) => r.arrayBuffer()).then((b) => { const a = new Int16Array(b); wcache.set(id, a); return a; }))
      .then((a) => { if (live) wbuf = a; }).catch(fail);
    (dcache.has(did) ? Promise.resolve(dcache.get(did)) : get(`data/data_${did}.json`).then((r) => r.json()).then((d) => {
      if (!validDataset(d)) throw new Error("malformed dataset");
      dcache.set(did, d);
      return d;
    }))
      .then((d) => { if (live) dataset = d; }).catch(() => { if (live) dfail = true; });
    return () => (live = false);
  });
  // a local run: only the side files of the features shown, read whole (they hold T × N × 48 weights
  // and a small dataset); a file shorter than the run needs counts as unreadable
  function readLocalSideFiles() {
    const run = local.data, names = sideFileNames(run), f = local.features;
    let live = true; wfail = false; dfail = false;
    const fail = () => { if (live) wfail = true; };
    if (f.network.on) local.files.get(names.weights).arrayBuffer().then((b) => {
      if (b.byteLength < run.T * run.N * 96) throw new Error("short weights file");
      if (live) wbuf = new Int16Array(b, 0, run.T * run.N * 48);
    }).catch(fail);
    if (f.decision.on) local.files.get(names.dataset).text().then((text) => {
      const d = JSON.parse(text);
      if (!validDataset(d)) throw new Error("malformed dataset");
      if (live) dataset = d;
    }).catch(() => { if (live) dfail = true; });
    return () => (live = false);
  }
  // MNIST: one individual is read from the big int8 file with a byte-range request, or for a local
  // run with File.slice
  $effect(() => {
    if (!sel || !mnistRun || !D || !D.wq) return;
    if (local ? !local.features.mnist.on : D.task !== task || D.algo !== algo || String(D.seed) !== seed) return;
    const id = `${task}_${algo}_${seed}`, d = D.hid * 794, off = (sel.g * D.N + sel.i) * d, k = sel.g * D.N + sel.i, own = `${runKey}/${sel.g}/${sel.i}`;
    const weightsRequest = new AbortController();
    let live = true; wmn = null; wfail = false;
    const keep = (b) => { if (live) { wmn = dequantize(new Int8Array(b), [D.wq[2 * k], D.wq[2 * k + 1]], D.hid); wmnFor = own; } };
    if (local) {
      const names = sideFileNames(D);
      local.files.get(names.weights_int8).slice(off, off + d).arrayBuffer().then((b) => {
        if (b.byteLength !== d) throw new Error("short weights file");
        keep(b);
      }).catch(() => { if (live) wfail = true; });
      const key = `${runKey}/mnist`;
      if (localMnist?.key !== key) localMnist = { key, read: local.files.get(names.mnist).arrayBuffer().then((buf) => {
        if (buf.byteLength !== MNIST_BYTES) throw new Error("malformed MNIST subset");
        return { ...readMnist(buf), key, buf };
      }) };
      localMnist.read.then((p) => { if (live) dataset = p; }).catch(() => { if (live) wfail = true; });
      return () => (live = false);
    }
    fetch(`${WB}${id}.w8.bin`, { signal: weightsRequest.signal, headers: { Range: `bytes=${off}-${off + d - 1}` } })
      .then((r) => {
        if (r.status !== 206) {
          weightsRequest.abort();
          throw new Error("range not honoured");
        }
        return r.arrayBuffer();
      })
      .then(keep)
      .catch(() => { if (live) wfail = true; });
    loadMnistDataset(seed)
      .then((p) => { if (live) dataset = p; }).catch(() => { if (live) wfail = true; });
    return () => {
      live = false;
      weightsRequest.abort();
    };
  });
  const wsel = $derived.by(() => {
    // only the weights of the current selection, so a stale record is never evaluated under a new one
    if (mnistRun) return sel && wmnFor === `${runKey}/${sel.g}/${sel.i}` ? wmn : null;
    if (!sel || !wbuf || !D) return null;
    const o = (sel.g * D.N + sel.i) * 48, out = new Float64Array(48);
    for (let q = 0; q < 48; q++) out[q] = wbuf[o + q] * D.wscale;
    return out;
  });

  $effect(() => {
    if (local) {
      const d = local.data;
      untrack(() => { gen = D ? Math.min(gen, d.T - 1) : d.T - 1; D = d; status = "ok"; restoreLinked(d, true); });
      return;
    }
    const id = `${task}_${algo}_${seed}`;
    status = "loading";
    const request = new AbortController(), { signal } = request;
    get(`data/${id}.json`, { signal }).then((r) => r.json()).then((d) => {
      if (!signal.aborted) { gen = D ? Math.min(gen, d.T - 1) : d.T - 1; D = d; status = "ok"; restoreLinked(d, false); }
    }).catch(() => { if (!signal.aborted) status = "error"; });
    return () => request.abort();
  });

  // The generation, individual and cell of the link, once its run is loaded: only those that fit
  // the run are applied. A link to a published run applies to the first run loaded, which is that
  // run; a link made with a run opened from disk waits for the first run opened from disk.
  function restoreLinked(run, fromDisk) {
    if (!linked || !!linked.local !== fromDisk) return;
    const fit = checkAgainstRun(linked, run);
    linked = null; linkedLocal = false;
    if (fit.sel) sel = fit.sel;
    gen = fit.gen ?? fit.sel?.g ?? gen;
    if (fit.pin) pin = fit.pin;
  }
  // The URL follows the view with history.replaceState, which adds no history entry. It is written
  // once the view has settled (not while playing, and after a pause while scrubbing), so that a
  // browser that limits the rate of these calls is never reached; and only once the run of the
  // link is loaded, so that a link being opened is not overwritten.
  const viewHash = $derived(encodeView({
    run: local ? null : { task, algo, seed }, gen: D ? gen : undefined,
    color, win, markers, shade, flow, commonArrowScale, panel, sel, pin,
  }));
  const linkUrl = () => { const u = new URL(location.href); u.hash = viewHash; return u.href; };
  $effect(() => {
    viewHash;
    if (playing || !D || status !== "ok" || (linked && !linked.local)) return;
    const id = setTimeout(() => { try { history.replaceState(history.state, "", linkUrl()); } catch {} }, 300);
    return () => clearTimeout(id);
  });
  // a fragment edited by hand in the address bar is a new link
  onMount(() => {
    const reload = () => location.reload();
    addEventListener("hashchange", reload);
    return () => removeEventListener("hashchange", reload);
  });
  let copyMsg = $state("");
  async function copyLink() {
    // the same text twice is announced again
    copyMsg = "";
    const url = linkUrl();
    try { history.replaceState(history.state, "", url); } catch {}
    let copied = false;
    try { await navigator.clipboard.writeText(url); copied = true; } catch {}
    copyMsg = copied ? (local ? t.link.copiedLocal : t.link.copied) : t.link.failed;
  }
  $effect(() => { viewHash; untrack(() => { if (copyMsg) copyMsg = ""; }); });

  const bg = $derived(dark ? "#0c1016" : "#fbfaf7");
  // each canvas is redrawn only when one of its own inputs changes
  function renderMap() {
    const run = D, canvas = mapEl;
    const options = { gen, color, win, markers, flow, dark, bg, sel };
    // a panel hidden by the switch below lg has no size; it is drawn when it is shown (ResizeObserver)
    if (run && canvas?.clientWidth) mapGeo = untrack(() => drawMap(canvas, run, options));
  }
  function renderField() {
    // the options are read first, so that the effect keeps tracking them while the panel is hidden
    const options = { gen, win, shade, dark, bg, hover, sel, pin, arrowMaximum };
    if (!D || !fieldEl?.clientWidth) return;
    fieldGeo = drawField(fieldEl, D, options);
    referenceLength = fieldGeo.referenceLength;
    if (hover?.key) tip = cellCentre(hover.ix, hover.iy);  // keeps a keyboard tooltip on its cell after a resize
  }
  const cellCentre = (ix, iy) => { const { m, cw, ch, b } = fieldGeo; return { px: m.X(b.x0 + (ix + 0.5) * cw), py: m.Y(b.y0 + (iy + 0.5) * ch) }; };
  function renderCurve() { if (D && curveEl) drawCurve(curveEl, D, { gen, line: dark ? "rgba(255,255,255,.1)" : "#d8d4ca", muted: dark ? "#8a919c" : "#6f6b60", fg: dark ? "#eef1f5" : "#14130f" }); }
  $effect(renderMap);
  $effect(renderField);
  $effect(renderCurve);
  onMount(() => {
    const draw = new Map([[mapEl, renderMap], [fieldEl, renderField], [curveEl, renderCurve]]);
    const ro = new ResizeObserver((es) => es.forEach((e) => draw.get(e.target)()));
    draw.forEach((_, el) => ro.observe(el));
    compactRendering.addEventListener("change", renderMap);
    return () => {
      compactRendering.removeEventListener("change", renderMap);
      ro.disconnect();
    };
  });

  // playback
  $effect(() => {
    if (!playing || !D) return;
    const id = setInterval(() => { if (gen >= D.T - 1) { playing = false; } else gen += 1; }, 160 / Number(speed));
    return () => clearInterval(id);
  });
  function togglePlay() { if (!D) return; if (!playing && gen >= D.T - 1) gen = 0; playing = !playing; }
  function onKey(e) {
    // Escape first closes a field cell pinned by touch; this window listener is registered before
    // the one of the detail sheet (Sheet.svelte), which then sees the key as handled
    if (e.key === "Escape" && hover?.touch && shows("field") && !e.defaultPrevented && !e.target.closest?.("dialog")) { hover = null; e.preventDefault(); return; }
    if (!D || e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey) return;
    // the page behind an open sheet is inert; the side panel from lg up is not, so the generation
    // keys still work there (except in its inputs, below)
    if (e.target.closest?.("dialog:not(.side)")) return;
    if (e.code === "Space") {
      if (e.target.closest?.("button, summary, input:not([type=range]), select, textarea")) return;
      e.preventDefault();
      togglePlay();
      return;
    }
    if (e.target.closest?.("input, select, textarea")) return;
    if (e.key === "ArrowRight") gen = Math.min(D.T - 1, gen + 1);
    else if (e.key === "ArrowLeft") gen = Math.max(0, gen - 1);
  }

  // Touch prefers the highlighted generation. For a mouse, it only breaks ties.
  function onMapClick(e) {
    if (!mapGeo || !D) return;
    const coarse = e.pointerType === "touch" || (!e.pointerType && matchMedia("(pointer: coarse)").matches);
    const r = mapEl.getBoundingClientRect();
    const px = e.clientX - r.left - mapEl.clientLeft;
    const py = e.clientY - r.top - mapEl.clientTop;
    const { m, P } = mapGeo, N = D.N;
    const radiusSquared = coarse ? 26 ** 2 : 16 ** 2, tieTolerance = 1e-6;
    let best = null, bestDistance = radiusSquared, highlighted = null, highlightedDistance = radiusSquared;
    for (let k = 0; k < D.T; k++) for (let i = 0; i < N; i++) {
      const dx = m.X(P[(k * N + i) * 2]) - px, dy = m.Y(P[(k * N + i) * 2 + 1]) - py;
      const distance = dx * dx + dy * dy;
      if (distance < bestDistance) { bestDistance = distance; best = { g: k, i }; }
      if (k === gen && distance < highlightedDistance) {
        highlightedDistance = distance;
        highlighted = { g: k, i };
      }
    }
    if (highlighted && (coarse || highlightedDistance - bestDistance <= tieTolerance)) best = highlighted;
    if (best) { sel = best; gen = best.g; }
  }
  function pick(g, i) { sel = { g, i }; gen = g; }

  // At peek height the joint map is scrolled into the space above the detail sheet when the sheet
  // opens and on each new selection. When the whole map fits there it is shown whole; otherwise
  // (a tall tablet or a landscape phone) the selected marker is brought to the middle of that space.
  $effect(() => {
    if (!detailOpen || detailExpanded) return;
    const s = sel;
    requestAnimationFrame(() => keepSelectionInView(s));
  });
  function keepSelectionInView(s) {
    const sheet = document.querySelector("dialog.detail-sheet");
    if (!sheet?.open || !mapEl?.clientWidth || !mapGeo || !D || !s) return;
    // the dialog box is not moved by the slide-in animation of its panel: its top is the settled top
    const top = sheet.getBoundingClientRect().top, map = mapEl.getBoundingClientRect(), pad = 8;
    let by = 0;
    if (map.height <= top - 2 * pad) by = shiftIntoView(map, top, pad);
    else {
      const { m, P } = mapGeo, k = s.g * D.N + s.i, y = map.top + m.Y(P[2 * k + 1]), margin = 48;
      if (y < pad + margin || y > top - pad - margin) by = y - top / 2;
    }
    if (by) scrollBy({ top: by, behavior: "instant" });
  }
  // the scroll that brings a box between pad and the top of the sheet, less pad
  function shiftIntoView(box, top, pad) {
    if (box.top < pad) return box.top - pad;
    if (box.bottom > top - pad) return box.bottom - (top - pad);
    return 0;
  }
  // The field takes the place of the map: when it is chosen with the peek open, it is scrolled into
  // the space above the sheet, or its top to the top of the viewport where it does not fit there.
  $effect(() => {
    if (panel !== "field" || !detailOpen || detailExpanded) return;
    requestAnimationFrame(() => {
      const sheet = document.querySelector("dialog.detail-sheet");
      if (!sheet?.open || !fieldEl?.clientWidth) return;
      const top = sheet.getBoundingClientRect().top, field = fieldEl.getBoundingClientRect(), pad = 8;
      const by = field.height <= top - 2 * pad ? shiftIntoView(field, top, pad) : field.top - pad;
      if (by) scrollBy({ top: by, behavior: "instant" });
    });
  });

  // keyboard path to a selection: an index in the current generation, or its best or worst member
  let pickNo = $state(1);
  function pickExtreme(best) {
    if (D) pick(gen, extremeOf(D, gen, best));
  }
  function pickIndex(e) {
    e.preventDefault();
    if (D && Number.isInteger(pickNo) && pickNo >= 1 && pickNo <= D.N) pick(gen, pickNo - 1);
  }

  $effect(() => {
    D; win;
    if (untrack(() => hover?.touch)) hover = null;
  });

  // the cell under a point of the canvas; with orPin, also the pinned cell where it has no data
  function fieldCellAt(px, py, orPin = false) {
    if (!fieldGeo || !D) return;
    const { m, cw, ch, b } = fieldGeo;
    const [x, y] = m.inv(px, py);
    const ix = Math.floor((x - b.x0) / cw), iy = Math.floor((y - b.y0) / ch);
    return clickTarget(D.windows[win].count, D.grid, ix, iy, orPin ? pin : null) ?? undefined;
  }
  function onFieldTap(e, pointerType) {
    if (!pointerType) return;
    const r = fieldEl.getBoundingClientRect();
    const px = e.clientX - r.left - fieldEl.clientLeft, py = e.clientY - r.top - fieldEl.clientTop;
    // a click pins, or unpins the pinned cell even where this period has no data there;
    // a tap opens the cell card, which pins
    if (pointerType === "mouse") { const cell = fieldCellAt(px, py, true); if (cell) togglePin(cell); return; }
    const cell = fieldCellAt(px, py);
    hover = !cell || (hover?.touch && hover.ix === cell.ix && hover.iy === cell.iy)
      ? null : { ...cell, touch: true };
  }
  function onFieldMove(e) {
    if (e.pointerType !== "mouse") return;
    const r = fieldEl.getBoundingClientRect();
    const px = e.clientX - r.left, py = e.clientY - r.top;
    const cell = fieldCellAt(px - fieldEl.clientLeft, py - fieldEl.clientTop);
    if (!cell) { hover = null; return; }
    const { ix, iy } = cell;
    // the field is redrawn only when the hovered cell changes; within a cell only the tooltip moves
    if (hover?.key || hover?.touch || hover?.ix !== ix || hover?.iy !== iy) hover = { ix, iy };
    tip = { px, py };
  }
  // keyboard inspection of the field (cellnav.js); the tooltip of a keyboard cell is anchored
  // at the cell centre by renderField, so it follows the canvas when it is resized
  function onFieldKey(e) {
    if (!D || e.altKey || e.ctrlKey || e.metaKey) return;
    if (e.key === "Escape") { if (hover) { hover = null; e.preventDefault(); } return; }
    if (e.key === "Enter") { if (hover) { if (togglesPin(e)) togglePin(hover); e.preventDefault(); } return; }
    if (!NAV_KEYS.includes(e.key)) return;
    e.preventDefault();  // these keys inspect cells here instead of changing the generation
    const W = D.windows[win], G = D.grid, has = (ix, iy) => W.count[iy * G + ix] > 0;
    const n = nextCell(has, G, hover ? [hover.ix, hover.iy] : null, e.key);
    if (n && fieldGeo) { tip = cellCentre(n[0], n[1]); hover = { ix: n[0], iy: n[1], key: true }; }
  }
  const cellInfo = $derived.by(() => {
    if (!hover || !D) return null;
    const W = D.windows[win], k = hover.iy * D.grid + hover.ix;
    return { count: W.count[k], nt: W.n_trans[k], disp: W.disp[k], tier: W.tier[k] };
  });
  // A pinned cell keeps its grid position across periods (every period of a run shares the joint
  // projection and the grid), so it is kept when the period changes and cleared with a new run.
  let pin = $state(null), pinMsg = $state("");
  function togglePin({ ix, iy }) {
    const same = pin?.ix === ix && pin?.iy === iy;
    pin = same ? null : { ix, iy };
    pinMsg = same ? t.pin.unpinned : t.pin.pinned(ix, iy);
  }
  const pinRows = $derived(pin && D ? cellAcrossPeriods(D, pin.ix, pin.iy) : null);
  let pinWin = untrack(() => win);
  $effect(() => {
    if (win !== pinWin && untrack(() => pin)) pinMsg = untrack(() => t.pin.period(t.windows[win]));
    pinWin = win;
  });

  function seekCurve(e) {
    if (!D) return;
    const r = curveEl.getBoundingClientRect(), padL = 40, padR = 12;
    const f = (e.clientX - r.left - padL) / (r.width - padL - padR);
    gen = Math.max(0, Math.min(D.T - 1, Math.round(f * (D.T - 1))));
  }
</script>

<svelte:window onkeydown={onKey} ondragenter={onDragEnter} ondragleave={onDragLeave} ondragover={onDragOver} ondrop={onDrop} />

{#if dragging}
  <div class="drop-target fixed inset-3 z-50 grid place-items-center rounded-2xl text-base font-medium pointer-events-none"
    style="border:2px dashed var(--accent);background:color-mix(in srgb,var(--bg) 85%,transparent)">{t.local.drop}</div>
{/if}

<Backdrop {dark} />

<!-- the page keeps clear of the generation bar and, below lg at peek height, of the detail sheet -->
<!-- --genbar and --peek let app.css size the panels so that they fit above the bar (and, on phones, the peek) -->
<div class="mx-auto max-w-[1480px] lg:max-w-[2400px] px-4 sm:px-6 pt-2 pb-4 lg:pt-3 genbar-pad"
  style:padding-bottom={detailOpen && !detailExpanded ? `calc(${barHeight}px + ${PEEK} + 1rem)` : null}
  style:--genbar={barHeight ? `${barHeight}px` : null} style:--peek={wide ? null : PEEK}>
  <Header {t} bind:lang bind:dark />

  <div class="grid gap-2 lg:gap-3 lg:grid-cols-[232px_1fr] xl:grid-cols-[256px_1fr]" class:with-side={wide && !!sel && !!D}>
    {#if wide}
      <!-- sidebar: kept in view above the generation bar; it scrolls on its own when taller -->
      <aside class="sidebar card p-4 space-y-4 h-fit overflow-y-auto" aria-label={t.controls}>
        <RunControls {t} {D} grouped {local} {opening} {openError} onopenfiles={openFiles} oncloselocal={closeLocal} oncopylink={copyLink} {copyMsg} {linkedLocal} bind:task bind:algo bind:seed bind:color bind:win bind:markers bind:shade bind:flow bind:commonArrowScale />
      </aside>
    {:else}
      <!-- below lg: a button that summarises the run and opens the controls in a sheet -->
      <button bind:this={controlsButton} type="button" class="card w-full min-h-11 px-4 py-2 text-left flex items-center gap-3" aria-haspopup="dialog" onclick={openControls}>
        <span class="muted text-lg leading-none" aria-hidden="true">☰</span>
        <span class="min-w-0 flex text-sm font-medium"><span class="sr-only">{t.controls}: </span><span class="truncate">{runName}</span><span class="shrink-0 whitespace-pre">{runSettings}</span></span>
      </button>
      <Sheet bind:open={controlsOpen} opener={controlsButton} title={t.controls} closeLabel={t.close} height="50dvh">
        <div class="space-y-5">
          <RunControls {t} {D} {local} {opening} {openError} onopenfiles={openFiles} oncloselocal={closeLocal} oncopylink={copyLink} {copyMsg} {linkedLocal} bind:task bind:algo bind:seed bind:color bind:win bind:markers bind:shade bind:flow bind:commonArrowScale />
        </div>
      </Sheet>
    {/if}

    <!-- main -->
    <main class="space-y-3 min-w-0">
      <!-- KPIs: a strip above the panels from lg up; below lg cards after the map and the field -->
      {#if wide}<SummaryCards {t} {D} strip />{/if}

      <!-- below lg: the switch between the two panels -->
      {#if !wide}
        <div class="panel-switch"><Seg bind:value={panel} label={t.panel} options={[{ v: "map", label: t.map }, { v: "field", label: t.field }]} /></div>
      {/if}

      <!-- canvases -->
      <div class="grid gap-5 lg:gap-3 lg:grid-cols-2 relative">
        {#if status !== "ok"}
          <div class="absolute inset-0 z-10 grid place-items-center rounded-2xl text-sm muted" style="background:color-mix(in srgb,var(--bg) 70%,transparent)">{status === "error" ? t.error : t.loading}</div>
        {/if}
        <!-- the panel not shown stays mounted, so its canvas keeps its state and is redrawn when shown -->
        <div class="view {shows('map') ? 'contents' : 'hidden'}">
          <MapCard {t} {D} {gen} {color} {lastGen} bind:mapEl bind:pickNo onmapclick={onMapClick} onpickindex={pickIndex} onpickextreme={pickExtreme} />
        </div>
        <div class="view {shows('field') ? 'contents' : 'hidden'}">
          <FieldCard {t} {dark} {wide} {commonArrowScale} {arrowMaximum} {referenceLength} bind:hover {tip} {cellInfo} {pin} {pinRows} {pinMsg} {win} ontogglepin={togglePin} bind:fieldEl onfieldmove={onFieldMove} onfieldtap={onFieldTap} onfieldkey={onFieldKey} />
        </div>
      </div>

      <!-- selected individual -->
      {#if !wide && D}
        <Sheet bind:open={() => detailOpen, (v) => { if (!v) sel = null; }} modal={detailExpanded} offset={barHeight}
          title={sel ? t.sel.individual(sel.i, sel.g) : ""} closeLabel={t.sel.clear} height={detailExpanded ? "85dvh" : PEEK} class="detail-sheet">
          {#snippet actions()}
            <button type="button" class="sheet-close card" aria-expanded={detailExpanded} aria-label={detailExpanded ? t.sel.collapse : t.sel.expand}
              onclick={() => (detailExpanded = !detailExpanded)}>{detailExpanded ? "⌄" : "⌃"}</button>
          {/snippet}
          {#if sel}<Detail {D} {sel} {features} {dfail} local={!!local} w={wsel} data={dataset} {wfail} {t} {dark} embedded onpick={pick} ongoto={(g) => (gen = g)} onclear={() => (sel = null)} />{/if}
        </Sheet>
      {/if}
      <!-- from lg up: a non-modal panel on the right, above the generation bar; the panels make room for it (.with-side) -->
      {#if wide && D}
        <Sheet bind:open={() => !!sel, (v) => { if (!v) sel = null; }} modal={false} side offset={barHeight + 12}
          title={sel ? t.sel.individual(sel.i, sel.g) : ""} closeLabel={t.sel.clear} class="detail-sheet">
          {#if sel}<Detail {D} {sel} {features} {dfail} local={!!local} w={wsel} data={dataset} {wfail} {t} {dark} embedded side onpick={pick} ongoto={(g) => (gen = g)} onclear={() => (sel = null)} />{/if}
        </Sheet>
      {/if}
      {#if D && !sel && !wide}
        <div class="card px-5 py-4 text-sm muted flex items-center gap-3"><span class="text-lg">☝</span><span class="[@media(pointer:coarse)]:hidden">{t.sel.empty}</span><span class="hidden [@media(pointer:coarse)]:inline">{t.sel.emptyTouch}</span></div>
      {/if}

      {#if !wide}<SummaryCards {t} {D} />{/if}

      <!-- timeline -->
      <PlayerCard {t} bind:speed bind:curveEl onseek={seekCurve} />

      <!-- reading guide -->
      <ReadingGuide {t} open={wide} local={!!local} />

      <footer class="text-xs muted pb-6">
        {t.links}:
        <a class="underline" href="https://github.com/zzFernando/beyond-fitness-curves" target="_blank" rel="noopener">beyond-fitness-curves</a> ·
        <a class="underline" href="https://doi.org/10.5281/zenodo.24443810" target="_blank" rel="noopener">Zenodo</a>
      </footer>
    </main>
  </div>
</div>

<GenerationBar {t} {playing} {lastGen} bind:gen bind:height={barHeight} ontoggle={togglePlay} />
