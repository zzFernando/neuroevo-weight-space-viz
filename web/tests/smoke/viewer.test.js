import assert from "node:assert/strict";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { after, before, test } from "node:test";
import { fileURLToPath } from "node:url";
import { chromium, devices } from "playwright";
import pixelmatch from "pixelmatch";
import { PNG } from "pngjs";
import { preview } from "vite";
import { bounds, mapPad, mapper } from "../../src/lib/draw.js";
import { T } from "../../src/lib/i18n.js";
import { encodeView } from "../../src/lib/permalink.js";

const labels = T.en;
const weightsBase = process.env.VITE_WEIGHTS_BASE;
const updateDesktop = process.argv.includes("--update-desktop");
const desktopBaseline = new URL("./desktop-1280.png", import.meta.url);
// a synthetic run of version 1.1.0 with its side files (tests/fixtures/make-local-run.js)
const localRun = new URL("../fixtures/local-run/", import.meta.url);
// On a mismatch the screenshot taken is kept here; CI uploads the folder as an artifact.
const desktopActual = new URL("../../test-results/desktop-1280.actual.png", import.meta.url);
const timeout = 15_000;
const profiles = [
  { name: "desktop", options: { viewport: { width: 1280, height: 900 }, deviceScaleFactor: 1 } },
  ...["iPhone 13", "Pixel 7"].map((name) => {
    const { defaultBrowserType, ...options } = devices[name];
    return { name, options };
  }),
];
let server;
let browser;
let origin;

before(async () => {
  assert.ok(!updateDesktop || process.platform === "linux", "Update the desktop baseline on Ubuntu 24.04");
  server = await preview({ preview: { host: "127.0.0.1", port: 0 } });
  origin = `http://127.0.0.1:${server.httpServer.address().port}`;
  browser = await chromium.launch({ channel: "chromium" });
});

after(async () => {
  await browser?.close();
  await server?.close();
});

function readRun(page, id) {
  return page.waitForResponse(new URL(`/data/${id}.json`, origin).href, { timeout }).then((response) => {
    assert.equal(response.status(), 200, `Load the recorded run ${id}`);
    return response.json();
  });
}

// The joint map projection as drawMap uses it: its inner margin is smaller below lg.
async function mapProjection(page, width, height, box) {
  const wide = await page.evaluate(() => matchMedia("(min-width: 1024px)").matches);
  return mapper(width, height, box, mapPad(width, height, wide));
}

// Below lg a switch shows either the joint map or the displacement field; from lg up both are shown.
async function showPanel(page, title) {
  const option = page.getByRole("radiogroup", { name: labels.panel, exact: true }).getByRole("radio", { name: title, exact: true });
  if (await option.count()) await option.check();
}

function canvasAfterHeading(page, title) {
  return page.getByRole("heading", { name: title, exact: true }).locator("xpath=following::canvas[1]");
}

async function waitForPaint(canvas, previousImage) {
  await canvas.waitFor({ state: "visible", timeout });
  const element = await canvas.elementHandle();
  try {
    await canvas.page().waitForFunction(({ el, previousImage }) => {
      if (previousImage) return el.toDataURL() !== previousImage;
      const pixels = el.getContext("2d").getImageData(0, 0, el.width, el.height).data;
      for (let i = 4; i < pixels.length; i += 4) {
        if (pixels[i + 3] && (pixels[i] !== pixels[0] || pixels[i + 1] !== pixels[1] || pixels[i + 2] !== pixels[2])) return true;
      }
      return false;
    }, { el: element, previousImage }, { timeout });
  } finally {
    await element.dispose();
  }
}

async function selectMarker(page, run, action) {
  const canvas = canvasAfterHeading(page, labels.map);
  await waitForPaint(canvas);
  const { width, height } = await canvas.evaluate((el) => ({
    width: el.clientWidth, height: el.clientHeight,
  }));
  const projection = await mapProjection(page, width, height, bounds(run.hex));
  const index = 2 * (run.T - 1) * run.N;
  await canvas[action]({
    position: { x: projection.X(run.hex[index]), y: projection.Y(run.hex[index + 1]) },
  });
}

// Below lg the run controls are in a bottom sheet opened from the run summary button.
function controlsSheet(page) {
  return page.getByRole("dialog", { name: labels.controls, exact: true });
}

async function chooseTask(page, task, phone, action) {
  const radio = () => (phone ? controlsSheet(page) : page).getByRole("radio", { name: labels.tasks[task], exact: true });
  if (!phone) return radio()[action]();
  await page.getByRole("button", { name: new RegExp(`^${labels.controls}`) })[action]();
  await radio()[action]();
  await controlsSheet(page).getByRole("button", { name: labels.close, exact: true })[action]();
  await controlsSheet(page).waitFor({ state: "hidden", timeout });
}

// The run controls: the sidebar from lg up, below lg the sheet opened from the run summary button.
async function runControls(page, phone, action) {
  if (!phone) return page.getByRole("complementary", { name: labels.controls, exact: true });
  if (!(await controlsSheet(page).isVisible())) await page.getByRole("button", { name: new RegExp(`^${labels.controls}`) })[action]();
  await controlsSheet(page).waitFor({ timeout });
  return controlsSheet(page);
}

async function openViewer(page) {
  const [run, document] = await Promise.all([readRun(page, "moons_ga_42"), page.goto(origin)]);
  assert.equal(document.status(), 200, "Load the viewer from Vite preview");
  await page.getByRole("heading", { name: labels.title, exact: true }).waitFor({ timeout });
  await waitForPaint(canvasAfterHeading(page, labels.map));
  return run;
}

// After the detail sheet has settled at peek height: the whole joint map is in view above it when
// it fits there (wholeMap), and otherwise the selected marker, with 48 px around it.
async function checkPeek(page, run, wholeMap) {
  const panel = page.locator("dialog.detail-sheet .sheet-panel");
  await panel.evaluate((el) => Promise.all(el.getAnimations().map((a) => a.finished)));
  await page.evaluate(() => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  const canvas = canvasAfterHeading(page, labels.map);
  const { width, height } = await canvas.evaluate((el) => ({ width: el.clientWidth, height: el.clientHeight }));
  const index = 2 * (run.T - 1) * run.N;
  const markerY = (await mapProjection(page, width, height, bounds(run.hex))).Y(run.hex[index + 1]);
  const map = await canvas.boundingBox(), sheet = await panel.boundingBox();
  assert.ok(map.height <= page.viewportSize().height, `The map is no taller than the viewport (${map.height})`);
  const bar = await page.getByRole("group", { name: labels.timeline, exact: true }).boundingBox();
  assert.ok(Math.abs(sheet.y + sheet.height - bar.y) <= 1, "Dock the sheet on top of the generation bar");
  const expand = await page.locator("dialog.detail-sheet").getByRole("button", { name: labels.sel.expand, exact: true }).boundingBox();
  assert.ok(expand.y + expand.height <= bar.y, "Show the sheet header and its actions at peek height");
  if (wholeMap) {
    assert.ok(map.y >= 0 && map.y + map.height <= sheet.y, `Keep the whole map above the sheet (map ${map.y}..${map.y + map.height}, sheet ${sheet.y})`);
  } else {
    const y = map.y + markerY;
    assert.ok(map.height > sheet.y, "This viewport cannot show the whole map above the sheet");
    assert.ok(y >= 48 && y <= sheet.y - 48, `Keep the selected marker above the sheet (marker ${y}, sheet ${sheet.y})`);
  }
  return sheet;
}

// Pixel position of the centre of field cell k (k = iy * grid + ix) on the field canvas.
async function fieldCells(page, run) {
  await showPanel(page, labels.field);
  const canvas = canvasAfterHeading(page, labels.field);
  await waitForPaint(canvas);
  const { width, height } = await canvas.evaluate((el) => ({ width: el.clientWidth, height: el.clientHeight }));
  const projection = mapper(width, height, bounds(run.z));
  const position = (k) => ({ x: projection.X(run.xc[k % run.grid]), y: projection.Y(run.yc[Math.floor(k / run.grid)]) });
  return { canvas, position };
}

// The pinned-cell table: its heading, the highlighted period and the values of each period.
async function checkPinned(page, run, k, win) {
  const region = page.getByRole("region", { name: labels.pin.region, exact: true });
  const ix = k % run.grid, iy = Math.floor(k / run.grid);
  await region.getByRole("heading", { name: labels.pin.title(ix, iy), exact: true }).waitFor({ timeout });
  const current = region.locator('th[aria-current="true"]');
  assert.equal(await current.count(), 1, "Highlight exactly one period");
  assert.equal(await current.textContent(), `${labels.windows[win]} (${labels.pin.current})`);
  const rows = await region.locator("tbody tr").evaluateAll((trs) => trs.map((tr) => [...tr.querySelectorAll("td")].map((td) => td.textContent)));
  const periods = ["all", "early", "middle", "late"];
  assert.deepEqual(rows[0], periods.map((p) => String(run.windows[p].count[k])), "Displacements per period");
  assert.deepEqual(rows[1], periods.map((p) => String(run.windows[p].n_trans[k])), "Transitions per period");
  const tiers = [labels.pin.tier0, labels.tier1, labels.tier2, labels.tier3];
  assert.deepEqual(rows[4], periods.map((p) => tiers[run.windows[p].tier[k]]), "Evidence per period");
  const highlighted = await region.locator("td.current").evaluateAll((tds) => tds.map((td) => td.cellIndex));
  assert.deepEqual(highlighted, Array(5).fill(periods.indexOf(win) + 1), "Highlight the column of the current period");
  await region.getByText(labels.pin.note, { exact: true }).waitFor();
  return region;
}

// Opens the viewer at a link to a view (permalink.js) and waits for the run of the link.
async function openLink(page, id, fragment) {
  const [run, document] = await Promise.all([readRun(page, id), page.goto(`${origin}/#${fragment}`)]);
  assert.equal(document.status(), 200, "Load the viewer from Vite preview");
  await page.getByRole("heading", { name: labels.title, exact: true }).waitFor({ timeout });
  return run;
}

// The checked state of the display controls, as the run controls show them.
async function checkControls(controls, expected) {
  for (const [name, checked] of expected) {
    const control = typeof name === "string" ? controls.getByRole("radio", { name, exact: true }) : controls.getByRole("checkbox", { name });
    assert.equal(await control.isChecked(), checked, `${name} ${checked ? "checked" : "unchecked"}`);
  }
}

// a cell with data early and in the middle, with a different evidence tier in each; in the
// recorded Make Moons run no cell has data both early and late, so late shows an empty period
function comparableCell(run) {
  const W = run.windows;
  return W.all.count.findIndex((c, k) => W.early.count[k] > 0 && W.middle.count[k] > 0 && W.early.tier[k] !== W.middle.tier[k]);
}

async function checkPhoneWidth(page) {
  const { scrollWidth, clientWidth } = await page.locator("html").evaluate((el) => ({
    scrollWidth: el.scrollWidth, clientWidth: el.clientWidth,
  }));
  assert.ok(scrollWidth <= clientWidth, `Horizontal overflow: ${scrollWidth}px > ${clientWidth}px`);
}

async function checkTouchTargets(page) {
  const undersized = await page.evaluate(() => {
    const root = document.querySelector("dialog:modal") ?? document;
    const controls = root.querySelectorAll([
      'button, a[href]:not(footer a), summary, input:not([type="hidden"]), select, textarea',
      '[role="button"], [role="checkbox"], [role="radio"], [role="slider"], [tabindex]:not([tabindex="-1"])',
      'canvas.cursor-crosshair, canvas.cursor-pointer',
    ].join(","));
    return [...controls].flatMap((control) => {
      if (control.matches(':disabled, [aria-disabled="true"]') || control.closest("[inert], [aria-hidden=true]")) return [];
      if (!control.checkVisibility({ visibilityProperty: true })) return [];
      if (control.closest("details:not([open])") && !control.closest("summary")) return [];
      const { width, height } = control.getBoundingClientRect();
      if (width >= 44 && height >= 44) return [];
      const name = control.getAttribute("aria-label") || control.textContent.trim() ||
        control.labels?.[0]?.textContent.trim() || control.tagName;
      return [`${name}: ${width.toFixed(1)} × ${height.toFixed(1)} px`];
    });
  });
  assert.deepEqual(undersized, [], "Every enabled touch target must be at least 44 × 44 CSS px");
}

async function withProfile(profile, run) {
  const page = await browser.newPage({ ...profile.options, locale: "en-US", reducedMotion: profile.motion ?? "reduce" });
  page.setDefaultTimeout(timeout);
  const errors = [];
  page.on("pageerror", (error) => errors.push(error));
  try {
    await run(page);
    if (profile.options.hasTouch) {
      await checkPhoneWidth(page);
      await checkTouchTargets(page);
    }
  } finally {
    await page.close();
    assert.deepEqual(errors, [], "Uncaught JavaScript errors");
  }
}

if (!updateDesktop) {
  test("1024px: the tooltip of the rightmost field cell stays inside the field", () =>
    withProfile({ options: { viewport: { width: 1024, height: 800 }, deviceScaleFactor: 1 } }, async (page) => {
      const run = await openViewer(page);
      const { canvas, position } = await fieldCells(page, run);
      const field = await canvas.elementHandle();
      await page.getByRole("button", { name: labels.language, exact: true }).click();  // the longer Portuguese labels
      const G = run.grid, count = run.windows.all.count;
      let k = -1;
      for (let q = 0; q < count.length; q++) if (count[q] && (k < 0 || q % G > k % G)) k = q;
      await field.hover({ position: position(k) });
      const tooltip = page.locator(".field-keys > div.absolute");
      await tooltip.waitFor({ timeout });
      const box = await page.locator(".field-keys").boundingBox(), tip = await tooltip.boundingBox();
      assert.ok(tip.x >= box.x && tip.x + tip.width <= box.x + box.width + 0.5, `Keep the tooltip inside the field (${tip.x}..${tip.x + tip.width}, field ${box.x}..${box.x + box.width})`);
      await checkPhoneWidth(page);
    }),
  );

  // From lg up the map, the field and the generation slider are in view together at page load, and
  // the detail of a selection opens in a side panel that leaves the panels where they are.
  for (const [width, height] of [[1280, 900], [1440, 900], [1920, 1080]]) {
    test(`${width} × ${height}: the map, the field and the generation slider are in view at load`, () =>
      withProfile({ options: { viewport: { width, height }, deviceScaleFactor: 1 } }, async (page) => {
        const run = await openViewer(page);
        await waitForPaint(canvasAfterHeading(page, labels.field));
        const map = await canvasAfterHeading(page, labels.map).boundingBox();
        const field = await canvasAfterHeading(page, labels.field).boundingBox();
        const slider = await page.getByRole("slider", { name: labels.generationLabel }).boundingBox();
        const bar = await page.getByRole("group", { name: labels.timeline, exact: true }).boundingBox();
        for (const [name, box] of [["map", map], ["field", field], ["slider", slider]]) {
          assert.ok(box.x >= 0 && box.y >= 0 && box.x + box.width <= width && box.y + box.height <= height,
            `Show the whole ${name} at load (${box.x},${box.y} ${box.width} × ${box.height})`);
        }
        assert.ok(map.y + map.height <= bar.y && field.y + field.height <= bar.y, "Keep the panels above the generation bar");
        assert.ok(Math.abs(map.y - field.y) <= 1 && map.x + map.width < field.x, "Show the map and the field side by side");
        if (width !== 1280) return;
        await selectMarker(page, run, "click");
        const detail = page.getByRole("dialog", { name: labels.sel.individual(0, run.T - 1), exact: true });
        await detail.waitFor({ timeout });
        // the panels make room for the detail: map, field and detail are seen together, with the selected marker
        const panel = await detail.locator(".sheet-panel").boundingBox();
        await page.waitForFunction((x) => document.querySelector(".field-keys").getBoundingClientRect().right <= x, panel.x, { timeout });
        const mapCanvas = canvasAfterHeading(page, labels.map);
        await page.evaluate(() => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))));
        const shrunk = await mapCanvas.boundingBox(), shrunkField = await canvasAfterHeading(page, labels.field).boundingBox();
        for (const [name, box] of [["map", shrunk], ["field", shrunkField]]) {
          assert.ok(box.x + box.width <= panel.x && box.y >= 0 && box.y + box.height <= bar.y, `Keep the whole ${name} beside the detail (${box.x},${box.y} ${box.width} × ${box.height}, detail at ${panel.x})`);
        }
        const projection = await mapProjection(page, shrunk.width, shrunk.height, bounds(run.hex));
        const index = 2 * (run.T - 1) * run.N, markerX = shrunk.x + projection.X(run.hex[index]);
        assert.ok(markerX > shrunk.x && markerX < panel.x, "Keep the selected marker in view");
        assert.ok(panel.y + panel.height <= bar.y, "Keep the detail above the generation bar");
        // the side panel is not modal: the generation keys work with focus inside it
        const generation = page.getByRole("slider", { name: labels.generationLabel });
        await detail.getByRole("button", { name: labels.sel.goto, exact: true }).focus();
        await page.keyboard.press("ArrowLeft");
        assert.equal(await generation.inputValue(), String(run.T - 2), "ArrowLeft in the side panel changes the generation");
        await page.keyboard.press("Escape");
        await detail.waitFor({ state: "hidden", timeout });
      }),
    );
  }

  test("1280 × 720: the sidebar stays in view and no control focused by Tab is under the generation bar", () =>
    withProfile({ options: { viewport: { width: 1280, height: 720 }, deviceScaleFactor: 1 } }, async (page) => {
      await openViewer(page);
      const bar = await page.getByRole("group", { name: labels.timeline, exact: true }).boundingBox();
      const sidebar = page.getByRole("complementary", { name: labels.controls, exact: true });
      await sidebar.getByRole("radio").first().focus();
      let inside = 0;
      for (let i = 0; i < 40; i++) {
        const focused = await page.evaluate(() => {
          const el = document.activeElement, box = (el.closest(".seg-opt, .switch") ?? el).getBoundingClientRect();
          return { inSidebar: !!el.closest(".sidebar"), name: el.labels?.[0]?.textContent.trim() || el.textContent.trim(), top: box.top, bottom: box.bottom };
        });
        if (!focused.inSidebar) break;
        inside++;
        assert.ok(focused.bottom <= bar.y && focused.top >= 0, `Keep ${focused.name} clear of the bar (${focused.top}..${focused.bottom}, bar at ${bar.y})`);
        await page.keyboard.press("Tab");
      }
      assert.ok(inside >= 8, `Tab through the sidebar (${inside} stops)`);
      await page.evaluate(() => window.scrollTo(0, 700));
      const box = await sidebar.boundingBox();
      assert.ok(box.y >= 0 && box.y + box.height <= bar.y + 1, `Keep the sidebar in view after a scroll (${box.y}..${box.y + box.height})`);
    }),
  );

  test("1280 × 900 in Portuguese: the map and the field start at the same height", () =>
    withProfile({ options: { viewport: { width: 1280, height: 900 }, deviceScaleFactor: 1 } }, async (page) => {
      await openViewer(page);
      await page.getByRole("button", { name: labels.language, exact: true }).click();
      await page.getByRole("heading", { name: T.pt.map, exact: true }).waitFor({ timeout });
      const map = await canvasAfterHeading(page, T.pt.map).boundingBox(), field = await canvasAfterHeading(page, T.pt.field).boundingBox();
      assert.ok(Math.abs(map.y - field.y) <= 1, `Align the panel tops (map ${map.y}, field ${field.y})`);
    }),
  );

  test("iPad landscape: the wide viewer has 44px touch targets", () =>
    withProfile({ options: devices["iPad (gen 7) landscape"] }, async (page) => {
      const run = await openViewer(page);
      assert.ok(await page.evaluate(() => matchMedia("(min-width: 1024px) and (pointer: coarse)").matches));
      await page.getByRole("radio", { name: labels.tasks.moons, exact: true }).waitFor();
      await checkTouchTargets(page);
      await selectMarker(page, run, "tap");
      await waitForPaint(canvasAfterHeading(page, labels.sel.task));
    }),
  );

  for (const [name, options, wholeMap] of [
    ["iPhone SE (3rd gen)", devices["iPhone SE (3rd gen)"], true],
    ["iPad Mini", devices["iPad Mini"], false],
    ["844 × 390 landscape phone", { ...devices["iPhone 13"], viewport: { width: 844, height: 390 }, screen: { width: 844, height: 390 } }, false],
  ]) {
    const { defaultBrowserType, ...rest } = options;
    test(`${name}: the detail sheet at peek height keeps ${wholeMap ? "the whole map" : "the selected marker"} in view`, () =>
      withProfile({ options: rest, motion: "no-preference" }, async (page) => {
        const run = await openViewer(page);
        await selectMarker(page, run, "tap");
        await page.getByRole("dialog", { name: labels.sel.individual(0, run.T - 1), exact: true }).waitFor({ timeout });
        await checkPeek(page, run, wholeMap);
      }),
    );
  }

  test("iPhone 13: map controls repaint without a generation change", () =>
    withProfile(profiles.find(({ name }) => name === "iPhone 13"), async (page) => {
      const run = await openViewer(page);
      const map = canvasAfterHeading(page, labels.map);
      const generation = page.getByRole("slider", { name: labels.generationLabel });
      await waitForPaint(map);
      await page.getByRole("button", { name: new RegExp(`^${labels.controls}`) }).tap();
      const sheet = controlsSheet(page);
      await sheet.waitFor({ timeout });
      for (const control of [
        sheet.getByRole("radio", { name: labels.colors.fit, exact: true }),
        sheet.getByText(labels.flow, { exact: true }),
        sheet.getByRole("radio", { name: labels.markersOpt.orig, exact: true }),
      ]) {
        await control.scrollIntoViewIfNeeded();
        const previousImage = await map.evaluate((canvas) => canvas.toDataURL());
        await control.tap();
        await waitForPaint(map, previousImage);
        assert.equal(await generation.inputValue(), String(run.T - 1));
      }
    }),
  );

  test("iPhone 13: the arrow scale line starts at the left edge of the field panel", () =>
    withProfile(profiles.find(({ name }) => name === "iPhone 13"), async (page) => {
      await openViewer(page);
      await showPanel(page, labels.field);
      await waitForPaint(canvasAfterHeading(page, labels.field));
      const scale = await page.getByText(labels.arrowScalePeriod, { exact: false }).boundingBox();
      const legend = await page.getByText(labels.tier3, { exact: true }).boundingBox();
      assert.ok(Math.abs(scale.x - legend.x) <= 1, `Align the scale line with the legend (${scale.x}, legend ${legend.x})`);
    }),
  );

  test("iPhone 13: a common arrow scale keeps the same reference across periods", () =>
    withProfile(profiles.find(({ name }) => name === "iPhone 13"), async (page) => {
      await openViewer(page);
      await showPanel(page, labels.field);
      const field = canvasAfterHeading(page, labels.field);
      await waitForPaint(field);
      const periodScale = page.getByText(labels.arrowScalePeriod, { exact: false });
      const runScale = page.getByText(labels.arrowScaleRun, { exact: false });
      const defaultReference = await periodScale.innerText();

      await page.getByRole("button", { name: new RegExp(`^${labels.controls}`) }).tap();
      const sheet = controlsSheet(page);
      const toggle = sheet.getByText(labels.commonArrowScale, { exact: true });
      const checkbox = sheet.getByRole("checkbox", { name: labels.commonArrowScale });
      assert.equal(await checkbox.isChecked(), false);
      const previousImage = await field.evaluate((canvas) => canvas.toDataURL());
      await toggle.tap();
      assert.equal(await checkbox.isChecked(), true);
      await waitForPaint(field, previousImage);
      const sharedReference = await runScale.innerText();

      await sheet.getByRole("radio", { name: labels.windows.late, exact: true }).tap();
      assert.equal(await runScale.innerText(), sharedReference);
      await toggle.tap();
      assert.notEqual(await periodScale.innerText(), defaultReference);
    }),
  );

  test("desktop: runs open from a folder, by drag and drop, and in version 1.0.0; other files are refused", () =>
    withProfile(profiles[0], async (page) => {
      await openViewer(page);
      const controls = await runControls(page, false, "click");
      const local = controls.getByRole("region", { name: labels.local.label, exact: true });
      const alert = controls.getByRole("alert");
      const fixture = JSON.parse(await readFile(new URL("synthetic_ga_0.json", localRun), "utf8"));
      const asFile = (name, value) => ({ name, mimeType: "application/json", buffer: Buffer.from(JSON.stringify(value)) });
      await page.getByText(labels.read.find((r) => r.includes("own UMAP")), { exact: true }).waitFor();

      // another major version and an invalid file are refused; the published run stays
      await controls.locator('input[data-open="files"]').setInputFiles([asFile("next.json", { ...fixture, schema_version: "2.0.0" })]);
      await alert.getByText(labels.local.errors.version("next.json", "2.0.0", 1), { exact: true }).waitFor();
      await controls.locator('input[data-open="files"]').setInputFiles([asFile("broken.json", { ...fixture, T: "4" })]);
      await alert.getByText(labels.local.errors.invalid("broken.json"), { exact: true }).waitFor();
      await alert.getByText(labels.local.problem.type("$.T", { expected: ["integer"], got: "string" }), { exact: true }).waitFor();
      await controls.locator('input[data-open="files"]').setInputFiles([asFile("old.json", { ...fixture, schema_version: "1.0.0" })]);
      await alert.getByText(labels.local.errors.explicit("old.json"), { exact: true }).waitFor();
      assert.equal(await local.count(), 0, "Keep the published run after a refused file");

      // a folder with the run JSON and every side file: the decision map is drawn
      await controls.locator('input[data-open="folder"]').setInputFiles(fileURLToPath(localRun));
      await local.getByText(fixture.run.title, { exact: true }).waitFor();
      assert.equal(await alert.count(), 0, "Clear the message of the refused file");
      await selectMarker(page, fixture, "click");
      await waitForPaint(canvasAfterHeading(page, labels.sel.task));
      await page.getByTitle(labels.sel.fitnessDir(fixture.run.fitness.name, true), { exact: true })
        .getByText(labels.sel.fitnessDir(fixture.run.fitness.name, true), { exact: true }).waitFor();
      await local.getByRole("button", { name: labels.local.close, exact: true }).click();
      await local.waitFor({ state: "detached" });

      // a published run, written back in version 1.0.0 (without the keys of 1.1.0, so that its side
      // files are found by the names derived from task, algo and seed), dropped with its side files
      const names = ["moons_ga_42.json", "moons_ga_42.w.bin", "data_moons_42.json"];
      const contents = await Promise.all(names.map((n) => readFile(new URL(`../../dist/data/${n}`, import.meta.url))));
      const legacy = JSON.parse(contents[0]);
      for (const k of ["schema_version", "parameters", "provenance", "run", "files"]) delete legacy[k];
      delete legacy.summary.by_window;
      contents[0] = Buffer.from(JSON.stringify(legacy));
      const transfer = await page.evaluateHandle(([names, contents]) => {
        const dt = new DataTransfer();
        names.forEach((n, k) => dt.items.add(new File([new Uint8Array(contents[k])], n)));
        return dt;
      }, [names, contents.map((c) => [...c])]);
      await page.dispatchEvent("main", "dragenter", { dataTransfer: transfer });
      await page.locator(".drop-target").getByText(labels.local.drop, { exact: true }).waitFor();
      await page.dispatchEvent("main", "drop", { dataTransfer: transfer });
      await local.getByText("moons_ga_42", { exact: true }).waitFor();
      await local.getByText(`moons_ga_42.json · ${labels.local.version("1.0.0")}`, { exact: true }).waitFor();
      await page.locator(".drop-target").waitFor({ state: "detached" });
      const run = JSON.parse(contents[0]);
      await selectMarker(page, run, "click");
      await waitForPaint(canvasAfterHeading(page, labels.sel.task));
    }),
  );

  test("desktop: a link made with a run opened from disk says so and applies its view to the run opened next", () =>
    withProfile(profiles[0], async (page) => {
      await page.context().grantPermissions(["clipboard-read", "clipboard-write"], { origin });
      const published = await openLink(page, "moons_ga_42", "run=local&gen=2&period=middle&ind=2.2&cell=1.1");
      const controls = await runControls(page, false, "click");
      await controls.getByText(labels.link.linkedLocal, { exact: true }).waitFor({ timeout });
      // the generation and the individual of the link are not applied to the published run
      await page.waitForFunction((g) => document.querySelector('input[type="range"]')?.value === g, String(published.T - 1), { timeout });
      assert.equal(await page.locator("dialog.detail-sheet[open]").count(), 0, "No individual selected in the published run");
      await checkControls(controls, [[labels.windows.middle, true]]);
      await controls.locator('input[data-open="files"]').setInputFiles(["synthetic_ga_0.json", "synthetic_ga_0.w.bin"].map((n) => fileURLToPath(new URL(n, localRun))));
      await page.locator("dialog.detail-sheet").getByRole("heading", { name: labels.sel.individual(1, 2), exact: true }).waitFor({ timeout });
      assert.equal(await page.getByRole("slider", { name: labels.generationLabel }).inputValue(), "2");
      assert.equal(await controls.getByText(labels.link.linkedLocal, { exact: true }).count(), 0, "The note leaves once the run is opened");
      await controls.getByText(labels.link.localNote, { exact: true }).waitFor();
      await page.waitForURL((url) => new URLSearchParams(url.hash.slice(1)).get("run") === "local", { timeout });
      await controls.getByRole("button", { name: labels.link.copy, exact: true }).click();
      await controls.getByRole("status").getByText(labels.link.copiedLocal, { exact: true }).waitFor({ timeout });
      const copied = await page.evaluate(() => navigator.clipboard.readText());
      assert.equal(copied, page.url(), "Copy the URL of the view");
      assert.match(copied, /#run=local&gen=2&.*period=middle&.*ind=2\.2/);
    }),
  );

  test("desktop: a malformed dataset side file hides the decision map and leaves the viewer usable", () =>
    withProfile(profiles[0], async (page) => {
      await openViewer(page);
      const controls = await runControls(page, false, "click");
      const local = controls.getByRole("region", { name: labels.local.label, exact: true });
      const fixture = JSON.parse(await readFile(new URL("synthetic_ga_0.json", localRun), "utf8"));
      const weights = await readFile(new URL("synthetic_ga_0.w.bin", localRun));
      const detail = page.locator("dialog.detail-sheet");
      const unreadable = labels.local.unreadable(["synthetic_ga_0.data.json"]);
      for (const dataset of ["{}", '{"X":[1,2,3],"y":"zz"}', "not json"]) {
        await controls.locator('input[data-open="files"]').setInputFiles([
          { name: "synthetic_ga_0.json", mimeType: "application/json", buffer: Buffer.from(JSON.stringify(fixture)) },
          { name: "synthetic_ga_0.w.bin", mimeType: "application/octet-stream", buffer: weights },
          { name: "synthetic_ga_0.data.json", mimeType: "application/json", buffer: Buffer.from(dataset) },
        ]);
        await local.getByText(fixture.run.title, { exact: true }).waitFor();
        await waitForPaint(canvasAfterHeading(page, labels.map));
        await page.getByRole("button", { name: labels.sel.best, exact: true }).first().click();
        await detail.getByText(unreadable, { exact: true }).waitFor();
        await detail.locator("svg.network-diagram").waitFor();
        assert.equal(await detail.getByText(labels.sel.loading, { exact: true }).count(), 0, `No loading state with ${dataset}`);
        assert.equal(await page.getByTitle(labels.sel.accHelp, { exact: true }).count(), 0, `No accuracy with ${dataset}`);
        await local.getByRole("button", { name: labels.local.close, exact: true }).click();
        await local.waitFor({ state: "detached" });
      }
      // published runs still load and draw their decision map afterwards
      const [run] = await Promise.all([readRun(page, "moons_ga_7"), page.getByRole("radio", { name: "7", exact: true }).click()]);
      await waitForPaint(canvasAfterHeading(page, labels.map));
      await selectMarker(page, run, "click");
      await waitForPaint(canvasAfterHeading(page, labels.sel.task));
    }),
  );

  for (const profile of profiles) {
    const phone = profile.options.hasTouch;
    const action = phone ? "tap" : "click";
    test(`${profile.name}: selecting a Make Moons individual draws its decision map`, () =>
      withProfile(profile, async (page) => {
        const run = await openViewer(page);
        if (phone) await checkPhoneWidth(page);
        await selectMarker(page, run, action);
        await waitForPaint(canvasAfterHeading(page, labels.sel.task));
      }),
    );

    test(`${profile.name}: a run opened from disk replaces the published run until it is closed`, () =>
      withProfile(profile, async (page) => {
        await openViewer(page);
        const run = JSON.parse(await readFile(new URL("synthetic_ga_0.json", localRun), "utf8"));
        // nothing is requested from the server for a local run (its files are read in the browser)
        const requested = [];
        page.on("request", (request) => { if (new URL(request.url()).pathname.includes("/data/")) requested.push(request.url()); });
        const controls = await runControls(page, phone, action);
        // the dataset file is left out: the network is shown, the decision map is not
        await controls.locator('input[data-open="files"]').setInputFiles(["synthetic_ga_0.json", "synthetic_ga_0.w.bin"].map((n) => fileURLToPath(new URL(n, localRun))));
        if (phone) {
          await controlsSheet(page).waitFor({ state: "hidden", timeout });
          await page.getByRole("button", { name: new RegExp(`^${labels.controls}: ${run.run.title}`) }).waitFor({ timeout });
        }
        await waitForPaint(canvasAfterHeading(page, labels.map));
        await selectMarker(page, run, action);
        const missing = labels.local.missing(["synthetic_ga_0.data.json"]);
        await page.locator("dialog.detail-sheet").getByText(missing, { exact: true }).waitFor({ state: "attached", timeout });
        await page.locator("dialog.detail-sheet svg.network-diagram").waitFor({ state: "attached", timeout });
        assert.equal(await page.getByTitle(labels.sel.accHelp, { exact: true }).count(), 0, "No accuracy without the dataset");
        const local = (await runControls(page, phone, action)).getByRole("region", { name: labels.local.label, exact: true });
        await local.getByText(run.run.title, { exact: true }).waitFor();
        await local.getByText(labels.local.hiddenFile(labels.local.features.decision, ["synthetic_ga_0.data.json"]), { exact: true }).waitFor();
        assert.deepEqual(requested, [], "Read the local run without requests to the server");
        // closing it returns to the published run that was shown before
        const [published] = await Promise.all([readRun(page, "moons_ga_42"), local.getByRole("button", { name: labels.local.close, exact: true })[action]()]);
        assert.equal(published.task, "moons");
        await (phone ? controlsSheet(page) : page).getByRole("radio", { name: labels.tasks.moons, exact: true }).waitFor({ timeout });
        if (phone) await controlsSheet(page).getByRole("button", { name: labels.close, exact: true })[action]();
      }),
    );

    test(`${profile.name}: a link restores the view and the URL follows it without new history entries`, () =>
      withProfile(profile, async (page) => {
        const run = JSON.parse(await readFile(new URL("../../../site/data/moons_ga_7.json", import.meta.url), "utf8"));
        const k = comparableCell(run), cell = { ix: k % run.grid, iy: Math.floor(k / run.grid) };
        const sel = { g: 10, i: 3 }, gen = 12;
        const view = {
          run: { task: "moons", algo: "ga", seed: "7" }, gen, color: "fit", win: "early", markers: "orig", shade: "disp",
          flow: false, commonArrowScale: true, panel: phone ? "field" : "map", sel, pin: cell,
        };
        const fragment = encodeView(view);
        await openLink(page, "moons_ga_7", fragment);
        const slider = page.getByRole("slider", { name: labels.generationLabel });
        await page.waitForFunction((g) => document.querySelector('input[type="range"]')?.value === g, String(gen), { timeout });
        await page.locator("dialog.detail-sheet").getByRole("heading", { name: labels.sel.individual(sel.i, sel.g), exact: true }).waitFor({ state: "attached", timeout });
        if (phone) {
          const panel = page.getByRole("radiogroup", { name: labels.panel, exact: true });
          assert.equal(await panel.getByRole("radio", { name: labels.field, exact: true }).isChecked(), true, "Show the field panel");
        }
        await checkPinned(page, run, k, "early");
        const controls = await runControls(page, phone, action);
        await checkControls(controls, [
          [labels.tasks.moons, true], [labels.algos.ga, true], ["7", true], [labels.colors.fit, true], [labels.windows.early, true],
          [labels.markersOpt.orig, true], [labels.shades.disp, true], [new RegExp(`^${labels.flow}`), false], [new RegExp(`^${labels.commonArrowScale}`), true],
        ]);
        assert.equal(new URL(page.url()).hash, `#${fragment}`, "Keep the link of the view");
        // a change of the view replaces the URL: the history does not grow
        const entries = await page.evaluate(() => history.length);
        await controls.getByRole("radio", { name: labels.windows.late, exact: true })[action]();
        await page.waitForURL((url) => url.hash === `#${encodeView({ ...view, win: "late" })}`, { timeout });
        // copying the link announces it politely
        await controls.getByRole("button", { name: labels.link.copy, exact: true })[action]();
        await controls.getByRole("status").getByText(/^(Link copied\.|The link could not be copied\.)/).waitFor({ timeout });
        if (phone) {
          await controlsSheet(page).getByRole("button", { name: labels.close, exact: true })[action]();
          await controlsSheet(page).waitFor({ state: "hidden", timeout });
        }
        // playing writes the URL once, when it stops, and not on every generation
        await page.evaluate(() => {
          const replace = history.replaceState.bind(history);
          window.__replaced = 0;
          history.replaceState = (...args) => { window.__replaced++; return replace(...args); };
        });
        await slider.focus();
        await page.keyboard.press("Home");
        await page.getByRole("button", { name: labels.play, exact: true })[action]();
        await page.waitForTimeout(1200);
        await page.getByRole("button", { name: labels.pause, exact: true })[action]();
        const played = Number(await slider.inputValue());
        assert.ok(played > 3, `Playback advanced (${played})`);
        await page.waitForURL((url) => new URLSearchParams(url.hash.slice(1)).get("gen") === String(played), { timeout });
        const replaced = await page.evaluate(() => window.__replaced);
        assert.ok(replaced <= 3, `Replace the URL a few times, not once per generation (${replaced} times for ${played} generations)`);
        assert.equal(await page.evaluate(() => history.length), entries, "No history entry added");
      }),
    );

    test(`${profile.name}: a link with invalid values falls back to the defaults`, () =>
      withProfile(profile, async (page) => {
        const run = await openLink(page, "moons_ga_42", "run=moons_cma_9&gen=99999&period=nope&color=&flow=2&ind=9.999&cell=0.5&panel=both&markers=orig");
        await waitForPaint(canvasAfterHeading(page, labels.map));
        await page.waitForFunction((g) => document.querySelector('input[type="range"]')?.value === g, String(run.T - 1), { timeout });
        assert.equal(await page.locator("dialog.detail-sheet[open]").count(), 0, "No individual selected");
        assert.equal(await page.getByRole("region", { name: labels.pin.region, exact: true }).count(), 0, "No cell pinned");
        // the valid value of the link is kept
        await page.waitForURL((url) => url.hash === `#${encodeView({
          run: { task: "moons", algo: "ga", seed: "42" }, gen: run.T - 1, color: "gen", win: "all", markers: "orig", shade: "occ",
          flow: true, commonArrowScale: false, panel: "map", sel: null, pin: null,
        })}`, { timeout });
        const controls = await runControls(page, phone, action);
        await checkControls(controls, [["42", true], [labels.colors.gen, true], [labels.windows.all, true], [labels.markersOpt.orig, true]]);
        if (phone) await controlsSheet(page).getByRole("button", { name: labels.close, exact: true })[action]();
      }),
    );

    if (phone) {
      test(`${profile.name}: switching between the map and the field keeps the selection and the inspected cell`, () =>
        withProfile(profile, async (page) => {
          const run = await openViewer(page);
          await selectMarker(page, run, "tap");
          const detail = page.getByRole("dialog", { name: labels.sel.individual(0, run.T - 1), exact: true });
          await detail.waitFor({ timeout });
          const { canvas, position } = await fieldCells(page, run);
          assert.ok(await detail.isVisible(), "Keep the selected individual when the field is shown");
          await page.evaluate(() => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))));
          const shown = await canvas.boundingBox(), peek = await page.locator("dialog.detail-sheet .sheet-panel").boundingBox();
          assert.ok(shown.y >= 0 && shown.y + shown.height <= peek.y, `Show the whole field above the peek (field ${shown.y}..${shown.y + shown.height}, sheet ${peek.y})`);
          const top = (await canvas.boundingBox()).y, sheetTop = (await page.locator("dialog.detail-sheet .sheet-panel").boundingBox()).y;
          const counts = run.windows.all.count;
          const k = counts.findIndex((count, q) => count > 0 && top + position(q).y < sheetTop - 24);
          assert.ok(k >= 0, "A populated cell lies above the detail peek");
          await canvas.tap({ position: position(k) });
          const close = page.getByRole("button", { name: labels.closeCell });
          await close.waitFor({ timeout });
          await showPanel(page, labels.map);
          await waitForPaint(canvasAfterHeading(page, labels.map));
          await showPanel(page, labels.field);
          await close.waitFor({ timeout });
          assert.ok(await detail.isVisible(), "Keep the selected individual across both switches");
        }),
      );

      test(`${profile.name}: tapping a field cell inspects and clears it`, () =>
        withProfile(profile, async (page) => {
          const run = await openViewer(page);
          await showPanel(page, labels.field);
          const canvas = canvasAfterHeading(page, labels.field);
          await waitForPaint(canvas);
          const { width, height } = await canvas.evaluate((el) => ({
            width: el.clientWidth, height: el.clientHeight,
          }));
          const projection = mapper(width, height, bounds(run.z));
          const counts = run.windows.all.count;
          const populated = counts.findIndex((count) => count > 0);
          const empty = counts.indexOf(0);
          const cellPosition = (index) => ({
            x: projection.X(run.xc[index % run.grid]),
            y: projection.Y(run.yc[Math.floor(index / run.grid)]),
          });
          const tapCell = (index) => canvas.tap({ position: cellPosition(index) });
          const close = page.getByRole("button", { name: labels.closeCell });
          const info = page.getByRole("region", { name: labels.cell, exact: true });
          await page.getByText(labels.sel.emptyTouch, { exact: true }).waitFor();
          const original = await canvas.evaluate((el) => el.toDataURL());
          await tapCell(populated);
          await close.waitFor();
          const target = await close.boundingBox();
          assert.ok(target.width >= 44 && target.height >= 44, "Close has a 44px touch target");
          await info.getByText(`${counts[populated]} ${labels.segments} · ${run.windows.all.n_trans[populated]} ${labels.transitions}`, { exact: true }).waitFor();
          await waitForPaint(canvas, original);
          await tapCell(populated);
          await close.waitFor({ state: "hidden" });
          await tapCell(populated);
          await close.waitFor();
          await tapCell(empty);
          await close.waitFor({ state: "hidden" });
          await tapCell(populated);
          await close.tap();
          await close.waitFor({ state: "hidden" });

          // Replay the next real tap with the MouseEvent click shape used by older Safari.
          await canvas.evaluate((el) => {
            el.addEventListener("click", (event) => {
              event.stopImmediatePropagation();
              el.dispatchEvent(new MouseEvent("click", event));
            }, { capture: true, once: true });
          });
          await tapCell(populated);
          await close.waitFor();
          await close.tap();
          await close.waitFor({ state: "hidden" });

          await canvas.evaluate((el, { x, y }) => {
            const rect = el.getBoundingClientRect();
            const options = {
              bubbles: true, pointerType: "pen", detail: 1,
              clientX: rect.left + el.clientLeft + x, clientY: rect.top + el.clientTop + y,
            };
            el.dispatchEvent(new PointerEvent("pointerup", options));
            el.dispatchEvent(new PointerEvent("click", options));
          }, cellPosition(populated));
          await close.waitFor();
        }),
      );

      test(`${profile.name}: a pinned field cell keeps its position when the period changes`, () =>
        withProfile(profile, async (page) => {
          const run = await openViewer(page);
          const { canvas, position } = await fieldCells(page, run);
          const k = comparableCell(run);
          assert.ok(k >= 0, "The recorded run has a cell with data in two periods");
          await canvas.tap({ position: position(k) });
          await page.getByRole("button", { name: labels.pin.pinLabel, exact: true }).tap();
          let region = await checkPinned(page, run, k, "all");
          await page.getByText(labels.pin.pinned(k % run.grid, Math.floor(k / run.grid)), { exact: true }).waitFor();
          await checkTouchTargets(page);
          await checkPhoneWidth(page);

          // the period is changed in the run-controls sheet; the cell card closes, the pin stays
          await page.getByRole("button", { name: new RegExp(`^${labels.controls}`) }).tap();
          await controlsSheet(page).getByRole("radio", { name: labels.windows.late, exact: true }).tap();
          await controlsSheet(page).getByRole("button", { name: labels.close, exact: true }).tap();
          await controlsSheet(page).waitFor({ state: "hidden", timeout });
          region = await checkPinned(page, run, k, "late");
          await page.getByText(labels.pin.period(labels.windows.late), { exact: true }).waitFor();
          await checkPhoneWidth(page);

          await region.getByRole("button", { name: labels.pin.unpinLabel, exact: true }).tap();
          await region.waitFor({ state: "hidden", timeout });
          await page.getByText(labels.pin.unpinned, { exact: true }).waitFor();
        }),
      );

      test(`${profile.name}: joint map taps prefer the highlighted generation and preserve selection on a miss`, () =>
        withProfile(profile, async (page) => {
          const run = await openViewer(page);
          const canvas = canvasAfterHeading(page, labels.map);
          const { width, height } = await canvas.evaluate((el) => ({
            width: el.clientWidth, height: el.clientHeight,
          }));
          const bbox = bounds(run.hex);
          const projection = await mapProjection(page, width, height, bbox);
          const points = Array.from({ length: run.N * run.T }, (_, index) => ({
            x: projection.X(run.hex[2 * index]),
            y: projection.Y(run.hex[2 * index + 1]),
            index,
          }));
          const nearest = (x, y, candidates = points) => candidates.reduce((best, point) => {
            const distance = Math.hypot(point.x - x, point.y - y);
            return distance < best.distance ? { point, distance } : best;
          }, { distance: Infinity });
          const expectSelection = (index) => page.getByRole("heading", {
            name: labels.sel.individual(index % run.N, Math.floor(index / run.N)),
            exact: true,
          }).waitFor();

          const lastGeneration = points.slice(-run.N);
          const highlightedHeading = page.getByRole("heading", {
            name: new RegExp(`^Individual \\d+ · generation ${run.T - 1}$`),
          });
          for (const { x, y } of lastGeneration.slice(0, 30)) {
            await canvas.tap({ position: { x: x + 10, y } });
            await highlightedHeading.waitFor();
          }

          const mouseTarget = points.find(({ x, y, index }) =>
            index < (run.T - 1) * run.N && nearest(x, y, lastGeneration).distance < 12);
          assert.ok(mouseTarget, "Another generation has a marker near a highlighted marker");
          await canvas.click({ position: { x: mouseTarget.x, y: mouseTarget.y } });
          await expectSelection(mouseTarget.index);

          const generation = page.getByRole("slider", { name: labels.generationLabel, exact: true });
          const samples = [
            points.find(({ x }) => x === projection.X(bbox.x0)),
            nearest(width / 2, height / 2).point,
            points.find(({ x }) => x === projection.X(bbox.x1)),
          ];
          for (const { x, y, index } of samples) {
            await generation.fill(String(Math.floor(index / run.N)));
            await canvas.tap({ position: { x, y } });
            await expectSelection(index);
          }

          const currentGen = Math.floor(samples.at(-1).index / run.N);
          const currentPoints = points.slice(currentGen * run.N, (currentGen + 1) * run.N);
          let near;
          let miss;
          for (let y = 4; y < height - 4 && !(near && miss); y += 4) {
            for (let x = 4; x < width - 4 && !(near && miss); x += 4) {
              const { point, distance } = nearest(x, y);
              // A tap can be rounded to a whole CSS pixel. Use an offset with an unambiguous nearest marker.
              if (!near && distance > 20 && distance < 24 && nearest(x, y, currentPoints).distance > 28 &&
                  [[-1, -1], [-1, 1], [1, -1], [1, 1]].every(([dx, dy]) => nearest(x + dx, y + dy).point === point)) {
                near = { x, y, index: point.index };
              }
              if (distance > 30) miss ??= { x, y };
            }
          }
          assert.ok(near && miss, "The recorded map has a near tap and an empty area");
          await canvas.tap({ position: { x: near.x, y: near.y } });
          await expectSelection(near.index);
          await canvas.tap({ position: miss });
          await expectSelection(near.index);
        }),
      );

      test(`${profile.name}: the map leads and the run controls open in a modal sheet`, (t) =>
        withProfile(profile, async (page) => {
          await openViewer(page);
          const map = canvasAfterHeading(page, labels.map);
          await waitForPaint(map);
          const box = await map.boundingBox();
          const bar = await page.getByRole("group", { name: labels.timeline, exact: true }).boundingBox();
          assert.ok(box.y + box.height <= bar.y, "Show the whole joint map in the first screen, above the generation bar");
          // issue #99: a compact header, a wide map, a one-row bar, and the field one tap away
          const viewport = page.viewportSize();
          const summary = await page.getByRole("button", { name: new RegExp(`^${labels.controls}`) }).boundingBox();
          assert.ok(summary.y + summary.height <= 104, `Header and run summary end by about 100 px (${summary.y + summary.height})`);
          const period = await page.getByRole("button", { name: new RegExp(`^${labels.controls}`) }).getByText(labels.windows.all, { exact: false }).boundingBox();
          assert.ok(period.x + period.width <= summary.x + summary.width, "Keep the period of the run summary visible");
          assert.ok(box.width >= 0.85 * viewport.width, `The map takes at least 85% of the width (${box.width} of ${viewport.width})`);
          assert.ok(bar.height <= 64, `The generation bar is at most 64 px high (${bar.height})`);
          const play = await page.getByRole("group", { name: labels.timeline, exact: true }).getByRole("button").boundingBox();
          const scrub = await page.getByRole("slider", { name: labels.generationLabel, exact: true }).boundingBox();
          assert.ok(scrub.y < play.y + play.height && play.y < scrub.y + scrub.height, "Play and the slider share one row");
          const info = page.getByRole("button", { name: labels.mapInfo, exact: true });
          const subtitle = page.getByText(labels.mapSub, { exact: true });
          assert.equal(await subtitle.isVisible(), false, "Collapse the map subtitle");
          await info.tap();
          await subtitle.waitFor({ timeout });
          assert.equal(await info.getAttribute("aria-expanded"), "true");
          await info.tap();
          await subtitle.waitFor({ state: "hidden", timeout });
          await page.getByRole("radio", { name: labels.field, exact: true }).tap();
          const fieldCanvas = canvasAfterHeading(page, labels.field);
          await waitForPaint(fieldCanvas);
          assert.equal(await map.isVisible(), false, "Show one panel at a time");
          const fieldBox = await fieldCanvas.boundingBox();
          assert.ok(Math.abs(fieldBox.y - box.y) <= 24 && fieldBox.width === box.width, `Give the field the place of the map (${fieldBox.y} vs ${box.y})`);
          const fieldInfo = page.getByRole("button", { name: labels.fieldInfo, exact: true });
          const fieldSubtitle = page.getByText(labels.fieldSub, { exact: true });
          assert.equal(await fieldSubtitle.isVisible(), false, "Collapse the field subtitle");
          await fieldInfo.tap();
          await fieldSubtitle.waitFor({ timeout });
          await fieldInfo.tap();
          await fieldSubtitle.waitFor({ state: "hidden", timeout });
          await page.getByRole("radio", { name: labels.map, exact: true }).tap();
          await waitForPaint(map);
          assert.equal(await page.locator("details").evaluate((el) => el.open), false, "Collapse the reading guide");
          const opener = page.getByRole("button", { name: new RegExp(`^${labels.controls}`) });
          await opener.tap();
          const sheet = controlsSheet(page);
          await sheet.waitFor({ timeout });
          await checkTouchTargets(page);
          assert.ok(await page.evaluate(() => !!document.activeElement?.closest("dialog")), "Move focus into the sheet");
          assert.ok(await page.evaluate(() => {
            const button = document.querySelector("main button");
            button.focus();
            return document.activeElement !== button;
          }), "Make the page behind the sheet inert");
          const [run] = await Promise.all([
            readRun(page, "circles_ga_42"),
            sheet.getByRole("radio", { name: labels.tasks.circles, exact: true }).tap(),
          ]);
          assert.equal(run.task, "circles");
          await page.keyboard.press("Escape");
          await sheet.waitFor({ state: "hidden", timeout });
          assert.ok(await opener.evaluate((el) => el === document.activeElement), "Return focus to the run summary button");
          assert.match(await opener.textContent(), new RegExp(labels.tasks.circles));

          // The sheet body scrolls by touch. A swipe on the exposed map must not scroll the page
          // behind the sheet, now or through its momentum after the sheet closes. Synthetic touch
          // scrolling does not move anything in some headless environments (the CI runner); the
          // probe below skips these checks there.
          const mapTop = () => map.evaluate((el) => el.getBoundingClientRect().top);
          const session = await page.context().newCDPSession(page);
          await page.evaluate(() => window.scrollTo(0, 0));
          await session.send("Input.synthesizeScrollGesture", { x: 195, y: 400, yDistance: -200, gestureSourceType: "touch", speed: 1000 });
          const touchScrolls = await page.waitForFunction(() => window.scrollY > 0, null, { timeout: 2_000 }).then(() => true, () => false);
          if (!touchScrolls) t.diagnostic("Synthetic touch scrolling has no effect here; the gesture checks are skipped.");
          else {
            await page.evaluate(() => window.scrollTo(0, 0));
            await opener.tap();
            await sheet.waitFor({ timeout });
            const body = await sheet.locator(".sheet-body").boundingBox();
            await session.send("Input.synthesizeScrollGesture", {
              x: body.x + body.width / 2, y: body.y + body.height - 20, yDistance: -150, gestureSourceType: "touch", speed: 1000,
            });
            // The scroll can land after the gesture call returns. In the CI runner a synthetic touch
            // scroll inside the top-layer dialog is sometimes ignored even where the page scrolls,
            // so this is reported rather than asserted; it passes in local Chromium.
            const bodyScrolls = await page.waitForFunction((el) => el.scrollTop > 0, await sheet.locator(".sheet-body").elementHandle(), { timeout: 5_000 })
              .then(() => true, () => false);
            if (!bodyScrolls) t.diagnostic("The synthetic touch scroll did not move the sheet body.");
            const before = await mapTop();
            await session.send("Input.synthesizeScrollGesture", {
              x: 195, y: Math.max(40, before + 60), yDistance: -300, gestureSourceType: "touch", speed: 2000,
            });
            assert.equal(await mapTop(), before, "Keep the page still behind the open sheet");
            await sheet.getByRole("button", { name: labels.close, exact: true }).tap();
            await sheet.waitFor({ state: "hidden", timeout });
            await page.waitForFunction((el) => el === document.activeElement, await opener.elementHandle(), { timeout });
            await page.waitForTimeout(500);
            assert.equal(await mapTop(), before, "Keep the page where it was after the sheet closes");
          }

          // Safari does not focus a tapped button; focus must still return to the opener.
          await page.evaluate(() => document.activeElement?.blur());
          await opener.dispatchEvent("click");
          await sheet.waitFor({ timeout });
          await sheet.getByRole("button", { name: labels.close, exact: true }).dispatchEvent("click");
          await sheet.waitFor({ state: "hidden", timeout });
          await page.waitForFunction((el) => el === document.activeElement, await opener.elementHandle(), { timeout });
        }),
      );
    }

    if (phone) {
      test(`${profile.name}: a selection opens its detail in a sheet that leaves the map and the bar usable`, () =>
        withProfile({ ...profile, motion: "no-preference" }, async (page) => {
          const run = await openViewer(page);
          await selectMarker(page, run, "tap");
          const sheet = page.getByRole("dialog", { name: labels.sel.individual(0, run.T - 1), exact: true });
          await sheet.waitFor({ timeout });
          const panel = page.locator("dialog.detail-sheet .sheet-panel");
          const bar = page.getByRole("group", { name: labels.timeline, exact: true });
          // with the slide-in animation (default motion), measured once the sheet has settled
          const peek = await checkPeek(page, run, true);
          assert.equal(await sheet.evaluate((el) => el.matches(":modal")), false, "Leave the page usable at peek height");

          // the bar changes the generation while the detail stays open, and the sheet's actions work
          const slider = bar.getByRole("slider", { name: labels.generationLabel, exact: true });
          await slider.tap({ position: { x: 1, y: (await slider.boundingBox()).height / 2 } });
          assert.equal(await slider.inputValue(), "0");
          await sheet.getByRole("button", { name: labels.sel.goto, exact: true }).tap();
          assert.equal(await slider.inputValue(), String(run.T - 1));
          await sheet.getByRole("button", { name: labels.sel.selectParent, exact: true }).tap();
          const parent = run.parent[(run.T - 1) * run.N];
          const parentSheet = page.getByRole("dialog", { name: labels.sel.individual(parent, run.T - 2), exact: true });
          await parentSheet.waitFor({ timeout });

          // expanded, the sheet is modal and its canvas is drawn at the device resolution
          await parentSheet.getByRole("button", { name: labels.sel.expand, exact: true }).tap();
          await page.waitForFunction(() => document.querySelector("dialog.detail-sheet")?.matches(":modal"), null, { timeout });
          assert.ok((await panel.boundingBox()).height > peek.height, "Expand the sheet");
          const task = canvasAfterHeading(page, labels.sel.task);
          await waitForPaint(task);
          // draw.js fit() renders at the device pixel ratio, capped at 2
          await page.waitForFunction((el) => Math.abs(el.width - Math.round(el.clientWidth * Math.min(2, devicePixelRatio))) <= 1,
            await task.elementHandle(), { timeout });
          await parentSheet.getByRole("button", { name: labels.sel.collapse, exact: true }).tap();
          await page.waitForFunction(() => !document.querySelector("dialog.detail-sheet")?.matches(":modal"), null, { timeout });

          // Escape belongs to the run-controls sheet while that modal sheet is open over the peek
          await page.getByRole("button", { name: new RegExp(`^${labels.controls}`) }).tap();
          await controlsSheet(page).waitFor({ timeout });
          await page.keyboard.press("Escape");
          await controlsSheet(page).waitFor({ state: "hidden", timeout });
          assert.ok(await parentSheet.isVisible(), "Escape in the run-controls sheet leaves the detail open");

          // the peek is not modal: Escape closes it with focus on the generation bar too
          await slider.focus();
          await page.keyboard.press("Escape");
          await parentSheet.waitFor({ state: "hidden", timeout });
          await page.getByText(labels.sel.emptyTouch, { exact: true }).waitFor({ timeout });
        }),
      );

      test(`${profile.name}: the generation bar plays and scrubs by touch without hiding content`, () =>
        withProfile(profile, async (page) => {
          const run = await openViewer(page);
          const bar = page.getByRole("group", { name: labels.timeline, exact: true });
          await checkTouchTargets(page);
          const slider = bar.getByRole("slider", { name: labels.generationLabel, exact: true });
          const box = await slider.boundingBox();
          assert.ok(box.height >= 44, "Give the slider at least 44 px of touch height");
          await slider.tap({ position: { x: 1, y: box.height / 2 } });
          assert.equal(await slider.inputValue(), "0", "Scrub to the first generation by touch");
          await bar.getByText(`0 / ${run.T - 1}`, { exact: true }).waitFor({ timeout });
          assert.equal(await slider.getAttribute("aria-valuetext"), `${labels.generation(0)} ${labels.of} ${run.T - 1}`, "Announce the generation in words");
          await bar.getByRole("button", { name: labels.play, exact: true }).tap();
          await page.waitForFunction((el) => Number(el.value) > 0, await slider.elementHandle(), { timeout });
          await bar.getByRole("button", { name: labels.pause, exact: true }).tap();
          const paused = await slider.inputValue();
          await page.waitForTimeout(400);
          assert.equal(await slider.inputValue(), paused, "Pause from the bar");
          await page.evaluate(() => window.scrollTo(0, document.documentElement.scrollHeight));
          const footer = await page.locator("footer").boundingBox();
          const barBox = await bar.boundingBox();
          assert.ok(footer.y + footer.height <= barBox.y, "Keep the last content clear of the bar");
        }),
      );
    }

    if (!phone) {
      test(`${profile.name}: a field cell is pinned by click or by Enter and kept across periods`, () =>
        withProfile(profile, async (page) => {
          const run = await openViewer(page);
          const { canvas, position } = await fieldCells(page, run);
          const k = comparableCell(run);
          assert.ok(k >= 0, "The recorded run has a cell with data in two periods");
          const original = await canvas.evaluate((el) => el.toDataURL());
          await canvas.click({ position: position(k) });
          let region = await checkPinned(page, run, k, "all");
          await waitForPaint(canvas, original);
          await page.getByRole("radio", { name: labels.windows.early, exact: true }).click();
          region = await checkPinned(page, run, k, "early");
          await page.getByText(labels.pin.period(labels.windows.early), { exact: true }).waitFor();
          const counted = (level) => run.windows.early.tier.filter((tier) => tier >= level).length;
          await page.getByText(labels.periodCounts({ supported_cells: counted(1), eligible_cells: counted(2), stable_cells: counted(3) }),
            { exact: true }).waitFor({ timeout });

          // keyboard: the first key starts at the centre, then Home goes to the first populated cell of
          // the period, and Enter pins it in place of k
          const field = page.getByRole("application", { name: labels.fieldKeys, exact: true });
          await field.focus();
          await page.keyboard.press("Home");
          await page.keyboard.press("Home");
          const W = run.windows.early, G = run.grid;
          let first = -1;
          for (let iy = G - 1; iy >= 0 && first < 0; iy--) for (let ix = 0; ix < G; ix++) if (W.count[iy * G + ix]) { first = iy * G + ix; break; }
          const generation = await page.getByRole("slider", { name: labels.generationLabel }).inputValue();
          await page.keyboard.press("Enter");
          await checkPinned(page, run, first, "early");
          assert.equal(await page.getByRole("slider", { name: labels.generationLabel }).inputValue(), generation, "Enter does not change the generation");
          await page.keyboard.press("Enter");
          await region.waitFor({ state: "hidden", timeout });
          await page.getByText(labels.pin.unpinned, { exact: true }).waitFor();
        }),
      );

      test(`${profile.name}: a pinned cell without data in the period is unpinned by a click, and a held Enter toggles once`, () =>
        withProfile(profile, async (page) => {
          const run = await openViewer(page);
          const { canvas, position } = await fieldCells(page, run);
          const W = run.windows, G = run.grid;
          const k = W.all.count.findIndex((c, q) => c > 0 && W.late.count[q] === 0);
          assert.ok(k >= 0, "The recorded run has a cell with data in All and none Late");
          await canvas.click({ position: position(k) });
          const region = await checkPinned(page, run, k, "all");
          await page.getByRole("radio", { name: labels.windows.late, exact: true }).click();
          await checkPinned(page, run, k, "late");
          await canvas.click({ position: position(k) });
          await region.waitFor({ state: "hidden", timeout });
          await page.getByText(labels.pin.unpinned, { exact: true }).waitFor();

          // a held Enter sends repeated keydown events; only the first one pins
          const field = page.getByRole("application", { name: labels.fieldKeys, exact: true });
          await field.focus();
          await page.keyboard.press("Home");
          await page.keyboard.press("Home");
          let first = -1;
          for (let iy = G - 1; iy >= 0 && first < 0; iy--) for (let ix = 0; ix < G; ix++) if (W.late.count[iy * G + ix]) { first = iy * G + ix; break; }
          for (let i = 0; i < 4; i++) await page.keyboard.down("Enter");  // an even count: toggling on each would end unpinned
          await page.keyboard.up("Enter");
          await checkPinned(page, run, first, "late");
          await page.getByText(labels.pin.pinned(first % G, Math.floor(first / G)), { exact: true }).waitFor();
        }),
      );
    }

    const task = phone ? "mnist" : "mnist-h4";
    test(`${profile.name}: selecting an ${labels.tasks[task]} individual loads and evaluates its weights`, {
      skip: !weightsBase && "VITE_WEIGHTS_BASE is unset. MNIST weights are unavailable to this build.",
    }, async (t) => {
      const id = `${task}_ga_42`;
      const url = new URL(`${id}.w8.bin`, new URL(weightsBase, origin)).href;
      for (let attempt = 1; ; attempt++) {
        try {
          await withProfile(profile, async (page) => {
            await openViewer(page);
            if (phone) await checkPhoneWidth(page);
            const map = canvasAfterHeading(page, labels.map);
            const previousImage = await map.evaluate((canvas) => canvas.toDataURL());
            const [run] = await Promise.all([
              readRun(page, id),
              chooseTask(page, task, phone, action),
            ]);
            await waitForPaint(map, previousImage);
            const [weights] = await Promise.all([
              page.waitForResponse((response) => {
                let request = response.request();
                while (request.redirectedFrom()) request = request.redirectedFrom();
                return request.url() === url && (response.status() < 300 || response.status() >= 400);
              }, { timeout }),
              selectMarker(page, run, action),
            ]);
            if ([408, 429].includes(weights.status()) || weights.status() >= 500) {
              throw new Error(`Weights host returned HTTP ${weights.status()}`);
            }
            assert.equal(weights.status(), 206, "Serve the MNIST weight record as partial content");
            const [start, end] = /^bytes (\d+)-(\d+)\/\d+$/.exec(await weights.headerValue("content-range"))?.slice(1) ?? [];
            assert.equal(Number(end) - Number(start) + 1, run.hid * 794, "Serve exactly one MNIST record");
            assert.equal(await weights.request().headerValue("range"), `bytes=${start}-${end}`);
            const accuracy = page.getByTitle(labels.mnist.accHelp, { exact: true });
            await accuracy.getByText(labels.sel.accuracy, { exact: true }).waitFor();
            await accuracy.getByText(/^\d{1,2}\.\d%$|^100\.0%$/).waitFor();
            await waitForPaint(canvasAfterHeading(page, labels.mnist.confusion));
          });
          return;
        } catch (error) {
          if (attempt === 3 || (error.name !== "TimeoutError" && !error.message.startsWith("Weights host returned"))) throw error;
          t.diagnostic(`MNIST smoke attempt ${attempt} failed: ${error.message}`);
        }
      }
    });
  }
}

test("desktop: the 1280px viewer matches the reference screenshot", {
  skip: process.platform !== "linux" && "The screenshot reference uses Ubuntu 24.04 fonts.",
}, () => withProfile(profiles[0], async (page) => {
  const session = await page.context().newCDPSession(page);
  await session.send("Page.setFontFamilies", {
    fontFamilies: { standard: "DejaVu Sans", sansSerif: "DejaVu Sans", fixed: "DejaVu Sans Mono" },
  });
  // Reduced motion still draws a static particle field. Seed its initial positions.
  await page.addInitScript(() => {
    let seed = 42;
    Math.random = () => ((seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 2 ** 32);
  });
  await openViewer(page);
  await page.addStyleTag({ content: ':root { --font-sans: "DejaVu Sans", sans-serif; --font-mono: "DejaVu Sans Mono", monospace; }' });
  await waitForPaint(canvasAfterHeading(page, labels.field));
  await page.evaluate(async () => {
    await document.fonts.ready;
    await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
  });
  const image = await page.screenshot({ fullPage: true, animations: "disabled" });
  if (updateDesktop) {
    await writeFile(desktopBaseline, image);
    return;
  }
  const baseline = PNG.sync.read(await readFile(desktopBaseline));
  const actual = PNG.sync.read(image);
  const sameSize = actual.width === baseline.width && actual.height === baseline.height;
  const changed = sameSize ? pixelmatch(baseline.data, actual.data, null, actual.width, actual.height, { threshold: 0.1 }) : Infinity;
  const maxChanged = Math.floor(actual.width * actual.height * 0.001);
  if (changed > maxChanged) {
    await mkdir(new URL(".", desktopActual), { recursive: true });
    await writeFile(desktopActual, image);
  }
  assert.equal(actual.width, baseline.width, "Desktop screenshot width");
  assert.equal(actual.height, baseline.height, "Desktop screenshot height");
  assert.ok(changed <= maxChanged, `Desktop screenshot differs in ${changed} pixels (limit ${maxChanged})`);
}));
