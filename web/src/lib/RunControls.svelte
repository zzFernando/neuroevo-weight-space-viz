<script>
  // The run and display control groups; the enclosing container belongs to App.svelte. With
  // `grouped` (the sidebar from lg up) each group has a heading; below lg a rule separates them.
  import Field from "./Field.svelte";
  import { periodCounts } from "./periodcounts.js";
  import Seg from "./Seg.svelte";
  import { hiddenNotes, runVersion } from "./runfile.js";

  // local: the run opened from disk (App.svelte), which replaces the task, algorithm and seed until
  // it is closed; openError: why the last files could not be opened; copyMsg: the result of the
  // last copy of the link, announced politely; linkedLocal: the page was opened from a link made
  // with a run opened from disk
  let {
    t, D, grouped = false, local = null, opening = false, openError = null, onopenfiles, oncloselocal,
    oncopylink, copyMsg = "", linkedLocal = false,
    task = $bindable(), algo = $bindable(), seed = $bindable(),
    color = $bindable(), win = $bindable(), markers = $bindable(), shade = $bindable(), flow = $bindable(), commonArrowScale = $bindable(),
  } = $props();

  const moons = $derived(task === "moons");
  const lastGen = $derived(D ? D.T - 1 : 0);
  const windowHint = $derived.by(() => {
    if (!D) return "";
    // Match the exporter's split, giving spare transitions to the earliest windows.
    const third = Math.floor(lastGen / 3);
    const earlyEnd = third + Number(lastGen % 3 > 0);
    const middleEnd = earlyEnd + third + Number(lastGen % 3 > 1);
    if (win === "all") return t.windowHelp.all(lastGen);
    if (win === "early") return t.windowHelp.span(1, earlyEnd);
    if (win === "middle") return t.windowHelp.span(earlyEnd + 1, middleEnd);
    return t.windowHelp.span(middleEnd + 1, lastGen);
  });
  const counts = $derived(D ? periodCounts(D, win) : null);
  let fileInput = $state(), folderInput = $state();
  function chosen(e) {
    const files = [...e.currentTarget.files];
    e.currentTarget.value = "";  // the same files can be chosen again
    if (files.length) onopenfiles(files);
  }
  const errorText = $derived.by(() => {
    const e = openError, m = t.local.errors;
    if (!e) return null;
    if (e.code === "version") return { text: m.version(e.name, e.version, e.supported) };
    if (e.code === "invalid") return { text: m.invalid(e.name), details: e.errors.slice(0, 3).map((p) => t.local.problem[p.kind](p.path, p)) };
    if (e.code === "explicit") return { text: m.explicit(e.name) };
    if (e.code === "several") return { text: m.several(e.names) };
    if (e.code === "parse") return { text: m.parse(e.name) };
    return { text: m[e.code] ?? m.read };
  });
  const notes = $derived(local ? hiddenNotes(local.features).map((n) =>
    n.reason === "file" ? t.local.hiddenFile(t.local.features[n.feature], n.files) : t.local.hiddenBlock[n.feature]) : []);
  const algoOpts = $derived(Object.keys(t.algos).map((k) => ({ v: k, label: t.algos[k], disabled: (k.startsWith("ga-") && !moons) || (task === "mnist" && k === "cma") })));
</script>

{#if grouped}<h2 class="group-head">{t.run}</h2>{/if}
{#if local}
  <section class="local-run rounded-xl p-3 text-sm space-y-1" style="background:var(--bg);border:1px solid var(--line)" aria-label={t.local.label}>
    <div class="text-[11px] font-semibold uppercase tracking-wider muted">{t.local.label}</div>
    <div class="font-medium break-words">{local.title}</div>
    <div class="text-xs muted [overflow-wrap:anywhere]">{local.name} · {t.local.version(runVersion(local.data))}</div>
    {#each notes as n}<p class="text-xs muted">{n}</p>{/each}
    <button type="button" class="card w-full min-h-11 lg:min-h-9 px-3 py-1.5 mt-1 text-left" onclick={oncloselocal}>{t.local.close}</button>
  </section>
{:else}
  <Field label={t.task}><Seg small wrap bind:value={task} options={Object.keys(t.tasks).map((k) => ({ v: k, label: t.tasks[k] }))} /></Field>
  <Field label={t.algo} hint={!moons || task === "mnist" ? t.algoNote : ""}>
    <Seg vertical bind:value={algo} options={algoOpts} />
  </Field>
  <Field label={t.seed}><Seg small bind:value={seed} options={["42", "7", "123"].map((s) => ({ v: s, label: s }))} /></Field>
{/if}
<div class="open-run space-y-1.5">
  <div class="flex flex-wrap gap-2 text-sm">
    <button type="button" class="card min-h-11 lg:min-h-9 px-3 py-1.5" disabled={opening} onclick={() => fileInput.click()}>{opening ? t.local.opening : t.local.open}</button>
    <button type="button" class="card min-h-11 lg:min-h-9 px-3 py-1.5" disabled={opening} onclick={() => folderInput.click()}>{t.local.openFolder}</button>
  </div>
  <input bind:this={fileInput} type="file" multiple accept=".json,.bin,application/json" class="hidden" data-open="files" onchange={chosen} />
  <input bind:this={folderInput} type="file" webkitdirectory class="hidden" data-open="folder" onchange={chosen} />
  <p class="text-xs muted leading-snug">{t.local.hint}</p>
  {#if errorText}
    <div role="alert" class="text-xs leading-snug" style="color:#c0392b">
      <p>{errorText.text}</p>
      {#each errorText.details ?? [] as d}<p class="font-mono break-all">{d}</p>{/each}
    </div>
  {/if}
</div>
{#if grouped}<h2 class="group-head pt-1">{t.view}</h2>{:else}<hr style="border-color:var(--line)" />{/if}
<Field label={t.color}><Seg small bind:value={color} options={Object.keys(t.colors).map((k) => ({ v: k, label: t.colors[k] }))} /></Field>
<Field label={t.window} hint={windowHint}>
  <Seg small wrap bind:value={win} options={Object.keys(t.windows).map((k) => ({ v: k, label: t.windows[k] }))} />
  {#if counts}<div class="period-counts text-xs leading-snug">{t.periodCounts(counts)}</div>{/if}
</Field>
<Field label={t.markers}><Seg small bind:value={markers} options={Object.keys(t.markersOpt).map((k) => ({ v: k, label: t.markersOpt[k] }))} /></Field>
<Field label={t.shade}><Seg small bind:value={shade} options={Object.keys(t.shades).map((k) => ({ v: k, label: t.shades[k] }))} /></Field>
<label class="switch flex items-center justify-between gap-3 text-sm font-medium cursor-pointer select-none">
  <span>{t.flow}{#if markers !== "hex"}<span class="muted text-xs"> ({t.markersOpt.hex})</span>{/if}</span>
  <input type="checkbox" bind:checked={flow} class="peer sr-only" />
  <span class="track relative h-6 w-11 rounded-full transition" style="background:{flow ? 'var(--color-teal)' : 'var(--line)'}"><i class="absolute left-0.5 top-0.5 h-5 w-5 rounded-full bg-white transition" style="transform:translateX({flow ? 20 : 0}px)"></i></span>
</label>

<label class="switch flex min-h-11 items-center justify-between gap-3 text-sm font-medium cursor-pointer select-none">
  <span>{t.commonArrowScale}</span>
  <input type="checkbox" bind:checked={commonArrowScale} class="peer sr-only" />
  <span class="track relative h-6 w-11 shrink-0 rounded-full transition" style="background:{commonArrowScale ? 'var(--color-teal)' : 'var(--line)'}"><i class="absolute left-0.5 top-0.5 h-5 w-5 rounded-full bg-white transition" style="transform:translateX({commonArrowScale ? 20 : 0}px)"></i></span>
</label>

<div class="copy-link space-y-1.5">
  <button type="button" class="card min-h-11 lg:min-h-9 px-3 py-1.5 text-sm" onclick={oncopylink}>{t.link.copy}</button>
  {#if local}<p class="text-xs muted leading-snug">{t.link.localNote}</p>{/if}
  {#if linkedLocal && !local}<p class="text-xs muted leading-snug">{t.link.linkedLocal}</p>{/if}
  <p class="text-xs leading-snug" role="status" aria-live="polite">{copyMsg}</p>
</div>
