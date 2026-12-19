# neuroevo-vis: population redistribution fields viewer

Static web viewer of the recorded runs of the dissertation *Beyond Fitness Curves:
Visualizing Neuroevolutionary Search through Projected Population Redistribution
Fields* (UFRGS/PPGC, 2026). The full reproduction package is
[beyond-fitness-curves](https://github.com/zzFernando/beyond-fitness-curves); this
repository is a small explorable companion and is not part of the evaluated results.

Live: <https://kavinsky.net/population-field>

It replaces an earlier Streamlit prototype that used a per-generation aligned UMAP with
a temporal-alignment parameter (lambda). That method was removed from the dissertation,
and so was the app that implemented it.

## What it shows

Each page view is one recorded run (task, algorithm, seed):

- **Joint map:** one UMAP fitted to every individual of every generation, so all
  generations share one frame (`n_neighbors=15`, `min_dist=0.1`, Euclidean metric on the
  raw weights, `random_state=42` for every run). Hexagonal decluttering gives every
  individual its own marker. Support-weighted Gaussian-kernel streamlines are drawn over
  it for presentation only. As in `display_anchored_transport_field` of the dissertation
  pipeline, the individuals are paired and their displacements measured in the UMAP
  coordinates, but the Gaussian kernel is anchored at the midpoints of the matched hexagon
  positions, which can lie away from the midpoints in the UMAP coordinates. The kernel is
  isotropic, with a bandwidth of 1.35 times the mean of the two cell sides of a 22 x 22
  grid over the decluttered display coordinates; in an elongated map it therefore covers
  more of these cells along the shorter axis than along the longer one. This
  display-coordinate grid is not the field grid below, which is laid over the UMAP
  coordinates.
- **Displacement field:** consecutive generations are paired by uniform optimal transport
  in the 2D map; each displacement is anchored at its midpoint and averaged per cell of a
  22 x 22 grid over the extent of the UMAP coordinates. Evidence tiers, each contained in
  the previous one: supported cells (at least one displacement; `supported_cells` in the
  run JSON, "supported, not eligible" in the viewer when a cell reaches no higher tier);
  eligible cells (at least 10 displacements from at least 5 transitions); stable cells
  (circular block bootstrap of 5-transition blocks, 500 resamples drawn with
  `numpy.random.default_rng(20260714 + seed)`, where `seed` is the seed of the run, as in
  the dissertation pipeline; the lower 2.5th percentile of the projections on the
  observed direction is positive, at least 95% of the projections are positive, and the
  95th percentile of the angular deviation is at most 45 degrees). A resample in which the
  cell receives no displacement has no mean vector and is left out of all three
  statistics, so the 95% fraction is taken over the non-empty resamples. A non-empty
  resample whose mean vector is exactly zero has a projection of zero, which counts as a
  failure in the 95% fraction and enters the 2.5th percentile, but has no angle and is left
  out of the angular percentile. Both rules are those of `bootstrap_cell_uncertainty` in
  `src/visualizations/field_postmatching_audit.py` of beyond-fitness-curves, which treats
  a mean vector shorter than 1e-15 as zero; no non-empty resample of the 63 runs, in any
  period, has a mean vector shorter than 1e-15. The dissertation applies the bootstrap to
  the whole run only; the viewer applies the same test, with the same seed, to the early,
  middle and late periods. Hovering a cell shows its counts, disagreement of the arrows
  and tier. The displacement count, the number of transitions and the mean
  vector of a cell use all its displacements; the disagreement, 1 minus the mean resultant
  length of the unit directions, uses only the displacements of non-zero length, since a
  zero displacement has no direction.
- **Periods:** the whole run, or the early, middle and late transitions (27, 26, 26).
  The arrows of each period are scaled to the longest eligible arrow of that period, so
  arrow lengths are comparable within a period but not across periods. The summary above
  the maps describes the whole run, whichever period is shown; the supported, eligible
  and stable cells of the selected period are shown below the period selector.
- **Summary:** mean displacement, spread, map occupied and stable cells. Map occupied is
  the fraction of the 484 field cells that contain at least one projected individual, so
  it counts positions, whereas supported cells count displacement midpoints. For Make
  Moons SimpleGA seed 42, 107 of 484 cells are occupied (0.221) and 208 are supported.
- **Colour:** generation (viridis) or fitness rank over the whole run (top 30% in greens,
  the rest in reds). Equal fitness values share the mean of the ranks they occupy.
- **Selected individual:** clicking a marker shows its fitness, its rank in the generation
  and in the run, and the recorded parent (SimpleGA only). For the 2D tasks it also draws
  the network and its decision map; for MNIST, the hidden-layer filters, the output
  weights, the confusion matrix and example digits, computed in the browser from 8-bit
  weights.
- Fitness curve with a draggable cursor, playback (space bar, arrow keys), light and dark
  themes, Portuguese and English.
- **A run from disk:** the Open run control, or a drop onto the page, reads a run JSON in
  the format of [docs/run-format.md](docs/run-format.md) (version 1.0.0 or 1.1.0) together
  with its side files or a folder that holds them. The files are read in the browser with
  the File API and are not uploaded. The file is checked against
  [schema/run.schema.json](schema/run.schema.json) and the array lengths of Section 4.6 of
  the specification; a file of another major version is refused. Features whose block or
  side file is missing are hidden with a message naming the cause, and the best and worst
  individuals follow `run.fitness.direction`. Closing the local run returns to the
  published runs.
- **Link to a view:** the fragment of the URL records the run, the generation, the period,
  the colour, the markers, the field background, the streamlines, the arrow scale, the
  panel shown below lg, the selected individual and the pinned cell, for example
  `#run=moons_ga_7&gen=12&period=early&ind=10.4&cell=5.9` (individuals, columns and rows
  numbered from 1, generations from 0). Opening the link restores that view; a value that
  is invalid or outside the run is ignored and its default is used. The URL is replaced
  as the view changes, without new history entries, and the Copy link control copies it.
  The language and the theme are not part of the link. A run opened from disk cannot be
  linked: its link carries `run=local` and the rest of the view, which is applied when a
  run is next opened from disk.

Reading limits: the field is a regional, retrospective summary under the chosen
projection and cost. It does not say who descends from whom, and arrows are not
individual trajectories. Each run has its own joint UMAP, so positions, distances and
directions in the maps of different runs are not comparable.

## Data

The runs are the recorded populations of the dissertation, all with 50 individuals and
80 generations, seeds 42, 7 and 123:

- Make Moons, Blobs and Circles with SimpleGA, OpenES, CMA-ES and sep-CMA-ES; 2 -> 16 -> 1
  network without biases (48 weights).
- The low (sigma 0.003) and high (sigma 1.0) mutation runs of the discovery blocks of the
  mutation diagnostic (Make Moons, SimpleGA).
- MNIST with a 784 -> 16 -> 10 network (12,704 weights; SimpleGA, OpenES and sep-CMA-ES,
  since full CMA-ES does not fit this size) and a 784 -> 4 -> 10 network (3,176 weights;
  all four algorithms), without biases, on a 3,000-example training subset.

They come from the run bundle on Zenodo
([10.5281/zenodo.24443810](https://doi.org/10.5281/zenodo.24443810)). The pipeline matches
the dissertation's supported-cell counts: the Make Moons SimpleGA runs give 208, 196 and
198 cells with support for seeds 42, 7 and 123 (196 to 208 in the text).

The fitness shown is the recorded one. For the 2D tasks it is the negative mean binary
cross-entropy of the upstream fitness function (`src/mlp_fitness.py` in
beyond-fitness-curves), which adds 1e-7 inside each logarithm. The two forms differ
only for saturated networks. Recomputed from the exported int16 weights of the three
high-mutation runs, the recorded fitness differs from the 1e-7 form by at most 0.031 and
from the exact negative cross-entropy by at most 3.261 (seed 123, record 2388: recorded
-7.422, exact -10.683). For seed 42, record 2326, the recorded value differs from the
exact one by 2.885, and the two recomputed forms differ from each other by 2.855.

The exported weights are quantized. The 2D tasks use one scale per run, the largest
absolute weight divided by 32767, and store rounded int16 values (`<id>.w.bin`, little
endian). MNIST uses int8 values with one scale per layer of each individual, the largest
absolute weight of that layer divided by 127 (1 when the layer is zero); the scales are
stored in the run JSON (`wq`), rounded to 7 decimals when at least 1e-3 and to 7
significant digits otherwise. The decision maps, the MNIST accuracy and the confusion
matrix are computed from these quantized weights.

Differences from the dissertation: hexagonal decluttering omits the flood-fill of internal
cavities and the component-wise minimum-cost reassignment (individuals are placed one at a
time, densest neighbourhoods first, each on the nearest lattice site not yet taken); the
streamline kernel is evaluated on a 32 x 32 grid spanning the display extent rather than at
the centres of the 22 x 22 cells, and its support is divided by its maximum rather than by
its 75th percentile clipped to 1; the mutation-diagnostic rule, the controls and the
lineage comparison are not included.

## Build

```bash
pixi install
python fetch_artifacts.py            # in beyond-fitness-curves: downloads the run bundle
RUNS=/path/to/beyond-fitness-curves/runs pixi run build-data   # writes site/data and weights/
pixi run web-install && pixi run web-build                      # writes web/dist
pixi run lint && pixi run test                                  # what CI runs for Python
```

`core.py` holds the pipeline and `build_data.py` the list of runs. The format of the run JSON that the
viewer reads, and of the recorded run from which it is computed, is specified in
[docs/run-format.md](docs/run-format.md), with the JSON Schema
[schema/run.schema.json](schema/run.schema.json). The MNIST runs also
need `beyond-fitness-curves/src/mnist_raw.py`, found next to the `runs/` directory, to
export the training subset. The browser only draws precomputed data; nothing is computed
live except the MNIST evaluation of one selected individual. The front end is Svelte 5
with Vite and Tailwind CSS, rendering to canvas.

By default, `build-data` skips runs whose JSON already exists. Use
`pixi run build-data --force` to rebuild them. Use `--tasks moons` to select a task
or `--only moons_ga_42` to select one run. The index lists all configured runs,
including runs outside the selection. Verifying or packing a release requires all run
exports to be present.

`build-data` writes two outputs, neither of which is committed:

- `site/data/`: the runs, the 2D datasets, the int16 weights of the 2D tasks and the MNIST
  subsets (about 43 MB). Vite copies it into `web/dist/data`.
- `weights/`: the int8 weights of every MNIST individual (about 600 MB). The viewer reads
  one individual with an HTTP range request to `VITE_WEIGHTS_BASE` (default `weights/`),
  so these files must be served by a host that honours `Range` and sends CORS headers.
  For the live site they are the Hugging Face dataset
  [zzfernando/neuroevo-vis-weights](https://huggingface.co/datasets/zzfernando/neuroevo-vis-weights),
  read at a fixed commit (docs/deploy.md).

## Release and deploy

Each pull request that touches the viewer gets a preview URL. A merge into `main` that
touches `web/` or `data.lock` releases the next patch version as a pre-release and deploys
it to the staging site <https://kavinsky-net-staging.web.app/population-field>. Production
receives a version only when it is promoted with the Promote workflow, which commits the
release to [kavinsky.net](https://github.com/zzFernando/kavinsky.net). The steps, the role
of `data.lock`, rollback and how to publish new data are
described in [docs/deploy.md](docs/deploy.md).
