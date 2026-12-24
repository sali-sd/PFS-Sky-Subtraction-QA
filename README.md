# PFS Sky-Subtraction QA

Quality-assurance tool for PFS/Subaru sky subtraction. It measures residual flux in the sky fibers after sky subtraction, per arm (blue `b`, red `r`, NIR `n`), in one of
three 2D DRP data products chosen with `--data_type`:

| `--data_type` | What is measured | Grouped by | Flux units |
| --- | --- | --- | --- |
| `pfsMerged` | `SKY` fibers with `GOOD` fiber status | visit | e-/nm |
| `pfsCalibrated` | `SKY` objects with `GOOD` fiber status | visit | nJy |
| `pfsCoadd` | `SKY` objects in the sky catalogs | `catId-obj_group` | nJy |

Each run writes per-fiber (or per-object) CSVs, a summary CSV, a log and four PDF reports.

## Requirements

- The LSST / PFS 2D DRP stack (`lsst.daf.butler`, `lsst.afw`, `pfs.datamodel`, `pfs.drp.stella`)
- `numpy`, `pandas`, `matplotlib`
- Read access to the Butler datastore

## Usage

All inputs are given on the command line. **None of them has a default.** If any is
missing, the script lists what is missing and stops before reading data.

| Option | Needed for | Description |
| --- | --- | --- |
| `--data_type` | all | `pfsMerged`, `pfsCalibrated` or `pfsCoadd` (any capitalisation) |
| `--drp2d_dir` | all | Butler repository (2D DRP datastore) |
| `--collections` | all | Butler collection to read |
| `--cpu_cores` | all | Number of worker processes |
| `--qa_output_dir` | all | Directory for all outputs, created if missing |
| `--combination` | `pfsCoadd` only | `pfsCoadd` combination, e.g. `brn_run29`. Rejected for the other data types |

### pfsMerged

```bash
python skysubQA.py \
    --data_type pfsMerged \
    --drp2d_dir /lfs_pfs/Subaru/PFS/data/datastore_20260226 \
    --collections PFS/science/run29/coadd.20261102 \
    --cpu_cores 50 \
    --qa_output_dir merged
```

### pfsCalibrated

```bash
python skysubQA.py \
    --data_type pfsCalibrated \
    --drp2d_dir /lfs_pfs/Subaru/PFS/data/datastore_20260226 \
    --collections PFS/science/run29/coadd.20261102 \
    --cpu_cores 50 \
    --qa_output_dir calibrated
```

### pfsCoadd

```bash
python skysubQA.py \
    --data_type pfsCoadd \
    --drp2d_dir /lfs_pfs/Subaru/PFS/data/datastore_20260226 \
    --collections PFS/science/run29/coadd.20261102 \
    --combination brn_run29 \
    --cpu_cores 50 \
    --qa_output_dir coadd
```

### Running in the background

```bash
nohup python skysubQA.py <options> > skysubQA.log 2>&1 &
tail -f skysubQA.log
```

From a Jupyter notebook on a server with the PFS stack (for example **Hilo**, **Mitaka**
or the **Science Platform**), run it as a shell command: `!python skysubQA.py <options>`.
`python skysubQA.py --help` lists all options.

## How it works

### 1. Selecting the spectra

- **`pfsMerged` and `pfsCalibrated`:** every visit in the collection that has the data
  product. For each visit, `pfsConfig` gives the fibers with `targetType == SKY` and
  `fiberStatus == GOOD`.
- **`pfsCoadd`:** every `obj_group` of the given combination whose `catId` is a sky
  catalog, taken to be the 4-digit IDs starting with 1 (1000–1999). Other `catId`s that have
  science targets or flux standards are not read. Each object is also required to
  have `targetType == SKY`. All sky `catId`s are pooled into one set of outputs.

### 2. Measuring each spectrum

**Masking.** Pixels flagged `BAD`, `CR`, `SAT` or `NO_DATA`, or with zero or non-finite
normalisation, are left out. An arm is skipped for a fiber if more than 80% of its pixels
are bad, or more than 50% have zero flux.

**Continuum.** The PFS `FitContinuumTask` is fitted to the sky-subtracted flux and,
separately, to the sky model, with known sky lines masked.

**Sky-line residual** (positive means the sky was under-subtracted):

1. Subtract the fitted continuum from the sky model, leaving the sky lines.
2. In 2.5 nm windows, find the peak of each window. Keep the 10 strongest lines, at least
   0.5 nm apart, within 550–640 nm (`b`), 820–950 nm (`r`) and 1000–1250 nm (`n`).
3. For each line, sum the sky-subtracted flux and the sky-line model within ±0.24 nm of the peak and
   take their ratio as a percentage.
4. The residual for that fiber and arm is the median of the 10 ratios.

**Continuum residual.** The median of the fitted continuum of the sky-subtracted flux over
380–650 nm (`b`), 700–890 nm (`r`) and 940–1260 nm (`n`). The same median of the fitted
sky continuum gives the ratio "residual continuum / sky continuum".

### 3. Ranking

Each visit (or `catId-obj_group`) is scored by the median absolute continuum residual over
all its fibers or objects and all three arms together
(`ContinuumFlux_median_abs`). The median-spectra report shows the 10 lowest (best) and 10
highest (worst) scores. Sky-line residuals do not enter the ranking.

## Outputs

All outputs go to `--qa_output_dir`. `<type>` is `pfsMerged`, `pfsCalibrated` or `pfsCoadd`.
The `<tag>` in the file name is `Visits=<first>-<last>_Collections=<collection>` for visit-based
types and `Collections=<collection>_Combination=<combination>` for `pfsCoadd`.

| File | Contents |
| --- | --- |
| `PFS_SkySubQA_<type>_SkyLineResiduals_<tag>.csv` | Sky-line residual (%) per arm, one row per fiber or object |
| `PFS_SkySubQA_<type>_ContinuumResiduals_<tag>.csv` | Residual and sky continuum per arm, one row per fiber or object |
| `PFS_SkySubQA_<type>_Summary_<tag>.csv` | Medians and scores per visit or `obj_group` |
| `PFS_SkySubQA_<type>_SkyLinePlots_<tag>.pdf` | Median sky-line residual per visit or `obj_group`, with the 16th–84th percentile |
| `PFS_SkySubQA_<type>_SkyLineHistograms_<tag>.pdf` | Distribution of sky-line residuals, one page per visit or `obj_group` |
| `PFS_SkySubQA_<type>_ContinuumPlots_<tag>.pdf` | Residual continuum, and residual / sky continuum |
| `PFS_SkySubQA_<type>_MedianSpectra_<tag>.pdf` | Median spectra of the 10 best and 10 worst |
| `SkySubQA_<type>_Log_<tag>.txt` | Run log |

Files with the same name are overwritten, so use a different `--qa_output_dir` to keep
earlier results.

**Examples of the outputs from a PFS processing run (run29) are in [`run29/`](run29/).**
