r"""Sky-subtraction QA for pfsMerged, pfsCalibrated or pfsCoadd, chosen by --data_type.

For the chosen product this writes the sky-line, continuum and summary CSVs and
a log, then four PDFs: sky-line line plots, sky-line histograms, continuum line
plots, and median spectra of the 10 best and 10 worst by offset score.
  pfsMerged      SKY fibers per visit, flux in e-/nm
  pfsCalibrated  SKY objects per visit, flux in nJy
  pfsCoadd       SKY objects per obj_group, flux in nJy

There are no default inputs. All outputs go to --qa_output_dir:

    python skysubQA.py \
        --data_type <pfsMerged | pfsCalibrated | pfsCoadd> \
        --drp2d_dir <datastore> \
        --collections <collection> \
        --cpu_cores <n> \
        --qa_output_dir <dir>

pfsCoadd also needs:

        --combination <combination>
"""

import argparse
import gc
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pfs.datamodel as datamodel
from lsst.afw.image import Mask
from lsst.daf.butler import Butler
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch
from matplotlib.ticker import AutoMinorLocator
from pfs.drp.stella import Spectrum, SpectrumSet
from pfs.drp.stella.fitContinuum import FitContinuumTask
from pfs.drp.stella.readLineList import ReadLineListTask

warnings.filterwarnings("ignore", message="This figure includes Axes that are not compatible with tight_layout")

N_PLOT = 10   # number of best, and of worst, visits or obj_groups in the median spectra

# ==== ARM DEFINITIONS ====
ARMS        = ['b', 'r', 'n']
ARM_COLORS  = {'b': 'royalblue', 'r': 'tomato', 'n': 'saddlebrown'}
ARM_LABELS  = {'b': 'Blue arm',  'r': 'Red arm', 'n': 'NIR arm'}
# Sky line scanning windows per arm
SKYLINE_ARMS = {
    'b': {'wavl_start': 550,  'wavl_end': 640,  'box': 2.5},
    'r': {'wavl_start': 820,  'wavl_end': 950,  'box': 2.5},
    'n': {'wavl_start': 1000, 'wavl_end': 1250, 'box': 2.5},
}
# Continuum extraction ranges per arm (clean regions, avoids dichroic edges)
CONT_RANGES = {'b': (380, 650), 'r': (700, 890), 'n': (940, 1260)}
# Full physical arm display ranges for median spectra zoom panels
ARM_FULL_RANGES = {'b': (380, 650), 'r': (630, 970), 'n': (940, 1260)}
# Percentile bounds for arm zoom y-limits (NIR uses tighter window due to spikes)
ARM_YLIM_PCTS = {'b': (5, 95), 'r': (5, 95), 'n': (16, 84)}
INT_HALF_WIDTH  = 3 * 0.08   # nm; sky lines are summed within ±0.24 nm of the peak
MIN_SEP         = 0.5        # nm — minimum wavelength separation for sky line deduplication
VISITS_PER_PAGE = 50
BAD_ARM_THRESHOLD  = 0.8     # exclude arm if >80% of its pixels are flagged bad/missing
ZERO_FLUX_THRESHOLD = 0.5   # exclude arm if >50% of its flux values are zero
# Ranges for the continuum median in the arm titles. The b and r arm edges are
# left out; n uses its continuum range.
MEDIAN_RANGES = {'b': (400, 630), 'r': (650, 925), 'n': (940, 1260)}
SKY_CATID_RANGE = (1000, 1999)    # 4-digit catIds starting with 1 are sky; others are not read
GROUPS_PER_PAGE = 50


# ==== SHARED BY ALL (or by two) DATA TYPES ====

def _save_raster(pdf, dpi=300):
    """Rasterize the current figure at 300 dpi so the PDF scrolls quickly."""
    fig = plt.gcf()
    for ax in fig.axes:
        ax.set_rasterized(True)
    pdf.savefig(bbox_inches="tight", dpi=dpi)


# ==== SKY SUBTRACTION QA — UNIFIED ALL ARMS ====
class _Tee:
    """Mirror stdout and stderr to both the console and a log file."""
    def __init__(self, log_path):
        self._log    = open(log_path, 'w', buffering=1)
        self._stdout = sys.stdout
        self._stderr = sys.stderr
    def write(self, msg):
        self._stdout.write(msg)
        self._log.write(msg)
    def flush(self):
        self._stdout.flush()
        self._log.flush()
    def __enter__(self):
        sys.stdout = self
        sys.stderr = self
        return self
    def __exit__(self, *_):
        sys.stdout = self._stdout
        sys.stderr = self._stderr
        self._log.close()


# ==== SKY LINE PEAK FINDER AND INTEGRATOR ====
def skyid(df, wavl, wavh):
    df_range = df[(df['Wavelength'] > wavl) & (df['Wavelength'] < wavh)]
    if df_range.empty or df_range['Sky'].isna().all():
        return None, np.nan, np.nan, np.nan
    df_peak = df_range.loc[df_range['Sky'].idxmax()]
    peak_center_wav = float(df_peak['Wavelength'])
    peak_sky = float(df_peak['Sky'])
    df_window = df[(df['Wavelength'] > peak_center_wav - INT_HALF_WIDTH) &
                   (df['Wavelength'] < peak_center_wav + INT_HALF_WIDTH)]
    integrated_flux = float(df_window['Flux'].sum())
    integrated_sky  = float(df_window['Sky'].sum())
    return peak_center_wav, peak_sky, integrated_flux, integrated_sky


# ==== TOP-10 SKY LINE SELECTOR WITH DEDUPLICATION ====
def select_top10(df, wavl_start, wavl_end, box):
    list_wavl = np.arange(wavl_start, wavl_end - box * 0.5, box)
    list_wavh = list_wavl + box

    wavskyline, skyline, fluxline, fluxtosky = [], [], [], []
    for wlow, whigh in zip(list_wavl, list_wavh):
        peak_wav, peak_sky, int_flux, int_sky = skyid(df, wlow, whigh)
        if peak_wav is None or np.isnan(peak_sky):
            continue
        wavskyline.append(peak_wav)
        skyline.append(peak_sky)
        fluxline.append(int_flux)
        if int_sky != 0 and not np.isnan(int_sky) and not np.isinf(int_flux / int_sky):
            fluxtosky.append(float((int_flux / int_sky) * 100))
        else:
            fluxtosky.append(np.nan)

    dfall = pd.DataFrame({'Wavsky': wavskyline, 'Sky': skyline,
                          'Flux': fluxline, 'Fluxtosky': fluxtosky})
    dfall_valid = dfall[np.isfinite(dfall['Fluxtosky'])]
    dfall_sorted = dfall_valid.sort_values('Sky', ascending=False).reset_index(drop=True)

    kept_wavs, kept_indices = [], []
    for i, row in dfall_sorted.iterrows():
        if all(abs(row['Wavsky'] - w) >= MIN_SEP for w in kept_wavs):
            kept_wavs.append(row['Wavsky'])
            kept_indices.append(i)
    return dfall_sorted.loc[kept_indices].nlargest(10, 'Sky')


# ==== SKY LINE LIST FOR ALL ARMS ====
def _sky_lines():
    """Sky lines for b, r and n together; ReadLineListTask reads one sky-line file per arm."""
    config = ReadLineListTask.ConfigClass()
    config.lightSources = ["sky"]
    config.lampElements = []
    config.exclusionRadius = 1.0
    task = ReadLineListTask(config)
    refLines = task.run(arm="b")
    for arm in ["r", "n"]:
        refLines.extend(task.run(arm=arm))
    return refLines[(refLines.wavelength > 350) &
                    (refLines.wavelength < 1300) &
                    (refLines.intensity > 100) &
                    (refLines.status == 0)]


def _catid_value(value):
    """Catalog id as an int, or a blank when the fiber has none."""
    if not np.isfinite(value) or int(value) <= 0:
        return ""
    return int(value)


def _visit_catids(pfsConfig):
    """Unique catalog ids on a visit, sorted and comma-separated."""
    catids = sorted({catid for catid in (_catid_value(value) for value in np.asarray(pfsConfig.catId))
                     if catid != ""})
    return ",".join(str(catid) for catid in catids)


def _continuum_median(wav, cont, arm):
    """Median of the continuum fit over the arm median range."""
    lo, hi = MEDIAN_RANGES[arm]
    values = np.asarray(cont, dtype=float)[(wav >= lo) & (wav <= hi)]
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan
    return float(np.median(values))


def _section_page(pdf, title, color, visit_str, collections, repo):
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.axis('off')
    ax.text(0.5, 0.62, title, transform=ax.transAxes,
            fontsize=28, fontweight='bold', ha='center', va='center', color=color)
    ax.text(0.5, 0.40,
            f"Visits {visit_str}\nCollections = {collections}\nRepo = {repo}",
            transform=ax.transAxes, fontsize=14, ha='center', va='center')
    _save_raster(pdf)
    plt.close()


def _flatten(arr):
    a = np.asarray(arr)
    return a.reshape(-1) if a.ndim > 1 else a


def _effectively_bad(pfsobject, n):
    """Bad, cosmic-ray, saturated, or missing pixels, plus zero-norm pixels when norm exists."""
    bad = np.zeros(n, dtype=bool)
    if hasattr(pfsobject, 'mask') and hasattr(pfsobject, 'flags'):
        mask = _flatten(pfsobject.mask)
        if mask.size == n:
            bits = pfsobject.flags.get('BAD', 'CR', 'SAT', 'NO_DATA')
            bad |= (mask & bits) != 0
    norm = getattr(pfsobject, 'norm', None)
    if norm is not None:
        norm_arr = _flatten(norm).astype(np.float64)
        if norm_arr.size == n:
            bad |= ~np.isfinite(norm_arr) | (np.abs(norm_arr) < 1e-10)
    return bad


def _fit_continuum(task, wavelength, values, bad, lines=None):
    """Fit the continuum of one spectrum, excluding bad pixels and sky lines.

    fitContinuum needs a drp_stella Spectrum, not a datamodel PfsObject.
    Bad pixels are passed as NaN, which fitContinuum ignores. Pixels within
    maskLineRadius of each line in lines are also left out of the fit.
    """
    flux = np.array(values, dtype=np.float32)
    flux[bad | ~np.isfinite(flux)] = np.nan
    for plane in task.config.mask:
        Mask.addMaskPlane(plane)
    spectrum = Spectrum(len(flux), 0)
    spectrum.setFlux(np.ascontiguousarray(flux))
    spectrum.norm = np.ones_like(flux)
    spectrum.setWavelength(np.ascontiguousarray(wavelength, dtype=np.float64))
    continuum = np.asarray(task.fitContinuum(spectrum, lines), dtype=np.float64).copy()
    plt.close("all")
    return continuum


def _measure_object(pfsobject, task, lines):
    """Per-arm sky-line residual and continuum medians for one coadd object."""
    wav  = _flatten(pfsobject.wavelength).astype(np.float64)
    flux = _flatten(pfsobject.flux).astype(np.float64).copy()
    sky  = _flatten(pfsobject.sky).astype(np.float64).copy()
    n = len(wav)
    if len(flux) != n or len(sky) != n:
        raise ValueError(f"wavelength/flux/sky length mismatch ({n}, {len(flux)}, {len(sky)})")

    bad = _effectively_bad(pfsobject, n)
    cFlux = _fit_continuum(task, wav, flux, bad, lines)
    cSky  = _fit_continuum(task, wav, sky, bad, lines)
    sky_lines = sky - cSky

    flux_scan = flux.copy()
    sky_scan  = sky_lines.copy()
    flux_scan[bad] = np.nan
    sky_scan[bad]  = np.nan
    df_skylines = pd.DataFrame({'Wavelength': wav, 'Flux': flux_scan, 'Sky': sky_scan})

    fib_skyline  = {}
    fib_contflux = {}
    fib_contsky  = {}
    for arm in ARMS:
        lo, hi = CONT_RANGES[arm]
        mask_arm = (wav >= lo) & (wav <= hi)
        if not mask_arm.any():
            frac_bad, frac_zero = 1.0, 1.0
        else:
            n_pix = mask_arm.sum()
            frac_bad  = bad[mask_arm].sum() / n_pix
            frac_zero = ((flux[mask_arm] == 0.0) & ~bad[mask_arm]).sum() / n_pix
        if frac_bad > BAD_ARM_THRESHOLD or frac_zero > ZERO_FLUX_THRESHOLD:
            fib_skyline[arm] = np.nan
            fib_contflux[arm] = np.nan
            fib_contsky[arm] = np.nan
            continue

        arm_cfg = SKYLINE_ARMS[arm]
        top10 = select_top10(df_skylines, arm_cfg['wavl_start'],
                             arm_cfg['wavl_end'], arm_cfg['box'])
        fib_skyline[arm] = float(top10['Fluxtosky'].median()) if len(top10) > 0 else np.nan

        cont_mask = mask_arm & ~bad
        fib_contflux[arm] = float(np.nanmedian(cFlux[cont_mask])) if cont_mask.any() else np.nan
        fib_contsky[arm]  = float(np.nanmedian(cSky[cont_mask])) if cont_mask.any() else np.nan

    return fib_skyline, fib_contflux, fib_contsky


def _stack_on_common_grid(records):
    """Stack (wavelength, flux) spectra. Interpolate only when the grids differ."""
    wav0 = records[0][0]
    same = all(len(wav) == len(wav0) and np.allclose(wav, wav0, rtol=0, atol=1e-4)
               for wav, _ in records)
    if same:
        return wav0, np.vstack([flux for _, flux in records])

    wav_common = max((wav for wav, _ in records), key=len)
    stacked = []
    for wav, flux in records:
        finite = np.isfinite(flux)
        filled = np.where(finite, flux, 0.0)
        interp = np.interp(wav_common, wav, filled)
        bad_interp = np.interp(wav_common, wav, (~finite).astype(float))
        interp[bad_interp > 0.5] = np.nan
        interp[(wav_common < wav.min()) | (wav_common > wav.max())] = np.nan
        stacked.append(interp)
    return wav_common, np.vstack(stacked)


# ==== pfsMerged ====

def _catid_by_fiber(pfsConfig):
    """Catalog id of each fiber in a visit."""
    return {int(pfsConfig.fiberId[i]): _catid_value(pfsConfig.catId[i])
            for i in range(len(pfsConfig))}


# ==== UNIFIED PER-VISIT WORKER: SKY LINES + CONTINUUM FOR ALL ARMS ====
def skysub_all_merged(visit, collections, repo):
    butler = Butler(repo, collections=collections)
    pfsConfig = butler.get('pfsConfig', dict(visit=visit))
    catids = _visit_catids(pfsConfig)
    catid_by_fiber = _catid_by_fiber(pfsConfig)
    pfsMerged_visit = butler.get('pfsMerged', visit=visit)

    fiberid_all = [pfsConfig.fiberId[i] for i in range(len(pfsConfig))
                   if (pfsConfig.targetType[i] == datamodel.TargetType.SKY) and
                      (pfsConfig.fiberStatus[i] == datamodel.FiberStatus.GOOD)]

    refLines = _sky_lines()

    task = FitContinuumTask(FitContinuumTask.ConfigClass())

    kept_fiberid      = []
    kept_catid        = []
    kept_spectrograph = []
    skyline_fib   = {arm: [] for arm in ARMS}
    cont_flux_fib = {arm: [] for arm in ARMS}
    cont_sky_fib  = {arm: [] for arm in ARMS}

    for fid in fiberid_all:
        try:
            pfsMerged = pfsMerged_visit.select(fiberId=fid)
            wav  = pfsMerged.wavelength[0]
            flux = pfsMerged.flux[0].copy()
            sky  = pfsMerged.sky[0].copy()
            spec = pfsMerged.spectrograph[0]

            pixels_bad = (pfsMerged.mask & pfsMerged.flags.get('BAD', 'CR', 'SAT', 'NO_DATA')) != 0
            flux[pixels_bad[0]] = 0.0
            sky[pixels_bad[0]]  = 0.0

            # Pixels with zero norm produce meaningless continuum values even if not
            # explicitly flagged bad — treat them as effectively bad for arm quality checks.
            norm_arr      = pfsMerged.norm[0]
            norm_zero     = ~np.isfinite(norm_arr) | (np.abs(norm_arr) < 1e-10)
            effectively_bad = pixels_bad[0] | norm_zero

            spectra_flux = SpectrumSet.fromPfsArm(pfsMerged)
            for s in spectra_flux:
                s.setFlux(flux)
            continuum_flux = task.run(spectra_flux, refLines)
            cFlux = (continuum_flux * pfsMerged.norm)[0]

            spectra_sky = SpectrumSet.fromPfsArm(pfsMerged)
            for s in spectra_sky:
                s.setFlux(sky)
            continuum_sky = task.run(spectra_sky, refLines)
            cSky = (continuum_sky * pfsMerged.norm)[0]

            sky_lines = sky - cSky
            plt.close("all")

            # NaN-mask bad pixels in the scanning arrays so the integration sums
            # in skyid exclude them; the zeroed flux/sky are kept only for the fits above.
            flux_scan = flux.copy().astype(np.float64)
            sky_scan  = sky_lines.copy().astype(np.float64)
            flux_scan[effectively_bad] = np.nan
            sky_scan[effectively_bad]  = np.nan
            df_skylines = pd.DataFrame({'Wavelength': wav, 'Flux': flux_scan, 'Sky': sky_scan})

            fib_skyline   = {}
            fib_contflux  = {}
            fib_contsky   = {}

            for arm in ARMS:
                lo, hi = CONT_RANGES[arm]
                mask_arm = (wav >= lo) & (wav <= hi)

                # Exclude arm if too many pixels are bad/zero-norm, or if flux is mostly zero
                if not mask_arm.any():
                    frac_bad  = 1.0
                    frac_zero = 1.0
                else:
                    n_pix     = mask_arm.sum()
                    frac_bad  = effectively_bad[mask_arm].sum() / n_pix
                    frac_zero = ((flux[mask_arm] == 0.0) & ~effectively_bad[mask_arm]).sum() / n_pix
                if frac_bad > BAD_ARM_THRESHOLD or frac_zero > ZERO_FLUX_THRESHOLD:
                    fib_skyline[arm]  = np.nan
                    fib_contflux[arm] = np.nan
                    fib_contsky[arm]  = np.nan
                    continue

                arm_cfg = SKYLINE_ARMS[arm]
                top10 = select_top10(df_skylines, arm_cfg['wavl_start'],
                                     arm_cfg['wavl_end'], arm_cfg['box'])
                fib_skyline[arm] = float(top10['Fluxtosky'].median()) if len(top10) > 0 else np.nan

                # Exclude bad/zero-norm pixels from the continuum median, matching the
                # masking used in the sky-line scan and the median-spectra merge.
                cont_mask = mask_arm & ~effectively_bad
                fib_contflux[arm] = float(np.nanmedian(cFlux[cont_mask]))
                fib_contsky[arm]  = float(np.nanmedian(cSky[cont_mask]))

            kept_fiberid.append(fid)
            kept_catid.append(catid_by_fiber.get(int(fid), ""))
            kept_spectrograph.append(spec)
            for arm in ARMS:
                skyline_fib[arm].append(fib_skyline[arm])
                cont_flux_fib[arm].append(fib_contflux[arm])
                cont_sky_fib[arm].append(fib_contsky[arm])

        except Exception as e:
            plt.close("all")
            print(f"    Visit {visit} fiber {fid} skipped: {e}")
            continue

    return (visit, kept_fiberid, kept_catid, kept_spectrograph,
            skyline_fib, cont_flux_fib, cont_sky_fib,
            len(fiberid_all), len(kept_fiberid), catids)


# ==== PARALLEL PROCESSING AND CSV OUTPUT ====
def process_visits_merged(visits, collections, cpu_cores, repo):
    all_rows_skyline = []
    all_rows_cont    = []
    summary_results  = []
    visits_order     = visits
    collections_safe = collections.replace('/', '_')

    with ProcessPoolExecutor(max_workers=cpu_cores) as executor:
        futures = {executor.submit(skysub_all_merged, visit, collections, repo): visit
                   for visit in visits_order}
        for future in as_completed(futures):
            visit = futures[future]
            try:
                (visit_done, fiberids, fiber_catids, spectrographs,
                 skyline_fib, cont_flux_fib, cont_sky_fib,
                 fibers_attempted, fibers_kept, catids) = future.result()

                fibers_dropped = fibers_attempted - fibers_kept
                print(f"  Visit {visit_done}: {fibers_kept}/{fibers_attempted} SKY fibers good"
                      f"  ({fibers_dropped} dropped)")

                for i, (fid, fiber_catid, spec) in enumerate(zip(fiberids, fiber_catids, spectrographs)):
                    row_sl = {"Visit": visit_done, "CatId": fiber_catid, "Fiberid": fid, "Spectrograph": spec}
                    row_ct = {"Visit": visit_done, "CatId": fiber_catid, "Fiberid": fid, "Spectrograph": spec}
                    for arm in ARMS:
                        row_sl[f"SkyLineResidual_pct_{arm}"] = skyline_fib[arm][i]
                        row_ct[f"FluxContinuum_{arm}"]        = cont_flux_fib[arm][i]
                        row_ct[f"SkyContinuum_{arm}"]         = cont_sky_fib[arm][i]
                    all_rows_skyline.append(row_sl)
                    all_rows_cont.append(row_ct)

                summary_results.append((
                    visit_done,
                    catids,
                    np.nanmedian(skyline_fib['b'])   if skyline_fib['b']   else np.nan,
                    np.nanmedian(skyline_fib['r'])   if skyline_fib['r']   else np.nan,
                    np.nanmedian(skyline_fib['n'])   if skyline_fib['n']   else np.nan,
                    np.nanmedian(cont_flux_fib['b']) if cont_flux_fib['b'] else np.nan,
                    np.nanmedian(cont_flux_fib['r']) if cont_flux_fib['r'] else np.nan,
                    np.nanmedian(cont_flux_fib['n']) if cont_flux_fib['n'] else np.nan,
                    np.nanmedian(cont_sky_fib['b'])  if cont_sky_fib['b']  else np.nan,
                    np.nanmedian(cont_sky_fib['r'])  if cont_sky_fib['r']  else np.nan,
                    np.nanmedian(cont_sky_fib['n'])  if cont_sky_fib['n']  else np.nan,
                ))

            except Exception as exc:
                print(f"  Visit {visit} FAILED: {exc}")

    summary_results.sort(key=lambda x: visits_order.index(x[0]))
    visit_str = f"{visits_order[0]}-{visits_order[-1]}"

    if not all_rows_skyline:
        raise RuntimeError(
            f"No usable SKY fibers in any of the {len(visits_order)} pfsMerged visits. "
            f"See the per-visit messages above.")

    # --- Sky line data CSV ---
    skyline_file = f"PFS_SkySubQA_pfsMerged_SkyLineResiduals_Visits={visit_str}_Collections={collections_safe}.csv"
    df_skyline = pd.DataFrame(all_rows_skyline).sort_values(by="Visit")
    sl_cols = ["Visit", "CatId", "Fiberid", "Spectrograph"] + [f"SkyLineResidual_pct_{arm}" for arm in ARMS]
    df_skyline = df_skyline[sl_cols]
    df_skyline.to_csv(skyline_file, index=False, float_format="%.6f")

    # --- Continuum fiber data CSV ---
    continuum_file = f"PFS_SkySubQA_pfsMerged_ContinuumResiduals_Visits={visit_str}_Collections={collections_safe}.csv"
    df_cont = pd.DataFrame(all_rows_cont).sort_values(by="Visit")
    ct_cols = ["Visit", "CatId", "Fiberid", "Spectrograph"]
    for arm in ARMS:
        ct_cols += [f"FluxContinuum_{arm}", f"SkyContinuum_{arm}"]
    df_cont = df_cont[ct_cols]
    df_cont.to_csv(continuum_file, index=False, float_format="%.6f")

    # --- Summary CSV ---
    summary_file = f"PFS_SkySubQA_pfsMerged_Summary_Visits={visit_str}_Collections={collections_safe}.csv"
    df_summary = pd.DataFrame({
        "Visit":                        [v[0] for v in summary_results],
        "CatId":                        [v[1] for v in summary_results],
        "SkyLineResidual_pct_median_b": [v[2] for v in summary_results],
        "SkyLineResidual_pct_median_r": [v[3] for v in summary_results],
        "SkyLineResidual_pct_median_n": [v[4] for v in summary_results],
        "FluxContinuum_median_b":       [v[5] for v in summary_results],
        "FluxContinuum_median_r":       [v[6] for v in summary_results],
        "FluxContinuum_median_n":       [v[7] for v in summary_results],
        "SkyContinuum_median_b":        [v[8] for v in summary_results],
        "SkyContinuum_median_r":        [v[9] for v in summary_results],
        "SkyContinuum_median_n":        [v[10] for v in summary_results],
    })

    # Visit-level scoring for median spectra visit selection (abs offset + spread across all arms)
    cont_abs_map    = {}
    cont_spread_map = {}
    for v in visits_order:
        df_v = df_cont[df_cont["Visit"] == v]
        all_vals = []
        for arm in ARMS:
            all_vals.extend(df_v[f"FluxContinuum_{arm}"].dropna().tolist())
        arr = np.array(all_vals)
        arr_finite = arr[np.isfinite(arr)]
        if len(arr_finite) > 0:
            cont_abs_map[v] = float(np.nanmedian(np.abs(arr_finite)))
        else:
            cont_abs_map[v] = np.nan
        if len(arr_finite) > 1:
            cont_spread_map[v] = float(np.percentile(arr_finite, 84) - np.percentile(arr_finite, 16))
        else:
            cont_spread_map[v] = np.nan

    df_summary["ContinuumFlux_median_abs"] = df_summary["Visit"].map(cont_abs_map)
    df_summary["ContinuumFlux_spread"]     = df_summary["Visit"].map(cont_spread_map)
    df_summary.to_csv(summary_file, index=False, float_format="%.6f")

    n_skyline = len(df_skyline["Visit"].unique())
    n_cont    = len(df_cont["Visit"].unique())
    n_summary = len(df_summary)

    print(f"\n{'='*60}")
    print(f"  Sky Fiber QA — Per-Visit Processing")
    print(f"{'='*60}")
    print(f"  Total visits requested : {len(visits_order)}")
    print(f"  Visits completed       : {len(summary_results)}")
    print(f"  Visits failed          : {len(visits_order) - len(summary_results)}")
    print(f"{'='*60}")
    print(f"  CSV Output files")
    print(f"{'='*60}")
    print(f"  Sky line data  ({n_skyline:3d} visits) : {skyline_file}")
    print(f"  Summary        ({n_summary:3d} visits) : {summary_file}")
    print(f"  Continuum data ({n_cont:3d} visits) : {continuum_file}")
    print(f"{'='*60}")

    return df_summary, skyline_file, summary_file, continuum_file, visits_order, collections_safe


# ==== SKY LINE LINE PLOTS ====
def plot_skyline_lines_merged(skyline_file, collections, collections_safe, visits_order, repo):
    visit_str = f"{visits_order[0]}-{visits_order[-1]}"
    pdf_name  = f"PFS_SkySubQA_pfsMerged_SkyLinePlots_Visits={visit_str}_Collections={collections_safe}.pdf"

    df_sky = pd.read_csv(skyline_file)
    sky_visits = []
    for visit in visits_order:
        df_v = df_sky[df_sky["Visit"] == visit]
        if len(df_v) == 0:
            continue
        if any(len(df_v[f"SkyLineResidual_pct_{arm}"].dropna()) > 0 for arm in ARMS):
            sky_visits.append(visit)

    sky_data = {arm: [] for arm in ARMS}
    for visit in sky_visits:
        df_v = df_sky[df_sky["Visit"] == visit]
        for arm in ARMS:
            data = df_v[f"SkyLineResidual_pct_{arm}"].dropna().values
            sky_data[arm].append(data if len(data) > 0 else np.array([np.nan]))

    sky_med = {arm: [float(np.nanmedian(d)) for d in sky_data[arm]] for arm in ARMS}
    sky_p16 = {arm: [float(np.nanpercentile(d, 16)) for d in sky_data[arm]] for arm in ARMS}
    sky_p84 = {arm: [float(np.nanpercentile(d, 84)) for d in sky_data[arm]] for arm in ARMS}
    all_sp16 = [v for arm in ARMS for v in sky_p16[arm] if np.isfinite(v)]
    all_sp84 = [v for arm in ARMS for v in sky_p84[arm] if np.isfinite(v)]
    if all_sp16 and all_sp84:
        pad_sky = (np.percentile(all_sp84, 98) - np.percentile(all_sp16, 2)) * 0.15
        ylim_lo_sky = np.percentile(all_sp16, 2) - pad_sky
        ylim_hi_sky = np.percentile(all_sp84, 98) + pad_sky
    else:
        ylim_lo_sky, ylim_hi_sky = -10, 10

    sky_chunks = [list(range(i, min(i + VISITS_PER_PAGE, len(sky_visits))))
                  for i in range(0, len(sky_visits), VISITS_PER_PAGE)]
    n_sky_pages = len(sky_chunks)

    with PdfPages(pdf_name) as pdf:
        # --- Sky-line line plots: 3 arm median lines overlaid with ±1σ bands ---
        _section_page(pdf, "Sky Line Residual Line Plot", color='#1b7837',
                      visit_str=visit_str, collections=collections, repo=repo)
        for page_idx, idx_chunk in enumerate(sky_chunks):
            chunk_visits = [sky_visits[i] for i in idx_chunk]
            n = len(chunk_visits)
            page_label = f" (Page {page_idx + 1}/{n_sky_pages})" if n_sky_pages > 1 else ""

            fig, ax = plt.subplots(figsize=(max(12, n * 0.3), 6))
            for arm in ARMS:
                chunk_med = [sky_med[arm][i] for i in idx_chunk]
                chunk_p16 = [sky_p16[arm][i] for i in idx_chunk]
                chunk_p84 = [sky_p84[arm][i] for i in idx_chunk]
                ax.fill_between(range(n), chunk_p16, chunk_p84,
                                color=ARM_COLORS[arm], alpha=0.15)
                ax.plot(range(n), chunk_med, marker='o', color=ARM_COLORS[arm],
                        linewidth=1.2, markersize=4, label=ARM_LABELS[arm])
            ax.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.7)
            ax.set_xticks(range(n))
            ax.set_xticklabels(chunk_visits, rotation=90)
            ax.set_xlabel('Visit')
            ax.set_ylabel("Residual flux / sky-line flux [%]")
            ax.set_ylim(ylim_lo_sky, ylim_hi_sky)
            ax.set_title(f"Sky-Line Residuals in PFSMerged SKY Fibers per Visit (All Arms)\n"
                         f"Collections = {collections}{page_label}")
            handles, _ = ax.get_legend_handles_labels()
            handles.append(Patch(facecolor='gray', alpha=0.3, edgecolor='none', label='16th–84th percentile of fibers'))
            ax.legend(handles=handles, loc='upper left', fancybox=True, framealpha=0.5)
            ax.grid(True, alpha=0.4)
            ax.yaxis.set_minor_locator(AutoMinorLocator())
            ax.grid(True, axis="y", which="minor", linestyle=":", alpha=0.3)
            fig.tight_layout()
            _save_raster(pdf)
            plt.close()

    skipped = [v for v in visits_order if v not in sky_visits]
    print(f"\n{'='*60}")
    print(f"  Sky Line QA Line Plots")
    print(f"{'='*60}")
    print(f"  Total visits            : {len(visits_order)}")
    print(f"  Visits plotted          : {len(sky_visits)}")
    print(f"  Visits skipped (no data): {len(skipped)}  {skipped if skipped else ''}")
    print(f"{'='*60}")
    print(f"  Saved: {pdf_name}")
    print(f"{'='*60}")


# ==== SKY LINE HISTOGRAMS: ONE PAGE PER VISIT ====
def plot_skyline_histograms_merged(skyline_file, collections, collections_safe, visits_order, repo):
    visit_str = f"{visits_order[0]}-{visits_order[-1]}"
    pdf_name  = f"PFS_SkySubQA_pfsMerged_SkyLineHistograms_Visits={visit_str}_Collections={collections_safe}.pdf"
    df_sky = pd.read_csv(skyline_file)
    plotted = []

    with PdfPages(pdf_name) as pdf:
        # --- Per-visit histograms: 3 arms overlaid, dynamic x-limits ---
        _section_page(pdf, "Sky Line Residual Histogram", color='#762a83',
                      visit_str=visit_str, collections=collections, repo=repo)
        for visit in visits_order:
            df_v = df_sky[df_sky["Visit"] == visit]
            arm_data_visit = {arm: df_v[f"SkyLineResidual_pct_{arm}"].dropna().values for arm in ARMS}
            if all(len(d) == 0 for d in arm_data_visit.values()):
                continue

            all_vals = np.concatenate([d for d in arm_data_visit.values() if len(d) > 0])
            x_abs = min(10.0, max(abs(np.nanpercentile(all_vals, 2)),
                                  abs(np.nanpercentile(all_vals, 98))) * 1.1)
            x_abs = max(x_abs, 1.0)
            shared_bins = np.arange(-x_abs, x_abs + 0.25, 0.25)

            fig, ax = plt.subplots(figsize=(8, 5))
            for arm in ARMS:
                data = arm_data_visit[arm]
                if len(data) == 0:
                    continue
                ax.hist(data, bins=shared_bins, color=ARM_COLORS[arm], alpha=0.4,
                        edgecolor=ARM_COLORS[arm], linewidth=0.5,
                        weights=np.ones(len(data)) / len(data) * 100,
                        label=ARM_LABELS[arm])
            ax.axvline(x=0, color='red', linestyle='--', linewidth=1, alpha=0.7)
            ax.set_xlabel("Fiber sky-line residual [% of sky-line flux]")
            ax.set_ylabel("% of SKY fibers")
            ax.set_xlim(-x_abs, x_abs)
            ax.set_title(f"Distribution of Sky-Line Residuals Across PFSMerged SKY Fibers, Visit {visit}\n"
                         f"Collections = {collections}")
            ax.legend(loc='upper left', fancybox=True, framealpha=0.5, fontsize=8)
            ax.grid(True, alpha=0.4)
            ax.minorticks_on()
            fig.tight_layout()
            _save_raster(pdf)
            plt.close()
            plotted.append(visit)

    skipped = [v for v in visits_order if v not in plotted]
    print(f"\n{'='*60}")
    print(f"  Sky Line QA Histograms")
    print(f"{'='*60}")
    print(f"  Total visits            : {len(visits_order)}")
    print(f"  Visits plotted          : {len(plotted)}")
    print(f"  Visits skipped (no data): {len(skipped)}  {skipped if skipped else ''}")
    print(f"{'='*60}")
    print(f"  Saved: {pdf_name}")
    print(f"{'='*60}")


# ==== CONTINUUM PLOTS: LINE PLOTS PER ARM ====
def plot_continuum_plots_merged(continuum_file, collections, collections_safe, visits_order, repo):
    visit_str = f"{visits_order[0]}-{visits_order[-1]}"
    pdf_name  = f"PFS_SkySubQA_pfsMerged_ContinuumPlots_Visits={visit_str}_Collections={collections_safe}.pdf"

    with PdfPages(pdf_name) as pdf:
        df_cont = pd.read_csv(continuum_file)

        all_data_flux  = {arm: [] for arm in ARMS}
        all_data_ratio = {arm: [] for arm in ARMS}
        valid_visits   = []

        for visit in visits_order:
            df_v = df_cont[df_cont["Visit"] == visit]
            if len(df_v) == 0:
                continue
            valid_visits.append(visit)
            for arm in ARMS:
                flux_col = f"FluxContinuum_{arm}"
                sky_col  = f"SkyContinuum_{arm}"
                df_valid = df_v[[flux_col, sky_col]].dropna()
                f_arr    = df_valid[flux_col].to_numpy()
                s_arr    = df_valid[sky_col].to_numpy()
                all_data_flux[arm].append(f_arr if len(f_arr) > 0 else np.array([np.nan]))
                if len(f_arr) > 0:
                    ratio = (f_arr / s_arr) * 100
                    ratio_clean = ratio[np.isfinite(ratio)]
                    all_data_ratio[arm].append(
                        ratio_clean if len(ratio_clean) > 0 else np.array([np.nan]))
                else:
                    all_data_ratio[arm].append(np.array([np.nan]))

        n_valid = len(valid_visits)

        # Per-arm per-visit stats for line plots
        flux_med  = {arm: [float(np.nanmedian(d))         for d in all_data_flux[arm]]  for arm in ARMS}
        flux_p16  = {arm: [float(np.nanpercentile(d, 16)) for d in all_data_flux[arm]]  for arm in ARMS}
        flux_p84  = {arm: [float(np.nanpercentile(d, 84)) for d in all_data_flux[arm]]  for arm in ARMS}
        ratio_med = {arm: [float(np.nanmedian(d))         for d in all_data_ratio[arm]] for arm in ARMS}
        ratio_p16 = {arm: [float(np.nanpercentile(d, 16)) for d in all_data_ratio[arm]] for arm in ARMS}
        ratio_p84 = {arm: [float(np.nanpercentile(d, 84)) for d in all_data_ratio[arm]] for arm in ARMS}

        # Global y-limits: flux line
        all_fp16 = [v for arm in ARMS for v in flux_p16[arm] if np.isfinite(v)]
        all_fp84 = [v for arm in ARMS for v in flux_p84[arm] if np.isfinite(v)]
        if all_fp16 and all_fp84:
            pad_fl = (np.percentile(all_fp84, 98) - np.percentile(all_fp16, 2)) * 0.15
            ylim_lo_flux_line = np.percentile(all_fp16, 2)  - pad_fl
            ylim_hi_flux_line = np.percentile(all_fp84, 98) + pad_fl
        else:
            ylim_lo_flux_line, ylim_hi_flux_line = -100, 100

        # Global y-limits: ratio line
        all_rp16 = [v for arm in ARMS for v in ratio_p16[arm] if np.isfinite(v)]
        all_rp84 = [v for arm in ARMS for v in ratio_p84[arm] if np.isfinite(v)]
        if all_rp16 and all_rp84:
            pad_rl = (np.percentile(all_rp84, 98) - np.percentile(all_rp16, 2)) * 0.15
            ylim_lo_ratio_line = np.percentile(all_rp16, 2)  - pad_rl
            ylim_hi_ratio_line = np.percentile(all_rp84, 98) + pad_rl
        else:
            ylim_lo_ratio_line, ylim_hi_ratio_line = -10, 10

        chunks  = [list(range(i, min(i + VISITS_PER_PAGE, n_valid)))
                   for i in range(0, n_valid, VISITS_PER_PAGE)]
        n_pages = len(chunks)

        # ---- Flux continuum line plots (3 arm lines overlaid) ----
        _section_page(pdf, "Residual Continuum", color='#2166ac',
                      visit_str=visit_str, collections=collections, repo=repo)
        for page_idx, idx_chunk in enumerate(chunks):
            chunk_visits = [valid_visits[i] for i in idx_chunk]
            n = len(chunk_visits)
            page_label = f" (Page {page_idx + 1}/{n_pages})" if n_pages > 1 else ""

            fig, ax = plt.subplots(figsize=(max(12, n * 0.3), 6))
            for arm in ARMS:
                chunk_med = [flux_med[arm][i] for i in idx_chunk]
                chunk_p16 = [flux_p16[arm][i] for i in idx_chunk]
                chunk_p84 = [flux_p84[arm][i] for i in idx_chunk]
                ax.fill_between(range(n), chunk_p16, chunk_p84,
                                color=ARM_COLORS[arm], alpha=0.15)
                ax.plot(range(n), chunk_med, marker='o', color=ARM_COLORS[arm],
                        linewidth=1.2, markersize=4, label=ARM_LABELS[arm])
            ax.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.7)
            ax.set_xticks(range(n))
            ax.set_xticklabels(chunk_visits, rotation=90)
            ax.set_xlabel('Visit')
            ax.set_ylabel("Residual continuum [e-/nm]")
            ax.set_ylim(ylim_lo_flux_line, ylim_hi_flux_line)
            ax.set_title(f"Residual Continuum in PFSMerged SKY Fibers per Visit (All Arms)\n"
                         f"Collections={collections}{page_label}")
            handles, _ = ax.get_legend_handles_labels()
            handles.append(Patch(facecolor='gray', alpha=0.3, edgecolor='none', label='16th–84th percentile of fibers'))
            ax.legend(handles=handles, loc='upper left', fancybox=True, framealpha=0.5)
            ax.grid(True, alpha=0.4)
            ax.yaxis.set_minor_locator(AutoMinorLocator())
            ax.grid(True, axis="y", which="minor", linestyle=":", alpha=0.3)
            fig.tight_layout()
            _save_raster(pdf)
            plt.close()

        # ---- Flux/Sky ratio line plots (3 arm lines overlaid) ----
        _section_page(pdf, "Residual Continuum / Sky Continuum", color='#b2182b',
                      visit_str=visit_str, collections=collections, repo=repo)
        for page_idx, idx_chunk in enumerate(chunks):
            chunk_visits = [valid_visits[i] for i in idx_chunk]
            n = len(chunk_visits)
            page_label = f" (Page {page_idx + 1}/{n_pages})" if n_pages > 1 else ""

            fig, ax = plt.subplots(figsize=(max(12, n * 0.3), 6))
            for arm in ARMS:
                chunk_med = [ratio_med[arm][i] for i in idx_chunk]
                chunk_p16 = [ratio_p16[arm][i] for i in idx_chunk]
                chunk_p84 = [ratio_p84[arm][i] for i in idx_chunk]
                ax.fill_between(range(n), chunk_p16, chunk_p84,
                                color=ARM_COLORS[arm], alpha=0.15)
                ax.plot(range(n), chunk_med, marker='o', color=ARM_COLORS[arm],
                        linewidth=1.2, markersize=4, label=ARM_LABELS[arm])
            ax.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.7)
            ax.set_xticks(range(n))
            ax.set_xticklabels(chunk_visits, rotation=90)
            ax.set_xlabel('Visit')
            ax.set_ylabel("Residual continuum / sky continuum [%]")
            ax.set_ylim(ylim_lo_ratio_line, ylim_hi_ratio_line)
            ax.set_title(f"Residual Continuum Relative to Sky Continuum in PFSMerged SKY Fibers per Visit (All Arms)\n"
                         f"Collections={collections}{page_label}")
            handles, _ = ax.get_legend_handles_labels()
            handles.append(Patch(facecolor='gray', alpha=0.3, edgecolor='none', label='16th–84th percentile of fibers'))
            ax.legend(handles=handles, loc='upper left', fancybox=True, framealpha=0.5)
            ax.grid(True, alpha=0.4)
            ax.yaxis.set_minor_locator(AutoMinorLocator())
            ax.grid(True, axis="y", which="minor", linestyle=":", alpha=0.3)
            fig.tight_layout()
            _save_raster(pdf)
            plt.close()

    visits_no_data = [v for v in visits_order if v not in valid_visits]
    print(f"\n{'='*60}")
    print(f"  Sky line and continuum line plots")
    print(f"{'='*60}")
    print(f"  Total visits            : {len(visits_order)}")
    print(f"  Visits plotted          : {n_valid}")
    print(f"  Visits skipped (no data): {len(visits_no_data)}  {visits_no_data if visits_no_data else ''}")
    print(f"{'='*60}")
    print(f"  Saved: {pdf_name}")
    print(f"{'='*60}")


# ==== HELPER: PLOT MEDIAN SPECTRA (4-PANEL LAYOUT) FOR A LIST OF VISITS ====
def _plot_median_spectra_merged(visit_list, collections, df_skyline, repo, pdf, label, refLines, task):
    visits_ok, visits_nodata, visits_failed = [], [], []

    for visit in visit_list:
        print(f"\n=== [{label}] Processing Visit {visit} ===")

        df_visit_fibers = df_skyline[
            (df_skyline["Visit"] == visit) &
            (df_skyline[[f"SkyLineResidual_pct_{arm}" for arm in ARMS]].notna().any(axis=1))
        ].copy()

        if len(df_visit_fibers) == 0:
            print(f"  [SKIP] Visit {visit}: no SKY fibers with sky line data found.")
            visits_nodata.append(visit)
            continue

        try:
            butler = Butler(repo, collections=collections)
            pfsMerged_visit = butler.get('pfsMerged', visit=visit)

            fiberid_all = df_visit_fibers["Fiberid"].to_numpy()

            # Use a non-spectrograph-2 fiber as the wavelength reference and template
            ref_pfsMerged = None
            for fid in fiberid_all:
                candidate = pfsMerged_visit.select(fiberId=fid)
                if candidate.spectrograph[0] != 2:
                    ref_pfsMerged = candidate
                    break
            if ref_pfsMerged is None:
                ref_pfsMerged = pfsMerged_visit.select(fiberId=fiberid_all[0])
            wav_common = ref_pfsMerged.wavelength[0]

            # Stack fluxes with uniform quality masking: any pixel flagged bad or
            # with zero/invalid norm is excluded for every fiber, regardless of
            # spectrograph or arm — bad data is dropped by matching the data itself.
            flux_arrays = []
            norm_arrays = []
            for fid in fiberid_all:
                try:
                    pfs_fiber  = pfsMerged_visit.select(fiberId=fid)
                    pixels_bad = (pfs_fiber.mask & pfs_fiber.flags.get(
                        'BAD', 'CR', 'SAT', 'NO_DATA')) != 0
                    flux = pfs_fiber.flux[0].copy().astype(np.float64)
                    norm = pfs_fiber.norm[0].copy().astype(np.float64)
                    norm_zero       = ~np.isfinite(norm) | (np.abs(norm) < 1e-10)
                    effectively_bad = pixels_bad[0] | norm_zero
                    flux[effectively_bad] = np.nan
                    norm[effectively_bad] = np.nan
                    flux_arrays.append(flux)
                    norm_arrays.append(norm)
                except Exception as e:
                    print(f"    Visit {visit} fiber {fid} skipped: {e}")
                    continue

            if not flux_arrays:
                visits_nodata.append(visit)
                continue

            flux_stack = np.vstack(flux_arrays)
            norm_stack = np.vstack(norm_arrays)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                median_flux = np.nanmedian(flux_stack, axis=0)
                median_norm = np.nanmedian(norm_stack, axis=0).astype(np.float32)
                p16_flux    = np.nanpercentile(flux_stack, 16, axis=0)
                p84_flux    = np.nanpercentile(flux_stack, 84, axis=0)
                p2_flux     = np.nanpercentile(flux_stack,  2, axis=0)
                p98_flux    = np.nanpercentile(flux_stack, 98, axis=0)

            # Fit continuum on median spectrum
            nan_mask = np.isnan(median_flux)
            median_flux_for_fit = np.where(nan_mask, 0.0, median_flux).astype(np.float32)
            try:
                spectra_med = SpectrumSet.fromPfsArm(ref_pfsMerged)
                for s in spectra_med:
                    s.setFlux(np.ascontiguousarray(median_flux_for_fit, dtype=np.float32))
                    s.norm = np.ascontiguousarray(median_norm, dtype=np.float32)
                    new_mask = s.mask.array.copy()
                    new_mask[0, nan_mask] = ref_pfsMerged.flags['NO_DATA']
                    s.mask.array[:] = new_mask
                cont_fit    = task.run(spectra_med, refLines)
                cont_median = (cont_fit * median_norm[np.newaxis, :])[0].copy().astype(np.float64)
                cont_median[nan_mask] = np.nan
            except Exception:
                cont_median = np.full_like(median_flux, np.nan)
            plt.close("all")

            # Y-limits: full spectrum top panel
            band_lo  = np.nanpercentile(p16_flux, 20)
            band_hi  = np.nanpercentile(p84_flux, 80)
            pad_full = (band_hi - band_lo) * 0.10
            ylim_full = (band_lo - pad_full, band_hi + pad_full)

            # Per-arm y-limits from clean extraction range, then share the widest across all arms
            arm_ylims = {}
            for arm in ARMS:
                lo, hi = CONT_RANGES[arm]
                mask_a = (wav_common >= lo) & (wav_common <= hi)
                flux_a = median_flux[mask_a]
                plo, phi = ARM_YLIM_PCTS[arm]
                a_lo  = np.nanpercentile(flux_a, plo)
                a_hi  = np.nanpercentile(flux_a, phi)
                a_pad = (a_hi - a_lo) * 0.10
                arm_ylims[arm] = (a_lo - a_pad, a_hi + a_pad)
            valid_bounds = [(lo, hi) for lo, hi in arm_ylims.values()
                            if np.isfinite(lo) and np.isfinite(hi)]
            if valid_bounds:
                shared_lo = min(v[0] for v in valid_bounds)
                shared_hi = max(v[1] for v in valid_bounds)
            else:
                shared_lo, shared_hi = -10, 10

            # 4-panel figure: full spectrum on top, 3 arm zoom panels on bottom
            fig = plt.figure(figsize=(16, 12))
            gs  = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.42, wspace=0.3)
            ax_top = fig.add_subplot(gs[0, :])
            ax_arm = {'b': fig.add_subplot(gs[1, 0]),
                      'r': fig.add_subplot(gs[1, 1]),
                      'n': fig.add_subplot(gs[1, 2])}

            ax_top.fill_between(wav_common, p2_flux, p98_flux,
                                color='gray', alpha=0.15, label='2nd–98th %ile')
            ax_top.fill_between(wav_common, p16_flux, p84_flux,
                                color='gray', alpha=0.30, label='16th–84th %ile')
            ax_top.plot(wav_common, median_flux, color='blue',   linewidth=0.5,
                        label=f'Median flux  (N={len(flux_arrays)})')
            ax_top.plot(wav_common, cont_median, color='orange', linewidth=1.2,
                        label='Continuum fit')
            ax_top.axhline(0, color='black', linestyle=':', linewidth=1.5, alpha=0.8)
            ax_top.set_xlim(float(wav_common.min()), float(wav_common.max()))
            ax_top.set_ylim(*ylim_full)
            ax_top.set_xlabel("Wavelength [nm]")
            ax_top.set_ylabel("Flux [e-/nm]")
            ax_top.set_title(
                f"PFSMerged ALL SKY Fibers Median Spectrum  Visit={visit}  [{label}]\n"
                f"Collections={collections}")
            ax_top.legend(fontsize=8, loc='upper left', fancybox=True, framealpha=0.5)
            ax_top.minorticks_on()
            ax_top.grid(True, alpha=0.3)

            for arm, ax_a in ax_arm.items():
                flo, fhi = ARM_FULL_RANGES[arm]
                mask_a = (wav_common >= flo) & (wav_common <= fhi)
                wav_a  = wav_common[mask_a]
                flux_a = median_flux[mask_a]
                cont_a = cont_median[mask_a]

                if len(wav_a) == 0:
                    ax_a.set_visible(False)
                    continue

                ax_a.plot(wav_a, flux_a, color=ARM_COLORS[arm], linewidth=0.5, label='Median flux')
                ax_a.plot(wav_a, cont_a, color='black',          linewidth=1.2, label='Continuum fit')
                ax_a.axhline(0, color='black', linestyle=':', linewidth=1.2, alpha=0.8)
                ax_a.set_xlim(flo, fhi)
                ax_a.set_ylim(shared_lo, shared_hi)
                ax_a.set_xlabel("Wavelength [nm]")
                ax_a.set_ylabel("Flux [e-/nm]")
                median = _continuum_median(wav_common, cont_median, arm)
                value = f"{median:.2f}" if np.isfinite(median) else "nan"
                ax_a.set_title(f"{ARM_LABELS[arm]} - Continuum (Median) = {value} e-/nm")
                ax_a.legend(fontsize=7, loc='upper left', fancybox=True, framealpha=0.5)
                ax_a.minorticks_on()
                ax_a.grid(True, alpha=0.3)

            fig.tight_layout()
            _save_raster(pdf)
            plt.close()
            gc.collect()

            print(f"  [OK]   Visit {visit}: plotted successfully ({len(flux_arrays)} SKY fibers).")
            visits_ok.append(visit)

        except Exception as e:
            plt.close('all')
            print(f"  [FAIL] Visit {visit}: {e}")
            visits_failed.append(visit)

    print(f"\n{'='*55}")
    print(f"  Median Spectra Plot Summary [{label}]")
    print(f"{'='*55}")
    print(f"  Total visits        : {len(visit_list)}")
    print(f"  Successfully plotted: {len(visits_ok)}")
    print(f"  Skipped (no data)   : {len(visits_nodata)}  {visits_nodata if visits_nodata else ''}")
    print(f"  Failed (error)      : {len(visits_failed)}  {visits_failed if visits_failed else ''}")
    print(f"{'='*55}")


# ==== MEDIAN SPECTRA FOR SAMPLED VISITS: BEST / WORST BY OFFSET ====
def plot_pfs_merged_spectra(collections, collections_safe, visits_order, skyline_file, summary_file, repo, n_plot):
    df_s = pd.read_csv(summary_file)
    df_s = df_s[df_s["Visit"].isin(visits_order)].copy()
    # ContinuumFlux_median_abs is the median |fiber continuum| across arms.
    # A blank value means the visit had no finite fiber-arm residuals, and a
    # blank would otherwise rank as closest to zero.
    n_before = len(df_s)
    df_s = df_s.dropna(subset=["ContinuumFlux_median_abs"]).copy()
    df_s["_score"] = df_s["ContinuumFlux_median_abs"]

    visit_str = f"{visits_order[0]}-{visits_order[-1]}"
    pdf_name  = f"PFS_SkySubQA_pfsMerged_MedianSpectra_Visits={visit_str}_Collections={collections_safe}.pdf"

    # Closest to zero, then farthest. The absolute value was taken per fiber,
    # so opposite fibers and arms do not cancel.
    good_visits = (df_s.nsmallest(min(n_plot, len(df_s)), "_score")
                      .sort_values("_score", ascending=True)["Visit"].tolist())
    worst_visits = (df_s.nlargest(min(n_plot, len(df_s)), "_score")
                       .sort_values("_score", ascending=False)["Visit"].tolist())

    n_total_sampled = len(good_visits) + len(worst_visits)
    print(f"\n  Median spectra: {len(visits_order)} total visits, plotting {n_total_sampled} sampled")
    print(f"    Ranked visits : {len(df_s)}  |  Skipped, missing score : {n_before - len(df_s)}")
    print(f"    Best          : {len(good_visits)}  |  Worst : {len(worst_visits)}")

    # Compute once and share across both visit sections
    refLines   = _sky_lines()
    task       = FitContinuumTask(FitContinuumTask.ConfigClass())
    df_skyline = pd.read_csv(skyline_file)

    def _section_page(pdf, title, color, visits):
        fig, ax = plt.subplots(figsize=(16, 6))
        ax.axis('off')
        ax.text(0.5, 0.80, title, transform=ax.transAxes,
                fontsize=28, fontweight='bold', ha='center', va='center', color=color)
        ax.text(0.5, 0.45,
                f"Repo = {repo}\n"
                f"Collections = {collections}\n"
                f"Total visits = {len(visits_order)}\n"
                f"Visits plotted = {len(visits)}",
                transform=ax.transAxes, fontsize=14, ha='center', va='center', linespacing=1.8)
        # All visits of the section on one line; the page widens if the list is long.
        ax.text(0.5, 0.12, ", ".join(str(visit) for visit in visits),
                transform=ax.transAxes, fontsize=10, ha='center', va='center')
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

    with PdfPages(pdf_name) as pdf:
        _section_page(pdf, "Best Visits", '#2166ac', good_visits)
        _plot_median_spectra_merged(good_visits, collections, df_skyline,
                             repo, pdf, label="BEST",
                             refLines=refLines, task=task)

        _section_page(pdf, "Worst Visits", '#b2182b', worst_visits)
        _plot_median_spectra_merged(worst_visits, collections, df_skyline,
                             repo, pdf, label="WORST",
                             refLines=refLines, task=task)

    print(f"{'='*55}")
    print(f"  Saved: {pdf_name}")
    print(f"{'='*55}")


# ==== pfsCalibrated ====

# ==== PER-VISIT WORKER: SKY LINES + CONTINUUM FOR ALL ARMS ====
def skysub_all_calibrated(visit, collections, repo):
    butler = Butler(repo, collections=collections)
    pfsConfig = butler.get('pfsConfig', dict(visit=visit))
    catids = _visit_catids(pfsConfig)
    calibrated = butler.get('pfsCalibrated', visit=visit)

    sky_index = [i for i in range(len(pfsConfig))
                 if (pfsConfig.targetType[i] == datamodel.TargetType.SKY) and
                    (pfsConfig.fiberStatus[i] == datamodel.FiberStatus.GOOD)]

    lines = _sky_lines()
    task = FitContinuumTask(FitContinuumTask.ConfigClass())

    kept_fiberid      = []
    kept_objid        = []
    kept_catid        = []
    kept_spectrograph = []
    skyline_fib   = {arm: [] for arm in ARMS}
    cont_flux_fib = {arm: [] for arm in ARMS}
    cont_sky_fib  = {arm: [] for arm in ARMS}

    for i in sky_index:
        fid = int(pfsConfig.fiberId[i])
        try:
            catid = int(pfsConfig.catId[i])
            objid = int(pfsConfig.objId[i])
            spectrum = calibrated[catid, objid]
            if getattr(spectrum, 'sky', None) is None:
                raise ValueError("spectrum has no sky array")
            fib_skyline, fib_contflux, fib_contsky = _measure_object(spectrum, task, lines)

            kept_fiberid.append(fid)
            kept_objid.append(objid)
            kept_catid.append(_catid_value(catid))
            kept_spectrograph.append(int(pfsConfig.spectrograph[i]))
            for arm in ARMS:
                skyline_fib[arm].append(fib_skyline[arm])
                cont_flux_fib[arm].append(fib_contflux[arm])
                cont_sky_fib[arm].append(fib_contsky[arm])

        except Exception as e:
            plt.close("all")
            print(f"    Visit {visit} fiber {fid} skipped: {e}")
            continue

    return (visit, kept_fiberid, kept_objid, kept_catid, kept_spectrograph,
            skyline_fib, cont_flux_fib, cont_sky_fib,
            len(sky_index), len(kept_fiberid), catids)


# ==== PARALLEL PROCESSING AND CSV OUTPUT ====
def process_visits_calibrated(visits, collections, cpu_cores, repo):
    all_rows_skyline = []
    all_rows_cont    = []
    summary_results  = []
    visits_order     = visits
    collections_safe = collections.replace('/', '_')

    with ProcessPoolExecutor(max_workers=cpu_cores) as executor:
        futures = {executor.submit(skysub_all_calibrated, visit, collections, repo): visit
                   for visit in visits_order}
        for future in as_completed(futures):
            visit = futures[future]
            try:
                (visit_done, fiberids, objids, fiber_catids, spectrographs,
                 skyline_fib, cont_flux_fib, cont_sky_fib,
                 fibers_attempted, fibers_kept, catids) = future.result()

                fibers_dropped = fibers_attempted - fibers_kept
                print(f"  Visit {visit_done}: {fibers_kept}/{fibers_attempted} SKY fibers good"
                      f"  ({fibers_dropped} dropped)")

                for i, (fid, fiber_catid, spec) in enumerate(zip(fiberids, fiber_catids, spectrographs)):
                    row_sl = {"Visit": visit_done, "CatId": fiber_catid, "Objid": objids[i],
                              "Fiberid": fid, "Spectrograph": spec}
                    row_ct = {"Visit": visit_done, "CatId": fiber_catid, "Objid": objids[i],
                              "Fiberid": fid, "Spectrograph": spec}
                    for arm in ARMS:
                        row_sl[f"SkyLineResidual_pct_{arm}"] = skyline_fib[arm][i]
                        row_ct[f"FluxContinuum_{arm}"]        = cont_flux_fib[arm][i]
                        row_ct[f"SkyContinuum_{arm}"]         = cont_sky_fib[arm][i]
                    all_rows_skyline.append(row_sl)
                    all_rows_cont.append(row_ct)

                summary_results.append((
                    visit_done,
                    catids,
                    np.nanmedian(skyline_fib['b'])   if skyline_fib['b']   else np.nan,
                    np.nanmedian(skyline_fib['r'])   if skyline_fib['r']   else np.nan,
                    np.nanmedian(skyline_fib['n'])   if skyline_fib['n']   else np.nan,
                    np.nanmedian(cont_flux_fib['b']) if cont_flux_fib['b'] else np.nan,
                    np.nanmedian(cont_flux_fib['r']) if cont_flux_fib['r'] else np.nan,
                    np.nanmedian(cont_flux_fib['n']) if cont_flux_fib['n'] else np.nan,
                    np.nanmedian(cont_sky_fib['b'])  if cont_sky_fib['b']  else np.nan,
                    np.nanmedian(cont_sky_fib['r'])  if cont_sky_fib['r']  else np.nan,
                    np.nanmedian(cont_sky_fib['n'])  if cont_sky_fib['n']  else np.nan,
                ))

            except Exception as exc:
                print(f"  Visit {visit} FAILED: {exc}")

    summary_results.sort(key=lambda x: visits_order.index(x[0]))
    visit_str = f"{visits_order[0]}-{visits_order[-1]}"

    if not all_rows_skyline:
        raise RuntimeError(
            f"No usable SKY fibers in any of the {len(visits_order)} pfsCalibrated visits. "
            f"See the per-visit messages above.")

    # --- Sky line data CSV ---
    skyline_file = f"PFS_SkySubQA_pfsCalibrated_SkyLineResiduals_Visits={visit_str}_Collections={collections_safe}.csv"
    df_skyline = pd.DataFrame(all_rows_skyline).sort_values(by="Visit")
    sl_cols = ["Visit", "CatId", "Objid", "Fiberid", "Spectrograph"] + [f"SkyLineResidual_pct_{arm}" for arm in ARMS]
    df_skyline = df_skyline[sl_cols]
    df_skyline.to_csv(skyline_file, index=False, float_format="%.6f")

    # --- Continuum fiber data CSV ---
    continuum_file = f"PFS_SkySubQA_pfsCalibrated_ContinuumResiduals_Visits={visit_str}_Collections={collections_safe}.csv"
    df_cont = pd.DataFrame(all_rows_cont).sort_values(by="Visit")
    ct_cols = ["Visit", "CatId", "Objid", "Fiberid", "Spectrograph"]
    for arm in ARMS:
        ct_cols += [f"FluxContinuum_{arm}", f"SkyContinuum_{arm}"]
    df_cont = df_cont[ct_cols]
    df_cont.to_csv(continuum_file, index=False, float_format="%.6f")

    # --- Summary CSV ---
    summary_file = f"PFS_SkySubQA_pfsCalibrated_Summary_Visits={visit_str}_Collections={collections_safe}.csv"
    df_summary = pd.DataFrame({
        "Visit":                        [v[0] for v in summary_results],
        "CatId":                        [v[1] for v in summary_results],
        "SkyLineResidual_pct_median_b": [v[2] for v in summary_results],
        "SkyLineResidual_pct_median_r": [v[3] for v in summary_results],
        "SkyLineResidual_pct_median_n": [v[4] for v in summary_results],
        "FluxContinuum_median_b":       [v[5] for v in summary_results],
        "FluxContinuum_median_r":       [v[6] for v in summary_results],
        "FluxContinuum_median_n":       [v[7] for v in summary_results],
        "SkyContinuum_median_b":        [v[8] for v in summary_results],
        "SkyContinuum_median_r":        [v[9] for v in summary_results],
        "SkyContinuum_median_n":        [v[10] for v in summary_results],
    })

    # Visit-level scoring for median spectra visit selection (abs offset + spread across all arms)
    cont_abs_map    = {}
    cont_spread_map = {}
    for v in visits_order:
        df_v = df_cont[df_cont["Visit"] == v]
        all_vals = []
        for arm in ARMS:
            all_vals.extend(df_v[f"FluxContinuum_{arm}"].dropna().tolist())
        arr = np.array(all_vals)
        arr_finite = arr[np.isfinite(arr)]
        if len(arr_finite) > 0:
            cont_abs_map[v] = float(np.nanmedian(np.abs(arr_finite)))
        else:
            cont_abs_map[v] = np.nan
        if len(arr_finite) > 1:
            cont_spread_map[v] = float(np.percentile(arr_finite, 84) - np.percentile(arr_finite, 16))
        else:
            cont_spread_map[v] = np.nan

    df_summary["ContinuumFlux_median_abs"] = df_summary["Visit"].map(cont_abs_map)
    df_summary["ContinuumFlux_spread"]     = df_summary["Visit"].map(cont_spread_map)
    df_summary.to_csv(summary_file, index=False, float_format="%.6f")

    n_skyline = len(df_skyline["Visit"].unique())
    n_cont    = len(df_cont["Visit"].unique())
    n_summary = len(df_summary)

    print(f"\n{'='*60}")
    print(f"  Sky Fiber QA — Per-Visit Processing")
    print(f"{'='*60}")
    print(f"  Total visits requested : {len(visits_order)}")
    print(f"  Visits completed       : {len(summary_results)}")
    print(f"  Visits failed          : {len(visits_order) - len(summary_results)}")
    print(f"{'='*60}")
    print(f"  CSV Output files")
    print(f"{'='*60}")
    print(f"  Sky line data  ({n_skyline:3d} visits) : {skyline_file}")
    print(f"  Summary        ({n_summary:3d} visits) : {summary_file}")
    print(f"  Continuum data ({n_cont:3d} visits) : {continuum_file}")
    print(f"{'='*60}")

    return df_summary, skyline_file, summary_file, continuum_file, visits_order, collections_safe


# ==== SKY LINE LINE PLOTS ====
def plot_skyline_lines_calibrated(skyline_file, collections, collections_safe, visits_order, repo):
    visit_str = f"{visits_order[0]}-{visits_order[-1]}"
    pdf_name  = f"PFS_SkySubQA_pfsCalibrated_SkyLinePlots_Visits={visit_str}_Collections={collections_safe}.pdf"

    df_sky = pd.read_csv(skyline_file)
    sky_visits = []
    for visit in visits_order:
        df_v = df_sky[df_sky["Visit"] == visit]
        if len(df_v) == 0:
            continue
        if any(len(df_v[f"SkyLineResidual_pct_{arm}"].dropna()) > 0 for arm in ARMS):
            sky_visits.append(visit)

    sky_data = {arm: [] for arm in ARMS}
    for visit in sky_visits:
        df_v = df_sky[df_sky["Visit"] == visit]
        for arm in ARMS:
            data = df_v[f"SkyLineResidual_pct_{arm}"].dropna().values
            sky_data[arm].append(data if len(data) > 0 else np.array([np.nan]))

    sky_med = {arm: [float(np.nanmedian(d)) for d in sky_data[arm]] for arm in ARMS}
    sky_p16 = {arm: [float(np.nanpercentile(d, 16)) for d in sky_data[arm]] for arm in ARMS}
    sky_p84 = {arm: [float(np.nanpercentile(d, 84)) for d in sky_data[arm]] for arm in ARMS}
    all_sp16 = [v for arm in ARMS for v in sky_p16[arm] if np.isfinite(v)]
    all_sp84 = [v for arm in ARMS for v in sky_p84[arm] if np.isfinite(v)]
    if all_sp16 and all_sp84:
        pad_sky = (np.percentile(all_sp84, 98) - np.percentile(all_sp16, 2)) * 0.15
        ylim_lo_sky = np.percentile(all_sp16, 2) - pad_sky
        ylim_hi_sky = np.percentile(all_sp84, 98) + pad_sky
    else:
        ylim_lo_sky, ylim_hi_sky = -10, 10

    sky_chunks = [list(range(i, min(i + VISITS_PER_PAGE, len(sky_visits))))
                  for i in range(0, len(sky_visits), VISITS_PER_PAGE)]
    n_sky_pages = len(sky_chunks)

    with PdfPages(pdf_name) as pdf:
        # --- Sky-line line plots: 3 arm median lines overlaid with ±1σ bands ---
        _section_page(pdf, "Sky Line Residual Line Plot", color='#1b7837',
                      visit_str=visit_str, collections=collections, repo=repo)
        for page_idx, idx_chunk in enumerate(sky_chunks):
            chunk_visits = [sky_visits[i] for i in idx_chunk]
            n = len(chunk_visits)
            page_label = f" (Page {page_idx + 1}/{n_sky_pages})" if n_sky_pages > 1 else ""

            fig, ax = plt.subplots(figsize=(max(12, n * 0.3), 6))
            for arm in ARMS:
                chunk_med = [sky_med[arm][i] for i in idx_chunk]
                chunk_p16 = [sky_p16[arm][i] for i in idx_chunk]
                chunk_p84 = [sky_p84[arm][i] for i in idx_chunk]
                ax.fill_between(range(n), chunk_p16, chunk_p84,
                                color=ARM_COLORS[arm], alpha=0.15)
                ax.plot(range(n), chunk_med, marker='o', color=ARM_COLORS[arm],
                        linewidth=1.2, markersize=4, label=ARM_LABELS[arm])
            ax.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.7)
            ax.set_xticks(range(n))
            ax.set_xticklabels(chunk_visits, rotation=90)
            ax.set_xlabel('Visit')
            ax.set_ylabel("Residual flux / sky-line flux [%]")
            ax.set_ylim(ylim_lo_sky, ylim_hi_sky)
            ax.set_title(f"Sky-Line Residuals in PFSCalibrated SKY Fibers per Visit (All Arms)\n"
                         f"Collections = {collections}{page_label}")
            handles, _ = ax.get_legend_handles_labels()
            handles.append(Patch(facecolor='gray', alpha=0.3, edgecolor='none', label='16th–84th percentile of fibers'))
            ax.legend(handles=handles, loc='upper left', fancybox=True, framealpha=0.5)
            ax.grid(True, alpha=0.4)
            ax.yaxis.set_minor_locator(AutoMinorLocator())
            ax.grid(True, axis="y", which="minor", linestyle=":", alpha=0.3)
            fig.tight_layout()
            _save_raster(pdf)
            plt.close()

    skipped = [v for v in visits_order if v not in sky_visits]
    print(f"\n{'='*60}")
    print(f"  Sky Line QA Line Plots")
    print(f"{'='*60}")
    print(f"  Total visits            : {len(visits_order)}")
    print(f"  Visits plotted          : {len(sky_visits)}")
    print(f"  Visits skipped (no data): {len(skipped)}  {skipped if skipped else ''}")
    print(f"{'='*60}")
    print(f"  Saved: {pdf_name}")
    print(f"{'='*60}")


# ==== SKY LINE HISTOGRAMS: ONE PAGE PER VISIT ====
def plot_skyline_histograms_calibrated(skyline_file, collections, collections_safe, visits_order, repo):
    visit_str = f"{visits_order[0]}-{visits_order[-1]}"
    pdf_name  = f"PFS_SkySubQA_pfsCalibrated_SkyLineHistograms_Visits={visit_str}_Collections={collections_safe}.pdf"
    df_sky = pd.read_csv(skyline_file)
    plotted = []

    with PdfPages(pdf_name) as pdf:
        # --- Per-visit histograms: 3 arms overlaid, dynamic x-limits ---
        _section_page(pdf, "Sky Line Residual Histogram", color='#762a83',
                      visit_str=visit_str, collections=collections, repo=repo)
        for visit in visits_order:
            df_v = df_sky[df_sky["Visit"] == visit]
            arm_data_visit = {arm: df_v[f"SkyLineResidual_pct_{arm}"].dropna().values for arm in ARMS}
            if all(len(d) == 0 for d in arm_data_visit.values()):
                continue

            all_vals = np.concatenate([d for d in arm_data_visit.values() if len(d) > 0])
            x_abs = min(10.0, max(abs(np.nanpercentile(all_vals, 2)),
                                  abs(np.nanpercentile(all_vals, 98))) * 1.1)
            x_abs = max(x_abs, 1.0)
            shared_bins = np.arange(-x_abs, x_abs + 0.25, 0.25)

            fig, ax = plt.subplots(figsize=(8, 5))
            for arm in ARMS:
                data = arm_data_visit[arm]
                if len(data) == 0:
                    continue
                ax.hist(data, bins=shared_bins, color=ARM_COLORS[arm], alpha=0.4,
                        edgecolor=ARM_COLORS[arm], linewidth=0.5,
                        weights=np.ones(len(data)) / len(data) * 100,
                        label=ARM_LABELS[arm])
            ax.axvline(x=0, color='red', linestyle='--', linewidth=1, alpha=0.7)
            ax.set_xlabel("Fiber sky-line residual [% of sky-line flux]")
            ax.set_ylabel("% of SKY fibers")
            ax.set_xlim(-x_abs, x_abs)
            ax.set_title(f"Distribution of Sky-Line Residuals Across PFSCalibrated SKY Fibers, Visit {visit}\n"
                         f"Collections = {collections}")
            ax.legend(loc='upper left', fancybox=True, framealpha=0.5, fontsize=8)
            ax.grid(True, alpha=0.4)
            ax.minorticks_on()
            fig.tight_layout()
            _save_raster(pdf)
            plt.close()
            plotted.append(visit)

    skipped = [v for v in visits_order if v not in plotted]
    print(f"\n{'='*60}")
    print(f"  Sky Line QA Histograms")
    print(f"{'='*60}")
    print(f"  Total visits            : {len(visits_order)}")
    print(f"  Visits plotted          : {len(plotted)}")
    print(f"  Visits skipped (no data): {len(skipped)}  {skipped if skipped else ''}")
    print(f"{'='*60}")
    print(f"  Saved: {pdf_name}")
    print(f"{'='*60}")


# ==== CONTINUUM PLOTS: LINE PLOTS PER ARM ====
def plot_continuum_plots_calibrated(continuum_file, collections, collections_safe, visits_order, repo):
    visit_str = f"{visits_order[0]}-{visits_order[-1]}"
    pdf_name  = f"PFS_SkySubQA_pfsCalibrated_ContinuumPlots_Visits={visit_str}_Collections={collections_safe}.pdf"

    with PdfPages(pdf_name) as pdf:
        df_cont = pd.read_csv(continuum_file)

        all_data_flux  = {arm: [] for arm in ARMS}
        all_data_ratio = {arm: [] for arm in ARMS}
        valid_visits   = []

        for visit in visits_order:
            df_v = df_cont[df_cont["Visit"] == visit]
            if len(df_v) == 0:
                continue
            valid_visits.append(visit)
            for arm in ARMS:
                flux_col = f"FluxContinuum_{arm}"
                sky_col  = f"SkyContinuum_{arm}"
                df_valid = df_v[[flux_col, sky_col]].dropna()
                f_arr    = df_valid[flux_col].to_numpy()
                s_arr    = df_valid[sky_col].to_numpy()
                all_data_flux[arm].append(f_arr if len(f_arr) > 0 else np.array([np.nan]))
                if len(f_arr) > 0:
                    ratio = (f_arr / s_arr) * 100
                    ratio_clean = ratio[np.isfinite(ratio)]
                    all_data_ratio[arm].append(
                        ratio_clean if len(ratio_clean) > 0 else np.array([np.nan]))
                else:
                    all_data_ratio[arm].append(np.array([np.nan]))

        n_valid = len(valid_visits)

        # Per-arm per-visit stats for line plots
        flux_med  = {arm: [float(np.nanmedian(d))         for d in all_data_flux[arm]]  for arm in ARMS}
        flux_p16  = {arm: [float(np.nanpercentile(d, 16)) for d in all_data_flux[arm]]  for arm in ARMS}
        flux_p84  = {arm: [float(np.nanpercentile(d, 84)) for d in all_data_flux[arm]]  for arm in ARMS}
        ratio_med = {arm: [float(np.nanmedian(d))         for d in all_data_ratio[arm]] for arm in ARMS}
        ratio_p16 = {arm: [float(np.nanpercentile(d, 16)) for d in all_data_ratio[arm]] for arm in ARMS}
        ratio_p84 = {arm: [float(np.nanpercentile(d, 84)) for d in all_data_ratio[arm]] for arm in ARMS}

        # Global y-limits: flux line
        all_fp16 = [v for arm in ARMS for v in flux_p16[arm] if np.isfinite(v)]
        all_fp84 = [v for arm in ARMS for v in flux_p84[arm] if np.isfinite(v)]
        if all_fp16 and all_fp84:
            pad_fl = (np.percentile(all_fp84, 98) - np.percentile(all_fp16, 2)) * 0.15
            ylim_lo_flux_line = np.percentile(all_fp16, 2)  - pad_fl
            ylim_hi_flux_line = np.percentile(all_fp84, 98) + pad_fl
        else:
            ylim_lo_flux_line, ylim_hi_flux_line = -100, 100

        # Global y-limits: ratio line
        all_rp16 = [v for arm in ARMS for v in ratio_p16[arm] if np.isfinite(v)]
        all_rp84 = [v for arm in ARMS for v in ratio_p84[arm] if np.isfinite(v)]
        if all_rp16 and all_rp84:
            pad_rl = (np.percentile(all_rp84, 98) - np.percentile(all_rp16, 2)) * 0.15
            ylim_lo_ratio_line = np.percentile(all_rp16, 2)  - pad_rl
            ylim_hi_ratio_line = np.percentile(all_rp84, 98) + pad_rl
        else:
            ylim_lo_ratio_line, ylim_hi_ratio_line = -10, 10

        chunks  = [list(range(i, min(i + VISITS_PER_PAGE, n_valid)))
                   for i in range(0, n_valid, VISITS_PER_PAGE)]
        n_pages = len(chunks)

        # ---- Flux continuum line plots (3 arm lines overlaid) ----
        _section_page(pdf, "Residual Continuum", color='#2166ac',
                      visit_str=visit_str, collections=collections, repo=repo)
        for page_idx, idx_chunk in enumerate(chunks):
            chunk_visits = [valid_visits[i] for i in idx_chunk]
            n = len(chunk_visits)
            page_label = f" (Page {page_idx + 1}/{n_pages})" if n_pages > 1 else ""

            fig, ax = plt.subplots(figsize=(max(12, n * 0.3), 6))
            for arm in ARMS:
                chunk_med = [flux_med[arm][i] for i in idx_chunk]
                chunk_p16 = [flux_p16[arm][i] for i in idx_chunk]
                chunk_p84 = [flux_p84[arm][i] for i in idx_chunk]
                ax.fill_between(range(n), chunk_p16, chunk_p84,
                                color=ARM_COLORS[arm], alpha=0.15)
                ax.plot(range(n), chunk_med, marker='o', color=ARM_COLORS[arm],
                        linewidth=1.2, markersize=4, label=ARM_LABELS[arm])
            ax.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.7)
            ax.set_xticks(range(n))
            ax.set_xticklabels(chunk_visits, rotation=90)
            ax.set_xlabel('Visit')
            ax.set_ylabel("Residual continuum [nJy]")
            ax.set_ylim(ylim_lo_flux_line, ylim_hi_flux_line)
            ax.set_title(f"Residual Continuum in PFSCalibrated SKY Fibers per Visit (All Arms)\n"
                         f"Collections={collections}{page_label}")
            handles, _ = ax.get_legend_handles_labels()
            handles.append(Patch(facecolor='gray', alpha=0.3, edgecolor='none', label='16th–84th percentile of fibers'))
            ax.legend(handles=handles, loc='upper left', fancybox=True, framealpha=0.5)
            ax.grid(True, alpha=0.4)
            ax.yaxis.set_minor_locator(AutoMinorLocator())
            ax.grid(True, axis="y", which="minor", linestyle=":", alpha=0.3)
            fig.tight_layout()
            _save_raster(pdf)
            plt.close()

        # ---- Flux/Sky ratio line plots (3 arm lines overlaid) ----
        _section_page(pdf, "Residual Continuum / Sky Continuum", color='#b2182b',
                      visit_str=visit_str, collections=collections, repo=repo)
        for page_idx, idx_chunk in enumerate(chunks):
            chunk_visits = [valid_visits[i] for i in idx_chunk]
            n = len(chunk_visits)
            page_label = f" (Page {page_idx + 1}/{n_pages})" if n_pages > 1 else ""

            fig, ax = plt.subplots(figsize=(max(12, n * 0.3), 6))
            for arm in ARMS:
                chunk_med = [ratio_med[arm][i] for i in idx_chunk]
                chunk_p16 = [ratio_p16[arm][i] for i in idx_chunk]
                chunk_p84 = [ratio_p84[arm][i] for i in idx_chunk]
                ax.fill_between(range(n), chunk_p16, chunk_p84,
                                color=ARM_COLORS[arm], alpha=0.15)
                ax.plot(range(n), chunk_med, marker='o', color=ARM_COLORS[arm],
                        linewidth=1.2, markersize=4, label=ARM_LABELS[arm])
            ax.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.7)
            ax.set_xticks(range(n))
            ax.set_xticklabels(chunk_visits, rotation=90)
            ax.set_xlabel('Visit')
            ax.set_ylabel("Residual continuum / sky continuum [%]")
            ax.set_ylim(ylim_lo_ratio_line, ylim_hi_ratio_line)
            ax.set_title(f"Residual Continuum Relative to Sky Continuum in PFSCalibrated SKY Fibers per Visit (All Arms)\n"
                         f"Collections={collections}{page_label}")
            handles, _ = ax.get_legend_handles_labels()
            handles.append(Patch(facecolor='gray', alpha=0.3, edgecolor='none', label='16th–84th percentile of fibers'))
            ax.legend(handles=handles, loc='upper left', fancybox=True, framealpha=0.5)
            ax.grid(True, alpha=0.4)
            ax.yaxis.set_minor_locator(AutoMinorLocator())
            ax.grid(True, axis="y", which="minor", linestyle=":", alpha=0.3)
            fig.tight_layout()
            _save_raster(pdf)
            plt.close()

    visits_no_data = [v for v in visits_order if v not in valid_visits]
    print(f"\n{'='*60}")
    print(f"  Sky line and continuum line plots")
    print(f"{'='*60}")
    print(f"  Total visits            : {len(visits_order)}")
    print(f"  Visits plotted          : {n_valid}")
    print(f"  Visits skipped (no data): {len(visits_no_data)}  {visits_no_data if visits_no_data else ''}")
    print(f"{'='*60}")
    print(f"  Saved: {pdf_name}")
    print(f"{'='*60}")


# ==== HELPER: PLOT MEDIAN SPECTRA (4-PANEL LAYOUT) FOR A LIST OF VISITS ====
def _plot_median_spectra_calibrated(visit_list, collections, df_skyline, repo, pdf, label, refLines, task):
    visits_ok, visits_nodata, visits_failed = [], [], []

    for visit in visit_list:
        print(f"\n=== [{label}] Processing Visit {visit} ===")

        df_visit_fibers = df_skyline[
            (df_skyline["Visit"] == visit) &
            (df_skyline[[f"SkyLineResidual_pct_{arm}" for arm in ARMS]].notna().any(axis=1))
        ].copy()

        if len(df_visit_fibers) == 0:
            print(f"  [SKIP] Visit {visit}: no SKY fibers with sky line data found.")
            visits_nodata.append(visit)
            continue

        try:
            butler = Butler(repo, collections=collections)
            calibrated = butler.get('pfsCalibrated', visit=visit)

            records = []
            for row in df_visit_fibers.itertuples():
                try:
                    spectrum = calibrated[int(row.CatId), int(row.Objid)]
                    wav = _flatten(spectrum.wavelength).astype(np.float64)
                    flux = _flatten(spectrum.flux).astype(np.float64).copy()
                    flux[_effectively_bad(spectrum, len(wav))] = np.nan
                    records.append((wav, flux))
                except Exception as e:
                    print(f"    Visit {visit} fiber {row.Fiberid} skipped: {e}")

            if not records:
                visits_nodata.append(visit)
                continue

            wav_common, flux_stack = _stack_on_common_grid(records)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                median_flux = np.nanmedian(flux_stack, axis=0)
                p16_flux    = np.nanpercentile(flux_stack, 16, axis=0)
                p84_flux    = np.nanpercentile(flux_stack, 84, axis=0)
                p2_flux     = np.nanpercentile(flux_stack,  2, axis=0)
                p98_flux    = np.nanpercentile(flux_stack, 98, axis=0)

            # Fit continuum on median spectrum
            nan_mask = ~np.isfinite(median_flux)
            try:
                cont_median = _fit_continuum(
                    task, wav_common, np.where(nan_mask, 0.0, median_flux), nan_mask, refLines)
                cont_median[nan_mask] = np.nan
            except Exception:
                cont_median = np.full_like(median_flux, np.nan)
            plt.close("all")

            # Y-limits: full spectrum top panel
            band_lo  = np.nanpercentile(p16_flux, 20)
            band_hi  = np.nanpercentile(p84_flux, 80)
            pad_full = (band_hi - band_lo) * 0.10
            ylim_full = (band_lo - pad_full, band_hi + pad_full)

            # Per-arm y-limits from clean extraction range, then share the widest across all arms
            arm_ylims = {}
            for arm in ARMS:
                lo, hi = CONT_RANGES[arm]
                mask_a = (wav_common >= lo) & (wav_common <= hi)
                flux_a = median_flux[mask_a]
                plo, phi = ARM_YLIM_PCTS[arm]
                a_lo  = np.nanpercentile(flux_a, plo)
                a_hi  = np.nanpercentile(flux_a, phi)
                a_pad = (a_hi - a_lo) * 0.10
                arm_ylims[arm] = (a_lo - a_pad, a_hi + a_pad)
            valid_bounds = [(lo, hi) for lo, hi in arm_ylims.values()
                            if np.isfinite(lo) and np.isfinite(hi)]
            if valid_bounds:
                shared_lo = min(v[0] for v in valid_bounds)
                shared_hi = max(v[1] for v in valid_bounds)
            else:
                shared_lo, shared_hi = -10, 10

            # 4-panel figure: full spectrum on top, 3 arm zoom panels on bottom
            fig = plt.figure(figsize=(16, 12))
            gs  = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.42, wspace=0.3)
            ax_top = fig.add_subplot(gs[0, :])
            ax_arm = {'b': fig.add_subplot(gs[1, 0]),
                      'r': fig.add_subplot(gs[1, 1]),
                      'n': fig.add_subplot(gs[1, 2])}

            ax_top.fill_between(wav_common, p2_flux, p98_flux,
                                color='gray', alpha=0.15, label='2nd–98th %ile')
            ax_top.fill_between(wav_common, p16_flux, p84_flux,
                                color='gray', alpha=0.30, label='16th–84th %ile')
            ax_top.plot(wav_common, median_flux, color='blue',   linewidth=0.5,
                        label=f'Median flux  (N={len(records)})')
            ax_top.plot(wav_common, cont_median, color='orange', linewidth=1.2,
                        label='Continuum fit')
            ax_top.axhline(0, color='black', linestyle=':', linewidth=1.5, alpha=0.8)
            ax_top.set_xlim(float(wav_common.min()), float(wav_common.max()))
            ax_top.set_ylim(*ylim_full)
            ax_top.set_xlabel("Wavelength [nm]")
            ax_top.set_ylabel("Flux [nJy]")
            ax_top.set_title(
                f"PFSCalibrated ALL SKY Fibers Median Spectrum  Visit={visit}  [{label}]\n"
                f"Collections={collections}")
            ax_top.legend(fontsize=8, loc='upper left', fancybox=True, framealpha=0.5)
            ax_top.minorticks_on()
            ax_top.grid(True, alpha=0.3)

            for arm, ax_a in ax_arm.items():
                flo, fhi = ARM_FULL_RANGES[arm]
                mask_a = (wav_common >= flo) & (wav_common <= fhi)
                wav_a  = wav_common[mask_a]
                flux_a = median_flux[mask_a]
                cont_a = cont_median[mask_a]

                if len(wav_a) == 0:
                    ax_a.set_visible(False)
                    continue

                ax_a.plot(wav_a, flux_a, color=ARM_COLORS[arm], linewidth=0.5, label='Median flux')
                ax_a.plot(wav_a, cont_a, color='black',          linewidth=1.2, label='Continuum fit')
                ax_a.axhline(0, color='black', linestyle=':', linewidth=1.2, alpha=0.8)
                ax_a.set_xlim(flo, fhi)
                ax_a.set_ylim(shared_lo, shared_hi)
                ax_a.set_xlabel("Wavelength [nm]")
                ax_a.set_ylabel("Flux [nJy]")
                median = _continuum_median(wav_common, cont_median, arm)
                value = f"{median:.2f}" if np.isfinite(median) else "nan"
                ax_a.set_title(f"{ARM_LABELS[arm]} - Continuum (Median) = {value} nJy")
                ax_a.legend(fontsize=7, loc='upper left', fancybox=True, framealpha=0.5)
                ax_a.minorticks_on()
                ax_a.grid(True, alpha=0.3)

            fig.tight_layout()
            _save_raster(pdf)
            plt.close()
            gc.collect()

            print(f"  [OK]   Visit {visit}: plotted successfully ({len(records)} SKY fibers).")
            visits_ok.append(visit)

        except Exception as e:
            plt.close('all')
            print(f"  [FAIL] Visit {visit}: {e}")
            visits_failed.append(visit)

    print(f"\n{'='*55}")
    print(f"  Median Spectra Plot Summary [{label}]")
    print(f"{'='*55}")
    print(f"  Total visits        : {len(visit_list)}")
    print(f"  Successfully plotted: {len(visits_ok)}")
    print(f"  Skipped (no data)   : {len(visits_nodata)}  {visits_nodata if visits_nodata else ''}")
    print(f"  Failed (error)      : {len(visits_failed)}  {visits_failed if visits_failed else ''}")
    print(f"{'='*55}")


# ==== MEDIAN SPECTRA FOR SAMPLED VISITS: BEST / WORST BY OFFSET ====
def plot_calibrated_spectra(collections, collections_safe, visits_order, skyline_file, summary_file, repo, n_plot):
    df_s = pd.read_csv(summary_file)
    df_s = df_s[df_s["Visit"].isin(visits_order)].copy()
    # ContinuumFlux_median_abs is the median |fiber continuum| across arms.
    # A blank value means the visit had no finite fiber-arm residuals, and a
    # blank would otherwise rank as closest to zero.
    n_before = len(df_s)
    df_s = df_s.dropna(subset=["ContinuumFlux_median_abs"]).copy()
    df_s["_score"] = df_s["ContinuumFlux_median_abs"]

    visit_str = f"{visits_order[0]}-{visits_order[-1]}"
    pdf_name  = f"PFS_SkySubQA_pfsCalibrated_MedianSpectra_Visits={visit_str}_Collections={collections_safe}.pdf"

    # Closest to zero, then farthest. The absolute value was taken per fiber,
    # so opposite fibers and arms do not cancel.
    good_visits = (df_s.nsmallest(min(n_plot, len(df_s)), "_score")
                      .sort_values("_score", ascending=True)["Visit"].tolist())
    worst_visits = (df_s.nlargest(min(n_plot, len(df_s)), "_score")
                       .sort_values("_score", ascending=False)["Visit"].tolist())

    n_total_sampled = len(good_visits) + len(worst_visits)
    print(f"\n  Median spectra: {len(visits_order)} total visits, plotting {n_total_sampled} sampled")
    print(f"    Ranked visits : {len(df_s)}  |  Skipped, missing score : {n_before - len(df_s)}")
    print(f"    Best          : {len(good_visits)}  |  Worst : {len(worst_visits)}")

    # Compute once and share across both visit sections
    refLines   = _sky_lines()
    task       = FitContinuumTask(FitContinuumTask.ConfigClass())
    df_skyline = pd.read_csv(skyline_file)

    def _section_page(pdf, title, color, visits):
        fig, ax = plt.subplots(figsize=(16, 6))
        ax.axis('off')
        ax.text(0.5, 0.80, title, transform=ax.transAxes,
                fontsize=28, fontweight='bold', ha='center', va='center', color=color)
        ax.text(0.5, 0.45,
                f"Repo = {repo}\n"
                f"Collections = {collections}\n"
                f"Total visits = {len(visits_order)}\n"
                f"Visits plotted = {len(visits)}",
                transform=ax.transAxes, fontsize=14, ha='center', va='center', linespacing=1.8)
        # All visits of the section on one line; the page widens if the list is long.
        ax.text(0.5, 0.12, ", ".join(str(visit) for visit in visits),
                transform=ax.transAxes, fontsize=10, ha='center', va='center')
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

    with PdfPages(pdf_name) as pdf:
        _section_page(pdf, "Best Visits", '#2166ac', good_visits)
        _plot_median_spectra_calibrated(good_visits, collections, df_skyline,
                             repo, pdf, label="BEST",
                             refLines=refLines, task=task)

        _section_page(pdf, "Worst Visits", '#b2182b', worst_visits)
        _plot_median_spectra_calibrated(worst_visits, collections, df_skyline,
                             repo, pdf, label="WORST",
                             refLines=refLines, task=task)

    print(f"{'='*55}")
    print(f"  Saved: {pdf_name}")
    print(f"{'='*55}")


# ==== pfsCoadd ====

def _sky_lines_coadd():
    config = ReadLineListTask.ConfigClass()
    config.lightSources = ["sky"]
    config.lampElements = []
    config.exclusionRadius = 1.0
    task = ReadLineListTask(config)
    ref_lines = task.run(arm="b")
    for arm in ("r", "n"):
        ref_lines.extend(task.run(arm=arm))
    return ref_lines[(ref_lines.wavelength > 350) &
                     (ref_lines.wavelength < 1300) &
                     (ref_lines.intensity > 100) &
                     (ref_lines.status == 0)]


# ==== PER-OBJ_GROUP WORKER ====
def skysub_coadd(cat_id, obj_group, repo, collections, combination):
    group = f"{cat_id}-{obj_group}"   # obj_group numbers repeat between catIds
    butler = Butler(repo, collections=collections)
    pfscoadd = butler.get("pfsCoadd", combination=combination, cat_id=cat_id,
                          instrument='PFS', obj_group=obj_group)
    objidall = [i.objId for i in pfscoadd
                if getattr(i, 'target', i).targetType == datamodel.TargetType.SKY]

    task = FitContinuumTask(FitContinuumTask.ConfigClass())
    lines = _sky_lines_coadd()
    kept_objid = []
    skyline_obj   = {arm: [] for arm in ARMS}
    cont_flux_obj = {arm: [] for arm in ARMS}
    cont_sky_obj  = {arm: [] for arm in ARMS}

    for obj in objidall:
        try:
            pfsobject = pfscoadd[int(obj)]
            if getattr(pfsobject, 'sky', None) is None:
                raise ValueError("object has no sky array")
            fib_skyline, fib_contflux, fib_contsky = _measure_object(pfsobject, task, lines)
            kept_objid.append(obj)
            for arm in ARMS:
                skyline_obj[arm].append(fib_skyline[arm])
                cont_flux_obj[arm].append(fib_contflux[arm])
                cont_sky_obj[arm].append(fib_contsky[arm])
        except Exception as e:
            plt.close("all")
            print(f"    {group} objId {obj} skipped: {e}")
            continue

    return (group, kept_objid, skyline_obj, cont_flux_obj, cont_sky_obj,
            len(objidall), len(kept_objid))


def _file_tag(collections_safe, combination):
    return f"Collections={collections_safe}_Combination={combination}"


# ==== PARALLEL PROCESSING AND CSV OUTPUT ====
def process_obj_groups(groups, repo, collections, combination, cpu_cores):
    all_rows_skyline = []
    all_rows_cont    = []
    summary_results  = []
    obj_groups_order = [f"{cat_id}-{obj_group}" for cat_id, obj_group in groups]
    collections_safe = collections.replace('/', '_')

    with ProcessPoolExecutor(max_workers=cpu_cores) as executor:
        futures = {executor.submit(skysub_coadd, cat_id, obj_group, repo, collections, combination):
                   f"{cat_id}-{obj_group}"
                   for cat_id, obj_group in groups}
        for future in as_completed(futures):
            obj_group = futures[future]
            try:
                (obj_group_done, objids, skyline_obj, cont_flux_obj, cont_sky_obj,
                 objs_attempted, objs_kept) = future.result()
                objs_dropped = objs_attempted - objs_kept
                print(f"  obj_group {obj_group_done}: {objs_kept}/{objs_attempted} objects good"
                      f"  ({objs_dropped} dropped)")

                for i, objid in enumerate(objids):
                    cat_id, number = (int(v) for v in obj_group_done.split("-"))
                    ids = {"group": obj_group_done, "CatId": cat_id,
                           "obj_group": number, "Objid": objid}
                    row_sl = dict(ids)
                    row_ct = dict(ids)
                    for arm in ARMS:
                        row_sl[f"SkyLineResidual_pct_{arm}"] = skyline_obj[arm][i]
                        row_ct[f"FluxContinuum_{arm}"] = cont_flux_obj[arm][i]
                        row_ct[f"SkyContinuum_{arm}"]  = cont_sky_obj[arm][i]
                    all_rows_skyline.append(row_sl)
                    all_rows_cont.append(row_ct)

                summary_results.append((
                    obj_group_done,
                    np.nanmedian(skyline_obj['b'])   if skyline_obj['b']   else np.nan,
                    np.nanmedian(skyline_obj['r'])   if skyline_obj['r']   else np.nan,
                    np.nanmedian(skyline_obj['n'])   if skyline_obj['n']   else np.nan,
                    np.nanmedian(cont_flux_obj['b']) if cont_flux_obj['b'] else np.nan,
                    np.nanmedian(cont_flux_obj['r']) if cont_flux_obj['r'] else np.nan,
                    np.nanmedian(cont_flux_obj['n']) if cont_flux_obj['n'] else np.nan,
                    np.nanmedian(cont_sky_obj['b'])  if cont_sky_obj['b']  else np.nan,
                    np.nanmedian(cont_sky_obj['r'])  if cont_sky_obj['r']  else np.nan,
                    np.nanmedian(cont_sky_obj['n'])  if cont_sky_obj['n']  else np.nan,
                ))
            except Exception as exc:
                print(f"  obj_group {obj_group} FAILED: {exc}")

    summary_results.sort(key=lambda x: obj_groups_order.index(x[0]))
    suffix = _file_tag(collections_safe, combination)

    skyline_file = f"PFS_SkySubQA_pfsCoadd_SkyLineResiduals_{suffix}.csv"
    df_skyline = pd.DataFrame(all_rows_skyline)
    if df_skyline.empty:
        df_skyline = pd.DataFrame(columns=["group", "CatId", "obj_group", "Objid"] +
                                  [f"SkyLineResidual_pct_{arm}" for arm in ARMS])
    else:
        df_skyline = df_skyline.sort_values(by=["CatId", "obj_group"])
        sl_cols = ["group", "CatId", "obj_group", "Objid"] + [f"SkyLineResidual_pct_{arm}" for arm in ARMS]
        df_skyline = df_skyline[sl_cols]
    df_skyline.to_csv(skyline_file, index=False, float_format="%.6f")

    continuum_file = f"PFS_SkySubQA_pfsCoadd_ContinuumResiduals_{suffix}.csv"
    df_cont = pd.DataFrame(all_rows_cont)
    ct_cols = ["group", "CatId", "obj_group", "Objid"]
    for arm in ARMS:
        ct_cols += [f"FluxContinuum_{arm}", f"SkyContinuum_{arm}"]
    if df_cont.empty:
        df_cont = pd.DataFrame(columns=ct_cols)
    else:
        df_cont = df_cont.sort_values(by=["CatId", "obj_group"])[ct_cols]
    df_cont.to_csv(continuum_file, index=False, float_format="%.6f")

    summary_file = f"PFS_SkySubQA_pfsCoadd_Summary_{suffix}.csv"
    df_summary = pd.DataFrame({
        "group":     [v[0] for v in summary_results],
        "CatId":     [int(v[0].split("-")[0]) for v in summary_results],
        "obj_group": [int(v[0].split("-")[1]) for v in summary_results],
        "SkyLineResidual_pct_median_b": [v[1] for v in summary_results],
        "SkyLineResidual_pct_median_r": [v[2] for v in summary_results],
        "SkyLineResidual_pct_median_n": [v[3] for v in summary_results],
        "FluxContinuum_median_b":       [v[4] for v in summary_results],
        "FluxContinuum_median_r":       [v[5] for v in summary_results],
        "FluxContinuum_median_n":       [v[6] for v in summary_results],
        "SkyContinuum_median_b":        [v[7] for v in summary_results],
        "SkyContinuum_median_r":        [v[8] for v in summary_results],
        "SkyContinuum_median_n":        [v[9] for v in summary_results],
    })

    cont_abs_map, cont_spread_map = {}, {}
    for obj_group in obj_groups_order:
        df_v = df_cont[df_cont["group"] == obj_group] if len(df_cont) else df_cont
        all_vals = []
        for arm in ARMS:
            if f"FluxContinuum_{arm}" in df_v.columns:
                all_vals.extend(df_v[f"FluxContinuum_{arm}"].dropna().tolist())
        arr = np.array(all_vals, dtype=float)
        arr_finite = arr[np.isfinite(arr)] if arr.size else arr
        cont_abs_map[obj_group] = float(np.nanmedian(np.abs(arr_finite))) if len(arr_finite) else np.nan
        cont_spread_map[obj_group] = (float(np.percentile(arr_finite, 84) - np.percentile(arr_finite, 16))
                              if len(arr_finite) > 1 else np.nan)
    df_summary["ContinuumFlux_median_abs"] = df_summary["group"].map(cont_abs_map)
    df_summary["ContinuumFlux_spread"]     = df_summary["group"].map(cont_spread_map)
    df_summary.to_csv(summary_file, index=False, float_format="%.6f")

    n_skyline = df_skyline["group"].nunique() if len(df_skyline) else 0
    n_cont    = df_cont["group"].nunique() if len(df_cont) else 0
    print(f"\n{'='*60}")
    print(f"  Sky Object QA — Per obj_group Processing")
    print(f"{'='*60}")
    print(f"  Total obj_groups requested : {len(obj_groups_order)}")
    print(f"  obj_groups completed       : {len(summary_results)}")
    print(f"  obj_groups failed          : {len(obj_groups_order) - len(summary_results)}")
    print(f"{'='*60}")
    print(f"  CSV Output files")
    print(f"{'='*60}")
    print(f"  Sky line data  ({n_skyline:3d} obj_groups) : {skyline_file}")
    print(f"  Summary        ({len(df_summary):3d} obj_groups) : {summary_file}")
    print(f"  Continuum data ({n_cont:3d} obj_groups) : {continuum_file}")
    print(f"{'='*60}")

    return df_summary, skyline_file, summary_file, continuum_file, obj_groups_order, collections_safe


def _section_page_coadd(pdf, title, color, group_str, collections, repo, combination, cat_str):
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.axis('off')
    ax.text(0.5, 0.62, title, transform=ax.transAxes,
            fontsize=28, fontweight='bold', ha='center', va='center', color=color)
    ax.text(0.5, 0.40,
            f"obj_group {group_str}\nCatID = {cat_str}\nCombination = {combination}\n"
            f"Collections = {collections}\nRepo = {repo}",
            transform=ax.transAxes, fontsize=14, ha='center', va='center')
    _save_raster(pdf)
    plt.close()


# ==== SKY LINE LINE PLOTS ====
def plot_skyline_lines_coadd(skyline_file, collections, collections_safe, obj_groups_order, repo, combination, cat_str):
    group_str = f"{obj_groups_order[0]} to {obj_groups_order[-1]}"
    pdf_name  = f"PFS_SkySubQA_pfsCoadd_SkyLinePlots_{_file_tag(collections_safe, combination)}.pdf"

    df_sky = pd.read_csv(skyline_file)
    sky_groups = []
    for obj_group in obj_groups_order:
        df_v = df_sky[df_sky["group"] == obj_group]
        if len(df_v) == 0:
            continue
        if any(len(df_v[f"SkyLineResidual_pct_{arm}"].dropna()) > 0 for arm in ARMS):
            sky_groups.append(obj_group)

    sky_data = {arm: [] for arm in ARMS}
    for obj_group in sky_groups:
        df_v = df_sky[df_sky["group"] == obj_group]
        for arm in ARMS:
            data = df_v[f"SkyLineResidual_pct_{arm}"].dropna().values
            sky_data[arm].append(data if len(data) > 0 else np.array([np.nan]))

    sky_med = {arm: [float(np.nanmedian(d)) for d in sky_data[arm]] for arm in ARMS}
    sky_p16 = {arm: [float(np.nanpercentile(d, 16)) for d in sky_data[arm]] for arm in ARMS}
    sky_p84 = {arm: [float(np.nanpercentile(d, 84)) for d in sky_data[arm]] for arm in ARMS}
    all_sp16 = [v for arm in ARMS for v in sky_p16[arm] if np.isfinite(v)]
    all_sp84 = [v for arm in ARMS for v in sky_p84[arm] if np.isfinite(v)]
    if all_sp16 and all_sp84:
        pad_sky = (np.percentile(all_sp84, 98) - np.percentile(all_sp16, 2)) * 0.15
        ylim_lo_sky = np.percentile(all_sp16, 2) - pad_sky
        ylim_hi_sky = np.percentile(all_sp84, 98) + pad_sky
    else:
        ylim_lo_sky, ylim_hi_sky = -10, 10

    sky_chunks = [list(range(i, min(i + GROUPS_PER_PAGE, len(sky_groups))))
                  for i in range(0, len(sky_groups), GROUPS_PER_PAGE)]
    n_sky_pages = len(sky_chunks)

    with PdfPages(pdf_name) as pdf:
        # --- Sky-line line plots: 3 arm median lines overlaid with ±1σ bands ---
        _section_page_coadd(pdf, "Sky Line Residual Line Plot", color='#1b7837',
                      group_str=group_str, collections=collections, repo=repo,
                      combination=combination, cat_str=cat_str)
        for page_idx, idx_chunk in enumerate(sky_chunks):
            chunk_groups = [sky_groups[i] for i in idx_chunk]
            n = len(chunk_groups)
            page_label = f" (Page {page_idx + 1}/{n_sky_pages})" if n_sky_pages > 1 else ""

            fig, ax = plt.subplots(figsize=(max(12, n * 0.3), 6))
            for arm in ARMS:
                chunk_med = [sky_med[arm][i] for i in idx_chunk]
                chunk_p16 = [sky_p16[arm][i] for i in idx_chunk]
                chunk_p84 = [sky_p84[arm][i] for i in idx_chunk]
                ax.fill_between(range(n), chunk_p16, chunk_p84,
                                color=ARM_COLORS[arm], alpha=0.15)
                ax.plot(range(n), chunk_med, marker='o', color=ARM_COLORS[arm],
                        linewidth=1.2, markersize=4, label=ARM_LABELS[arm])
            ax.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.7)
            ax.set_xticks(range(n))
            ax.set_xticklabels(chunk_groups, rotation=90)
            ax.set_xlabel("catId-obj_group")
            ax.set_ylabel("Residual flux / sky-line flux [%]")
            ax.set_ylim(ylim_lo_sky, ylim_hi_sky)
            ax.set_title(f"Sky-Line Residuals in PFSCoadd SKY Objects per obj_group (All Arms)\n"
                         f"Collections={collections}, Combination={combination}{page_label}")
            handles, _ = ax.get_legend_handles_labels()
            handles.append(Patch(facecolor='gray', alpha=0.3, edgecolor='none', label='16th–84th percentile of objects'))
            ax.legend(handles=handles, loc='upper left', fancybox=True, framealpha=0.5)
            ax.grid(True, alpha=0.4)
            ax.yaxis.set_minor_locator(AutoMinorLocator())
            ax.grid(True, axis="y", which="minor", linestyle=":", alpha=0.3)
            fig.tight_layout()
            _save_raster(pdf)
            plt.close()

    skipped = [v for v in obj_groups_order if v not in sky_groups]
    print(f"\n{'='*60}")
    print(f"  Sky Line QA Line Plots")
    print(f"{'='*60}")
    print(f"  Total obj_groups            : {len(obj_groups_order)}")
    print(f"  obj_groups plotted          : {len(sky_groups)}")
    print(f"  obj_groups skipped (no data): {len(skipped)}  {skipped if skipped else ''}")
    print(f"{'='*60}")
    print(f"  Saved: {pdf_name}")
    print(f"{'='*60}")


# ==== SKY LINE HISTOGRAMS: ONE PAGE PER obj_group ====
def plot_skyline_histograms_coadd(skyline_file, collections, collections_safe, obj_groups_order, repo, combination, cat_str):
    group_str = f"{obj_groups_order[0]} to {obj_groups_order[-1]}"
    pdf_name  = f"PFS_SkySubQA_pfsCoadd_SkyLineHistograms_{_file_tag(collections_safe, combination)}.pdf"
    df_sky = pd.read_csv(skyline_file)
    plotted = []

    with PdfPages(pdf_name) as pdf:
        # --- Per-obj_group histograms: 3 arms overlaid, dynamic x-limits ---
        _section_page_coadd(pdf, "Sky Line Residual Histogram", color='#762a83',
                      group_str=group_str, collections=collections, repo=repo,
                      combination=combination, cat_str=cat_str)
        for obj_group in obj_groups_order:
            df_v = df_sky[df_sky["group"] == obj_group]
            arm_data_group = {arm: df_v[f"SkyLineResidual_pct_{arm}"].dropna().values for arm in ARMS}
            if all(len(d) == 0 for d in arm_data_group.values()):
                continue

            all_vals = np.concatenate([d for d in arm_data_group.values() if len(d) > 0])
            x_abs = min(10.0, max(abs(np.nanpercentile(all_vals, 2)),
                                  abs(np.nanpercentile(all_vals, 98))) * 1.1)
            x_abs = max(x_abs, 1.0)
            shared_bins = np.arange(-x_abs, x_abs + 0.25, 0.25)

            fig, ax = plt.subplots(figsize=(8, 5))
            for arm in ARMS:
                data = arm_data_group[arm]
                if len(data) == 0:
                    continue
                ax.hist(data, bins=shared_bins, color=ARM_COLORS[arm], alpha=0.4,
                        edgecolor=ARM_COLORS[arm], linewidth=0.5,
                        weights=np.ones(len(data)) / len(data) * 100,
                        label=ARM_LABELS[arm])
            ax.axvline(x=0, color='red', linestyle='--', linewidth=1, alpha=0.7)
            ax.set_xlabel("Object sky-line residual [% of sky-line flux]")
            ax.set_ylabel("% of SKY objects")
            ax.set_xlim(-x_abs, x_abs)
            ax.set_title(f"Distribution of Sky-Line Residuals Across PFSCoadd SKY Objects, catId-obj_group {obj_group}\n"
                         f"Collections={collections}, Combination={combination}")
            ax.legend(loc='upper left', fancybox=True, framealpha=0.5, fontsize=8)
            ax.grid(True, alpha=0.4)
            ax.minorticks_on()
            fig.tight_layout()
            _save_raster(pdf)
            plt.close()
            plotted.append(obj_group)

    skipped = [v for v in obj_groups_order if v not in plotted]
    print(f"\n{'='*60}")
    print(f"  Sky Line QA Histograms")
    print(f"{'='*60}")
    print(f"  Total obj_groups            : {len(obj_groups_order)}")
    print(f"  obj_groups plotted          : {len(plotted)}")
    print(f"  obj_groups skipped (no data): {len(skipped)}  {skipped if skipped else ''}")
    print(f"{'='*60}")
    print(f"  Saved: {pdf_name}")
    print(f"{'='*60}")


# ==== CONTINUUM PLOTS: LINE PLOTS PER ARM ====
def plot_continuum_plots_coadd(continuum_file, collections, collections_safe, obj_groups_order, repo, combination, cat_str):
    group_str = f"{obj_groups_order[0]} to {obj_groups_order[-1]}"
    pdf_name  = f"PFS_SkySubQA_pfsCoadd_ContinuumPlots_{_file_tag(collections_safe, combination)}.pdf"

    with PdfPages(pdf_name) as pdf:
        df_cont = pd.read_csv(continuum_file)

        all_data_flux  = {arm: [] for arm in ARMS}
        all_data_ratio = {arm: [] for arm in ARMS}
        valid_groups   = []

        for obj_group in obj_groups_order:
            df_v = df_cont[df_cont["group"] == obj_group]
            if len(df_v) == 0:
                continue
            valid_groups.append(obj_group)
            for arm in ARMS:
                flux_col = f"FluxContinuum_{arm}"
                sky_col  = f"SkyContinuum_{arm}"
                df_valid = df_v[[flux_col, sky_col]].dropna()
                f_arr    = df_valid[flux_col].to_numpy()
                s_arr    = df_valid[sky_col].to_numpy()
                all_data_flux[arm].append(f_arr if len(f_arr) > 0 else np.array([np.nan]))
                if len(f_arr) > 0:
                    ratio = (f_arr / s_arr) * 100
                    ratio_clean = ratio[np.isfinite(ratio)]
                    all_data_ratio[arm].append(
                        ratio_clean if len(ratio_clean) > 0 else np.array([np.nan]))
                else:
                    all_data_ratio[arm].append(np.array([np.nan]))

        n_valid = len(valid_groups)

        # Per-arm per-obj_group stats for line plots
        flux_med  = {arm: [float(np.nanmedian(d))         for d in all_data_flux[arm]]  for arm in ARMS}
        flux_p16  = {arm: [float(np.nanpercentile(d, 16)) for d in all_data_flux[arm]]  for arm in ARMS}
        flux_p84  = {arm: [float(np.nanpercentile(d, 84)) for d in all_data_flux[arm]]  for arm in ARMS}
        ratio_med = {arm: [float(np.nanmedian(d))         for d in all_data_ratio[arm]] for arm in ARMS}
        ratio_p16 = {arm: [float(np.nanpercentile(d, 16)) for d in all_data_ratio[arm]] for arm in ARMS}
        ratio_p84 = {arm: [float(np.nanpercentile(d, 84)) for d in all_data_ratio[arm]] for arm in ARMS}

        # Global y-limits: flux line
        all_fp16 = [v for arm in ARMS for v in flux_p16[arm] if np.isfinite(v)]
        all_fp84 = [v for arm in ARMS for v in flux_p84[arm] if np.isfinite(v)]
        if all_fp16 and all_fp84:
            pad_fl = (np.percentile(all_fp84, 98) - np.percentile(all_fp16, 2)) * 0.15
            ylim_lo_flux_line = np.percentile(all_fp16, 2)  - pad_fl
            ylim_hi_flux_line = np.percentile(all_fp84, 98) + pad_fl
        else:
            ylim_lo_flux_line, ylim_hi_flux_line = -100, 100

        # Global y-limits: ratio line
        all_rp16 = [v for arm in ARMS for v in ratio_p16[arm] if np.isfinite(v)]
        all_rp84 = [v for arm in ARMS for v in ratio_p84[arm] if np.isfinite(v)]
        if all_rp16 and all_rp84:
            pad_rl = (np.percentile(all_rp84, 98) - np.percentile(all_rp16, 2)) * 0.15
            ylim_lo_ratio_line = np.percentile(all_rp16, 2)  - pad_rl
            ylim_hi_ratio_line = np.percentile(all_rp84, 98) + pad_rl
        else:
            ylim_lo_ratio_line, ylim_hi_ratio_line = -10, 10

        chunks  = [list(range(i, min(i + GROUPS_PER_PAGE, n_valid)))
                   for i in range(0, n_valid, GROUPS_PER_PAGE)]
        n_pages = len(chunks)

        # ---- Flux continuum line plots (3 arm lines overlaid) ----
        _section_page_coadd(pdf, "Residual Continuum", color='#2166ac',
                      group_str=group_str, collections=collections, repo=repo,
                      combination=combination, cat_str=cat_str)
        for page_idx, idx_chunk in enumerate(chunks):
            chunk_groups = [valid_groups[i] for i in idx_chunk]
            n = len(chunk_groups)
            page_label = f" (Page {page_idx + 1}/{n_pages})" if n_pages > 1 else ""

            fig, ax = plt.subplots(figsize=(max(12, n * 0.3), 6))
            for arm in ARMS:
                chunk_med = [flux_med[arm][i] for i in idx_chunk]
                chunk_p16 = [flux_p16[arm][i] for i in idx_chunk]
                chunk_p84 = [flux_p84[arm][i] for i in idx_chunk]
                ax.fill_between(range(n), chunk_p16, chunk_p84,
                                color=ARM_COLORS[arm], alpha=0.15)
                ax.plot(range(n), chunk_med, marker='o', color=ARM_COLORS[arm],
                        linewidth=1.2, markersize=4, label=ARM_LABELS[arm])
            ax.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.7)
            ax.set_xticks(range(n))
            ax.set_xticklabels(chunk_groups, rotation=90)
            ax.set_xlabel("catId-obj_group")
            ax.set_ylabel("Residual continuum [nJy]")
            ax.set_ylim(ylim_lo_flux_line, ylim_hi_flux_line)
            ax.set_title(f"Residual Continuum in PFSCoadd SKY Objects per obj_group (All Arms)\n"
                         f"Collections={collections}, Combination={combination}{page_label}")
            handles, _ = ax.get_legend_handles_labels()
            handles.append(Patch(facecolor='gray', alpha=0.3, edgecolor='none', label='16th–84th percentile of objects'))
            ax.legend(handles=handles, loc='upper left', fancybox=True, framealpha=0.5)
            ax.grid(True, alpha=0.4)
            ax.yaxis.set_minor_locator(AutoMinorLocator())
            ax.grid(True, axis="y", which="minor", linestyle=":", alpha=0.3)
            fig.tight_layout()
            _save_raster(pdf)
            plt.close()

        # ---- Flux/Sky ratio line plots (3 arm lines overlaid) ----
        _section_page_coadd(pdf, "Residual Continuum / Sky Continuum", color='#b2182b',
                      group_str=group_str, collections=collections, repo=repo,
                      combination=combination, cat_str=cat_str)
        for page_idx, idx_chunk in enumerate(chunks):
            chunk_groups = [valid_groups[i] for i in idx_chunk]
            n = len(chunk_groups)
            page_label = f" (Page {page_idx + 1}/{n_pages})" if n_pages > 1 else ""

            fig, ax = plt.subplots(figsize=(max(12, n * 0.3), 6))
            for arm in ARMS:
                chunk_med = [ratio_med[arm][i] for i in idx_chunk]
                chunk_p16 = [ratio_p16[arm][i] for i in idx_chunk]
                chunk_p84 = [ratio_p84[arm][i] for i in idx_chunk]
                ax.fill_between(range(n), chunk_p16, chunk_p84,
                                color=ARM_COLORS[arm], alpha=0.15)
                ax.plot(range(n), chunk_med, marker='o', color=ARM_COLORS[arm],
                        linewidth=1.2, markersize=4, label=ARM_LABELS[arm])
            ax.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.7)
            ax.set_xticks(range(n))
            ax.set_xticklabels(chunk_groups, rotation=90)
            ax.set_xlabel("catId-obj_group")
            ax.set_ylabel("Residual continuum / sky continuum [%]")
            ax.set_ylim(ylim_lo_ratio_line, ylim_hi_ratio_line)
            ax.set_title(f"Residual Continuum Relative to Sky Continuum in PFSCoadd SKY Objects per obj_group (All Arms)\n"
                         f"Collections={collections}, Combination={combination}{page_label}")
            handles, _ = ax.get_legend_handles_labels()
            handles.append(Patch(facecolor='gray', alpha=0.3, edgecolor='none', label='16th–84th percentile of objects'))
            ax.legend(handles=handles, loc='upper left', fancybox=True, framealpha=0.5)
            ax.grid(True, alpha=0.4)
            ax.yaxis.set_minor_locator(AutoMinorLocator())
            ax.grid(True, axis="y", which="minor", linestyle=":", alpha=0.3)
            fig.tight_layout()
            _save_raster(pdf)
            plt.close()

    groups_no_data = [v for v in obj_groups_order if v not in valid_groups]
    print(f"\n{'='*60}")
    print(f"  Sky line and continuum line plots")
    print(f"{'='*60}")
    print(f"  Total obj_groups            : {len(obj_groups_order)}")
    print(f"  obj_groups plotted          : {n_valid}")
    print(f"  obj_groups skipped (no data): {len(groups_no_data)}  {groups_no_data if groups_no_data else ''}")
    print(f"{'='*60}")
    print(f"  Saved: {pdf_name}")
    print(f"{'='*60}")


# ==== MEDIAN SPECTRA ====
def _plot_median_spectra_coadd(obj_groups, collections, df_skyline, repo, pdf,
                         combination, task, label, refLines):
    ok, nodata, failed = [], [], []
    for obj_group in obj_groups:
        print(f"\n=== [{label}] Processing obj_group {obj_group} ===")
        df_obj_group = df_skyline[
            (df_skyline["group"] == obj_group) &
            (df_skyline[[f"SkyLineResidual_pct_{arm}" for arm in ARMS]].notna().any(axis=1))
        ].copy()
        if len(df_obj_group) == 0:
            print(f"  [SKIP] obj_group {obj_group}: no objects with sky line data found.")
            nodata.append(obj_group)
            continue
        try:
            butler = Butler(repo, collections=collections)
            cat_id, number = (int(v) for v in obj_group.split("-"))
            pfscoadd = butler.get("pfsCoadd", combination=combination, cat_id=cat_id,
                                  instrument='PFS', obj_group=number)
            records = []
            for objid in df_obj_group["Objid"].to_numpy():
                try:
                    pfsobject = pfscoadd[int(objid)]
                    wav = _flatten(pfsobject.wavelength).astype(np.float64)
                    flux = _flatten(pfsobject.flux).astype(np.float64).copy()
                    bad = _effectively_bad(pfsobject, len(wav))
                    flux[bad] = np.nan
                    records.append((wav, flux))
                except Exception as e:
                    print(f"    obj_group {obj_group} objId {objid} skipped: {e}")
            if not records:
                nodata.append(obj_group)
                continue

            wav_common, flux_stack = _stack_on_common_grid(records)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                median_flux = np.nanmedian(flux_stack, axis=0)
                p16_flux = np.nanpercentile(flux_stack, 16, axis=0)
                p84_flux = np.nanpercentile(flux_stack, 84, axis=0)
                p2_flux  = np.nanpercentile(flux_stack,  2, axis=0)
                p98_flux = np.nanpercentile(flux_stack, 98, axis=0)

            nan_mask = ~np.isfinite(median_flux)
            try:
                cont_median = _fit_continuum(
                    task, wav_common, np.where(nan_mask, 0.0, median_flux), nan_mask, refLines)
                cont_median[nan_mask] = np.nan
            except Exception:
                cont_median = np.full_like(median_flux, np.nan)
            plt.close("all")

            band_lo = np.nanpercentile(p16_flux, 20)
            band_hi = np.nanpercentile(p84_flux, 80)
            pad_full = (band_hi - band_lo) * 0.10
            ylim_full = (band_lo - pad_full, band_hi + pad_full)

            arm_ylims = {}
            for arm in ARMS:
                lo, hi = CONT_RANGES[arm]
                flux_a = median_flux[(wav_common >= lo) & (wav_common <= hi)]
                plo, phi = ARM_YLIM_PCTS[arm]
                a_lo = np.nanpercentile(flux_a, plo)
                a_hi = np.nanpercentile(flux_a, phi)
                a_pad = (a_hi - a_lo) * 0.10
                arm_ylims[arm] = (a_lo - a_pad, a_hi + a_pad)
            bounds = [(lo, hi) for lo, hi in arm_ylims.values() if np.isfinite(lo) and np.isfinite(hi)]
            if bounds:
                shared_lo = min(v[0] for v in bounds)
                shared_hi = max(v[1] for v in bounds)
            else:
                shared_lo, shared_hi = -10, 10

            fig = plt.figure(figsize=(16, 12))
            gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.42, wspace=0.3)
            ax_top = fig.add_subplot(gs[0, :])
            ax_arm = {'b': fig.add_subplot(gs[1, 0]),
                      'r': fig.add_subplot(gs[1, 1]),
                      'n': fig.add_subplot(gs[1, 2])}
            ax_top.fill_between(wav_common, p2_flux, p98_flux, color='gray', alpha=0.15, label='2nd–98th %ile')
            ax_top.fill_between(wav_common, p16_flux, p84_flux, color='gray', alpha=0.30, label='16th–84th %ile')
            ax_top.plot(wav_common, median_flux, color='blue', linewidth=0.5,
                        label=f'Median flux  (N={len(records)})')
            ax_top.plot(wav_common, cont_median, color='orange', linewidth=1.2, label='Continuum fit')
            ax_top.axhline(0, color='black', linestyle=':', linewidth=1.5, alpha=0.8)
            ax_top.set_xlim(float(np.nanmin(wav_common)), float(np.nanmax(wav_common)))
            ax_top.set_ylim(*ylim_full)
            ax_top.set_xlabel("Wavelength [nm]")
            ax_top.set_ylabel("Flux [nJy]")
            ax_top.set_title(
                f"PFSCoadd Median Spectrum  catId-obj_group={obj_group}  [{label}]\n"
                f"Collections={collections}, Combination={combination}")
            ax_top.legend(fontsize=8, loc='upper left', fancybox=True, framealpha=0.5)
            ax_top.minorticks_on()
            ax_top.grid(True, alpha=0.3)

            for arm, ax_a in ax_arm.items():
                flo, fhi = ARM_FULL_RANGES[arm]
                mask_a = (wav_common >= flo) & (wav_common <= fhi)
                if not mask_a.any():
                    ax_a.set_visible(False)
                    continue
                ax_a.plot(wav_common[mask_a], median_flux[mask_a], color=ARM_COLORS[arm],
                          linewidth=0.5, label='Median flux')
                ax_a.plot(wav_common[mask_a], cont_median[mask_a], color='black',
                          linewidth=1.2, label='Continuum fit')
                ax_a.axhline(0, color='black', linestyle=':', linewidth=1.2, alpha=0.8)
                ax_a.set_xlim(flo, fhi)
                ax_a.set_ylim(shared_lo, shared_hi)
                ax_a.set_xlabel("Wavelength [nm]")
                ax_a.set_ylabel("Flux [nJy]")
                median = _continuum_median(wav_common, cont_median, arm)
                value = f"{median:.2f}" if np.isfinite(median) else "nan"
                ax_a.set_title(f"{ARM_LABELS[arm]} - Continuum (Median) = {value} nJy")
                ax_a.legend(fontsize=7, loc='upper left', fancybox=True, framealpha=0.5)
                ax_a.minorticks_on()
                ax_a.grid(True, alpha=0.3)

            fig.tight_layout()
            _save_raster(pdf)
            plt.close()
            gc.collect()
            print(f"  [OK]   obj_group {obj_group}: plotted successfully ({len(records)} objects).")
            ok.append(obj_group)
        except Exception as e:
            plt.close('all')
            print(f"  [FAIL] obj_group {obj_group}: {e}")
            failed.append(obj_group)

    print(f"\n{'='*55}")
    print(f"  Median Spectra Plot Summary [{label}]")
    print(f"{'='*55}")
    print(f"  Total obj_groups  : {len(obj_groups)}")
    print(f"  Successfully plotted: {len(ok)}")
    print(f"  Skipped (no data)   : {len(nodata)}  {nodata if nodata else ''}")
    print(f"  Failed (error)      : {len(failed)}  {failed if failed else ''}")
    print(f"{'='*55}")


# ==== MEDIAN SPECTRA: BEST / WORST obj_groups BY OFFSET ====
def plot_coadd_spectra(collections, collections_safe, obj_groups_order, skyline_file,
                       summary_file, repo, combination, n_plot):
    df_s = pd.read_csv(summary_file)
    df_s = df_s[df_s["group"].isin(obj_groups_order)].copy()
    # ContinuumFlux_median_abs is the median |object continuum| across arms. A
    # blank would otherwise rank as closest to zero, so those rows are dropped.
    n_before = len(df_s)
    df_s = df_s.dropna(subset=["ContinuumFlux_median_abs"])
    best = df_s.nsmallest(min(n_plot, len(df_s)), "ContinuumFlux_median_abs")["group"].tolist()
    worst = df_s.nlargest(min(n_plot, len(df_s)), "ContinuumFlux_median_abs")["group"].tolist()

    suffix = _file_tag(collections_safe, combination)
    pdf_name = f"PFS_SkySubQA_pfsCoadd_MedianSpectra_{suffix}.pdf"
    print(f"\n  Median spectra: {len(obj_groups_order)} total obj_groups")
    print(f"    Ranked : {len(df_s)}  |  Skipped, missing score : {n_before - len(df_s)}")
    print(f"    Best   : {len(best)}  |  Worst : {len(worst)}")

    refLines = _sky_lines_coadd()
    task = FitContinuumTask(FitContinuumTask.ConfigClass())
    df_skyline = pd.read_csv(skyline_file)

    def _cover(pdf, title, color, groups):
        fig, ax = plt.subplots(figsize=(16, 6))
        ax.axis('off')
        ax.text(0.5, 0.82, title, transform=ax.transAxes,
                fontsize=28, fontweight='bold', ha='center', va='center', color=color)
        ax.text(0.5, 0.45,
                f"Repo = {repo}\n"
                f"Collections = {collections}\n"
                f"Combination = {combination}\n"
                f"CatID = {', '.join(sorted({group.split('-')[0] for group in groups}))}\n"
                f"Total obj_groups = {len(obj_groups_order)}\n"
                f"obj_groups plotted = {len(groups)}",
                transform=ax.transAxes, fontsize=14, ha='center', va='center', linespacing=1.8)
        ax.text(0.5, 0.08, ", ".join(str(group) for group in groups),
                transform=ax.transAxes, fontsize=10, ha='center', va='center')
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

    with PdfPages(pdf_name) as pdf:
        for groups, title, color, label in [(best, "Best obj_groups", '#2166ac', "BEST"),
                                            (worst, "Worst obj_groups", '#b2182b', "WORST")]:
            _cover(pdf, title, color, groups)
            _plot_median_spectra_coadd(groups, collections, df_skyline, repo, pdf,
                                 combination, task, label=label, refLines=refLines)

    print(f"{'='*55}")
    print(f"  Saved: {pdf_name}")
    print(f"{'='*55}")


# ==== EXECUTION ====

def run_merged(repo, collections, cpu_cores):
    butler           = Butler(repo, collections=collections)
    collections_safe = collections.replace('/', '_')
    visits           = sorted({dataRef.dataId['visit']
                               for dataRef in butler.registry.queryDatasets('pfsMerged')})
    #visits = sorted([141567, 141568])

    if not visits:
        raise RuntimeError(f"No pfsMerged visits found in collections={collections!r} (repo={repo!r})")

    visit_str = f"{visits[0]}-{visits[-1]}"
    log_file  = f"SkySubQA_pfsMerged_Log_Visits={visit_str}_Collections={collections_safe}.txt"

    with _Tee(log_file):
        df_summary, skyline_file, summary_file, continuum_file, visits_order, collections_safe = \
            process_visits_merged(visits, collections, cpu_cores, repo)
        plot_skyline_lines_merged(skyline_file, collections, collections_safe, visits_order, repo)
        plot_skyline_histograms_merged(skyline_file, collections, collections_safe, visits_order, repo)
        plot_continuum_plots_merged(continuum_file, collections, collections_safe, visits_order, repo)
        plot_pfs_merged_spectra(collections, collections_safe, visits_order,
                                skyline_file, summary_file, repo, N_PLOT)


def run_calibrated(repo, collections, cpu_cores):
    butler           = Butler(repo, collections=collections)
    collections_safe = collections.replace('/', '_')
    visits           = sorted({dataRef.dataId['visit']
                               for dataRef in butler.registry.queryDatasets('pfsCalibrated')})
    #visits = sorted([141567, 141568])

    if not visits:
        raise RuntimeError(f"No pfsCalibrated visits found in collections={collections!r} (repo={repo!r})")

    visit_str = f"{visits[0]}-{visits[-1]}"
    log_file  = f"SkySubQA_pfsCalibrated_Log_Visits={visit_str}_Collections={collections_safe}.txt"

    with _Tee(log_file):
        df_summary, skyline_file, summary_file, continuum_file, visits_order, collections_safe = \
            process_visits_calibrated(visits, collections, cpu_cores, repo)
        plot_skyline_lines_calibrated(skyline_file, collections, collections_safe, visits_order, repo)
        plot_skyline_histograms_calibrated(skyline_file, collections, collections_safe, visits_order, repo)
        plot_continuum_plots_calibrated(continuum_file, collections, collections_safe, visits_order, repo)
        plot_calibrated_spectra(collections, collections_safe, visits_order,
                                skyline_file, summary_file, repo, N_PLOT)


def run_coadd(repo, collections, combination, cpu_cores):
    butler = Butler(repo, collections=collections)
    collections_safe = collections.replace('/', '_')
    refs = list(butler.registry.queryDatasets(
        'pfsCoadd', where=f"combination='{combination}'"))
    if not refs:
        found = sorted({ref.dataId['combination']
                        for ref in butler.registry.queryDatasets('pfsCoadd')})
        raise RuntimeError(
            f"No pfsCoadd datasets for combination={combination!r}. "
            f"Combinations in this collection: {found if found else 'none'}")

    groups = sorted({(ref.dataId['cat_id'], ref.dataId['obj_group']) for ref in refs
                     if SKY_CATID_RANGE[0] <= ref.dataId['cat_id'] <= SKY_CATID_RANGE[1]})
    if not groups:
        raise RuntimeError(f"No pfsCoadd datasets with a sky catId in {SKY_CATID_RANGE}")
    log_file = f"SkySubQA_pfsCoadd_Log_{_file_tag(collections_safe, combination)}.txt"
    print(f"\n{len(groups)} obj_groups to process")

    with _Tee(log_file):
        df_summary, skyline_file, summary_file, continuum_file, obj_groups_order, collections_safe = \
            process_obj_groups(groups, repo, collections, combination, cpu_cores)
        # catIds that actually supplied data, for the banner pages
        cat_str = ", ".join(str(c) for c in sorted(pd.read_csv(skyline_file)["CatId"].unique()))
        args = (collections, collections_safe, obj_groups_order, repo, combination, cat_str)
        plot_skyline_lines_coadd(skyline_file, *args)
        plot_skyline_histograms_coadd(skyline_file, *args)
        plot_continuum_plots_coadd(continuum_file, *args)
        plot_coadd_spectra(collections, collections_safe, obj_groups_order, skyline_file,
                           summary_file, repo, combination, N_PLOT)


DATA_TYPES = ("pfsMerged", "pfsCalibrated", "pfsCoadd")
COADD_ONLY = ("combination",)


def _data_type(value):
    """Accept the data type in any capitalisation."""
    return {name.lower(): name for name in DATA_TYPES}.get(value.lower(), value)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Sky-subtraction QA. There are no defaults: all inputs must be given.")
    parser.add_argument("--data_type", type=_data_type, choices=DATA_TYPES,
                        help="which data product to analyse")
    parser.add_argument("--drp2d_dir", help="Butler repository (2D DRP datastore)")
    parser.add_argument("--collections", help="Butler collection to read")
    parser.add_argument("--combination", help="pfsCoadd only: combination, e.g. brn_run29")
    parser.add_argument("--cpu_cores", type=int, help="number of worker processes")
    parser.add_argument("--qa_output_dir", help="directory for all outputs, created if missing")
    args = parser.parse_args(argv)

    # Checked here, not by argparse, so that one message lists everything missing
    needed = ["data_type", "drp2d_dir", "collections", "cpu_cores", "qa_output_dir"]
    if args.data_type == "pfsCoadd":
        needed += COADD_ONLY
    missing = [f"--{name}" for name in needed if getattr(args, name) in (None, "")]
    if missing:
        note = ""
        if args.data_type == "pfsCoadd":
            note = " (pfsCoadd needs --combination as well as the usual inputs)"
        parser.error(f"missing required inputs: {', '.join(missing)}{note}")

    if args.data_type != "pfsCoadd":
        extra = [f"--{name}" for name in COADD_ONLY if getattr(args, name) is not None]
        if extra:
            parser.error(f"{', '.join(extra)} can only be used with --data_type pfsCoadd")
    return args


def main(argv=None):
    args = parse_args(argv)
    repo          = os.path.abspath(args.drp2d_dir)
    qa_output_dir = os.path.abspath(args.qa_output_dir)

    shown = [("Data type", args.data_type), ("Butler repo", repo), ("Collections", args.collections)]
    if args.data_type == "pfsCoadd":
        shown += [("Combination", args.combination)]
    shown += [("CPU cores", args.cpu_cores), ("QA output dir", qa_output_dir)]
    for label, value in shown:
        print(f"{label + ':':<15}{value}")
    print(flush=True)

    os.makedirs(qa_output_dir, exist_ok=True)
    os.chdir(qa_output_dir)   # all outputs use bare file names

    if args.data_type == "pfsMerged":
        run_merged(repo, args.collections, args.cpu_cores)
    elif args.data_type == "pfsCalibrated":
        run_calibrated(repo, args.collections, args.cpu_cores)
    else:
        run_coadd(repo, args.collections, args.combination, args.cpu_cores)


if __name__ == "__main__":
    main()
