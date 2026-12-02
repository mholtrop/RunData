# README_CHANGES — HPSRun2021.py maintenance fixes (2026-12-01)

Goal: make `HPSRun2021.py` run again with current Python packages **without changing its functionality**.

Environment it was tested in: conda env `R`: Python 3.12.16, pandas 3.1.1, numpy 2.5.4, plotly 7.2.0,
sqlalchemy 2.1.9.

These changes are applied on top of `master` at `3a96a73`. That master already contains the 2024 ssh-tunnel
access to Mya (epicsweb), so **`RunData/MyaData.py` is not changed here**. An earlier attempt, which included a
new epicsweb SSO login and a SOCKS-proxy option, is kept on the local branch `hps2021-fixes` for reference only.
It is superseded by master's tunnel code and should not be merged.

The script uses the shared `RunData/RunData.py` library, and some of the failures were there. Those library
fixes are backward compatible, so the other scripts that use the library should only benefit.

---

## Changes in `HPSRun2021.py`

| # | Location | Problem | Fix |
|---|----------|---------|-----|
| 1 | `setup_plot_structures()`: `plot_runs1.append(plot_runs2)`, `starts1.append(...)`, `ends1.append(...)` | **Crash (always):** `DataFrame.append`/`Series.append` were removed in pandas 2.0. | Replaced with `pd.concat([...])`, which gives the same result. |
| 2 | Luminosity branch, `ends_lumi.append(...)` | **Crash (when this branch runs):** same `Series.append` removal. | Replaced with `pd.concat([ends_lumi, ends_lumi.iloc[-1:]])`. |
| 3 | `fig.update_layout(...)`, all `fig.update_yaxes(...)`, `fig.update_xaxes(...)` | **Crash (plot mode):** the `titlefont` property was removed in plotly 6 (`ValueError: Bad property path: titlefont`). | `titlefont=` changed to `title_font=` on the axes. For the layout, the font moved into the title: `go.layout.Title(..., font=dict(size=24))`. The rendered layout is identical. |
| 4 | `plot_sumcharge_norm_t = plot_sumcharge_t` | **Bug:** both names pointed to the same list, so the "norm" loop also appended to `plot_sumcharge_t`. The "Luminosity Live", "Total Charge Live" and "Tot Charge * targ thick/20 µm" curves had about twice as many x-values as y-values (2050 vs 1026 in the test). Plotly silently drops the extras, so the plot still looked right. | `plot_sumcharge_norm_t` is now built as its own list from the same start/end times. The drawn points are identical to before. |
| 5 | Same block, when `sum_charge_norm` is missing | **Latent crash:** `plot_sumcharge_norm_v` was never defined, so charge mode (`-c`) would stop with a `NameError`. | Set `plot_sumcharge_norm_t`/`_v` to `[0, 0]` in that case. |
| 6 | `setup_rundata_structures()` | **Bug:** it used the global `args.date_from`/`args.date_to` instead of its own `date_from`/`date_to` parameters. This only worked when called from `main()`; on `import HPSRun2021` it raised an `AttributeError`. | Now uses the parameters. `main()` passes the same values, so command-line behavior is unchanged. |
| 7 | `compute_plot_runs()` | New columns were added to a slice of `data.All_Runs`, which triggers `SettingWithCopyWarning` and pandas-version-dependent behavior. | Added `.copy()` to the selection. Same results. |
| 8 | Excel section: `for c in columns: ... columns.remove(c)` | **Bug:** removing items while looping over the list skips the next item. With two neighboring missing columns, `to_excel` fails with a `KeyError`. | The loop now goes over `list(columns)`, a copy. |
| 9 | Excel section: `print("Write new Excel table ... {start_time} ...")` | The `f` prefix was missing, so it printed the literal `{start_time}`. | Added the `f` prefix. |
| 10 | `if len(sumch > 3):` | **Suspicious code:** `len(sumch > 3)` is the length of a boolean Series, i.e. the same as `len(sumch) > 0`. | Written as `len(sumch) > 0` with a comment. **The behavior is deliberately unchanged** (see open questions). |
| 11 | Charge mode, the "Charge on 8 µm W" / "Charge on 20 µm W" traces | **Latent crash:** a `KeyError` if one of those targets has no runs in the date range. | Each trace is now added only if that target has data. If it has data, the output is identical. |

The user's own edit is kept as is: the `chart_studio` import, the `-C/--chart` option and the `charts.plot(...)`
call are commented out (no longer needed).

## Changes in `RunData/RunData.py` (shared library)

| # | Location | Problem | Fix |
|---|----------|---------|-----|
| L1 | `add_current_cor()`: `np.trapz` (3×) | **Crash:** `np.trapz` was removed in NumPy 2.x. | A module-level `_trapezoid` uses `np.trapezoid` when available and falls back to `np.trapz` on older NumPy. Same numbers. |
| L2 | `add_current_data_to_runs()`: `np.NaN` | **Crash:** `np.NaN` was removed in NumPy 2.0. | Changed to `np.nan`. |
| L3 | `get_runs_only()`, no-RCDB branch: `if len(self.All_Runs):` | **Crash** (`TypeError`) when the RCDB is unreachable and the cache returned nothing (`All_Runs` is `None`). | Changed to `if self.All_Runs is not None and len(self.All_Runs):`. |

Not needed on master: the branch version also converted the `selected` column to `bool`, because pandas 3
refuses to store `True` in an int64 column read from the cache. Master already avoids this by storing `selected`
as `1`/`0` everywhere, so that change was **not** ported (it would actually conflict).

---

## Verification

* A test harness fed 578 synthetic 2021-style runs through `main()`, with the RCDB and Mya replaced by stubs.
  The runs cover Sep 10 to Nov 5, 2021, with W targets and production, calibration and 1-pass triggers.
* Baseline: the original script with *only* the `titlefont` fix (the minimum needed to run at all).
* For `-p` (luminosity) and `-p -c` (charge), every trace (names, x, y) and the full layout are **identical** to
  the baseline. The only difference is that the extra x-values from fix #4 are gone.
* For `-e`, the Excel table is identical to the baseline except `selected` = `1` instead of `True`. That comes
  from master's integer convention, not from these changes.
* No pandas `FutureWarning` is raised.
* Not yet tested: a real run with RCDB and Mya data through master's tunnel.

## Environment notes (conda env `R`, created 2026-11-10)

* RCDB needs `mysqlclient` **with MySQL 8.x client libraries**. MySQL 9 dropped the `mysql_native_password`
  login method that `clasdb.jlab.org` uses (error 2059). Installed: `mysqlclient 2.2.4`, `mysql-libs 8.3.0`.
* `kaleido` (PDF/PNG output) and `openpyxl` (Excel output) are needed. Both are now installed.

## Open questions (functionality NOT changed — need a decision)

1. **`len(sumch > 3)`** (fix #10): was the intent `len(sumch) > 3`, i.e. only draw a per-target curve when the
   target has more than 3 runs? Currently any target with at least 1 run is drawn.
2. **"Fixing at index" block** in the luminosity branch: the test
   `ends_lumi.iloc[num_runs_before_eight_week_end-1] > end_time_proposed_run` can only be true when
   `num_runs_before_eight_week_end == 0`. The comment suggests the intent was `iloc[num_runs_before_eight_week_end]`.
3. **Import-time cache file**: when the module is imported, it uses `HPS_run_2021.sqlite3`, while `main()` uses
   `HPS_run_cache.sqlite3`.
4. **`dt` uses a factor of `999`** instead of `1000` (ms). This makes the bars slightly narrower but raises
   `event_rate` by 0.1%. Left as is.

---

## New feature: average beam current while the beam is fully on (2026-12-01)

**`RunData/RunData.py`**

* New method `RunData.beam_on_current(current, start, end)`. It returns
  `(avg_current_beam_on [nA], I_ref [nA], beam_on_time [s], beam_on_fraction)`.
  * Mya event-mode data holds each value until the next sample, so all averages are **time-weighted**. A plain
    sample mean is biased, because ramps and trips have many samples (synthetic test: 60 nA instead of 121.6 nA).
  * Reference current `I_ref` = time-weighted median of the samples above `beam_off_threshold`.
  * "Fully on" = `I > beam_on_fraction_of_ref * I_ref`. This excludes beam off, trips and ramps.
  * Samples are clipped to the run's start and end. NaN counts as beam off. With no beam: avg = NaN, time = fraction = 0.
  * Mya `ms` stamps are server wall-clock time treated as UTC. Start and end are converted the same way
    (`pd.Timestamp(t).value`), not with `.timestamp()`, which would depend on the local timezone. Checked on real
    runs: the first and last samples are within 0.2–3.5 s of the run start and end.
* New settings in `__init__`: `self.beam_off_threshold = 1.0` (nA) and `self.beam_on_fraction_of_ref = 0.8`.
* `add_current_cor()` stores the new columns `beam_current_on`, `beam_current_ref`, `beam_on_time` and
  `beam_on_fraction`. They use the raw current after the target-attenuation correction, without the livetime
  correction. The "already done" early return now also requires `beam_on_fraction`, so runs processed before
  this change get the new columns too.

**`HPSRun2021.py`**

* The hover text shows `<I> beam on: 119.3 nA (88% of run)` when the column is present.
* The Excel export gains the columns `beam_current_on`, `beam_on_fraction` and `beam_on_time`.

**Verification**

* Unit tests on synthetic profiles all pass: steady beam, trip plus dense ramp, NaN data, no beam, clipping, empty data.
* Real data, Oct 1–3 2021 (14 runs): beam-on current 119.2–119.9 nA, consistent with the nominal 120 nA.
  Beam-on fraction 53–100%. A plot of runs 14431 and 14428 confirms that trips, beam-off periods and ramps are excluded.
  Short overshoots (~130 nA) right after beam recovery are counted as beam on; their effect is ~0.1 nA.

---

## New feature: SVT position versus time per run, written to CSV (2026-12-01)

**Channels** (found with the epicsweb myquery channel search, `hps:svt%`):

| Channel | Meaning |
|---------|---------|
| `hps:svt_top:motor.RBV`, `hps:svt_bot:motor.RBV` | Motor read back (stage position). |
| `hps:svt_top:motor`, `hps:svt_bot:motor` | Motor set point. |
| `hps:svt:top:si`, `hps:svt:bot:si` | **Silicon edge position in mm**, calculated by the IOC from the RBV: `top = 8.6242 - 0.4509*RBV`, `bot = -8.215 + 0.4227*RBV` (same as `HPSSVTStatus.py`). Updated with every RBV change. **Used for the CSV.** |
| `hps:svt:{top,bot}:si_desired` | Requested position (mm). |
| `hps:svt:{top,bot}:wire` | Wire position calculated from the RBV. |

**`HPSRun2021.py`**

* New option `-s FILE.csv` / `--svt FILE.csv`. It writes `run, time, svt_top_mm, svt_bot_mm` for every run that
  `get_runs` selects (date range from `-f`/`-t`).
  * For each run there is a row at the run start, a row for every change of either position, and a row at the run end.
    Top and bottom are forward-filled onto a common time line.
  * The time is JLab local time, the same convention as the RCDB start and end times.
* It prints the runs where the top or bottom position changed by more than 0.05 mm (`tolerance`) during the run.
* If `-s` is given without `-p`, `-l` or `-e`, the script stops after writing the CSV and skips the charge
  computation. Combined with those options, it behaves as before.
* New function `write_svt_position_csv(data, filename, runs=None, tolerance=0.05)`, also usable from ipython.
  The channels are in the module-level dict `SVT_position_channels`.

**`RunData/MyaData.py`**

* `get()` has a new optional argument `prior=False`. With `prior=True`, myquery's "prior point" (`p=on`) is requested.
  That is the last value before the start, time stamped at the start. Without it, a channel that does not change
  during a run returns no data at all. The default is unchanged, so existing callers behave as before.
  * Caveat: the Mya cache is keyed by channel and run. Data cached earlier *without* `prior` would be reused without
    the start point. This only matters for the SVT channels, which no earlier code cached with these names.

**Verification** (real data, Oct 1–5, 2021, 30 runs, 15325 rows, about 20 s):

* No NaN values. Every run starts exactly at its RCDB start time and ends at its end time.
* Stable runs sit at the nominal +0.502 / −0.501 mm.
* 7 runs were flagged. 6 are short runs where the SVT moved in from or out to the parked position (8.46 / −8.09 mm).
  In run 14471, the SVT started moving out 8 s before the run end (20:12:18–20:12:26).

### Update (2026-12-02), after user testing

* **Time column.** The CSV always had the full date and time, but Excel converts `2021-10-01 00:55:48.123`
  (with milliseconds) to a date and shows it as `mm:ss.0`, so it looked like a time under one hour. The time is now
  written as ISO 8601, `2021-10-01T00:55:48.123`, which Excel shows in full (checked in Excel).
* **New column `t_run_s`:** seconds since the run start.
* **New column `at_nominal`** (1/0): 1 when both top and bottom are within `SVT_nominal_tolerance` (0.05 mm) of
  `SVT_nominal_position` (+0.5 / −0.5 mm, the 2021 physics position, used for about 770 of the run's hours).
  Each row holds until the next row, so the `at_nominal == 1` intervals are the good data.
* The console summary now lists, per run, the seconds and percentage of the run that were not at nominal. It
  replaces the earlier "moved by more than 0.05 mm" list.
* Columns: `run, time, t_run_s, svt_top_mm, svt_bot_mm, at_nominal`.

### Notebook `SVT_Position_Check.ipynb` (2026-12-02)

* Reads the CSV from `HPSRun2021.py -s` and plots |position − nominal| for top and bottom versus time on a log
  scale (`LOG_Y`), with a dashed line at the tolerance.
* The background is transparent red where the SVT is not at nominal. This is recomputed from the notebook's
  `NOMINAL`/`TOLERANCE`.
* The bottom axis shows the date and time; the top axis shows the run numbers at the run starts, with grid lines.
* It also prints a table of the runs that were off nominal (seconds and %).
* Writes `SVT_position_deviation.html` and shows it in the notebook. A small script in that file re-labels the run
  axis after zoom or pan, with at most `MAX_RUN_LABELS` labels. The run ticks are date strings, because plotly does
  not draw numeric (ms) tick values on a zoomed date axis.
* Tested on the full `PhysRun2021_SVT.csv` (350 runs, 78518 rows, tolerance 0.01 mm: 57 runs off nominal), with
  screenshots at full range, 1 week and 2.5 hours.
