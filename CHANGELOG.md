<!-- Updated: 2027-01-01 -->
# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [2.1.2] - 2027-01-01

### Added

- The printed text of the 24 h MAG quick-look is read with the same OCR
  path as the UVI caption (`read_mag()` in `smile_caption.py`): the
  printed coverage window, the hour labels with their x positions, the
  `(nT)` units and the y-axis value labels, each with its OCR confidence.
  On the local fixture `SMILE_MAG_QL_24H_20261201_V02.png` it reads 26
  lines: window 0.94, 9 hour labels 0.67 to 0.83, 3 units 0.72 to 0.80,
  11 y labels 0.69 to 0.82. Issue #34.
- A `mag_window` record keeps the printed window beside the assumed one
  (the begin and end written by `nssdc_product` from `quick_type`) and
  beside the window written in two-hour file names. A mismatch beyond
  60 s is reported in the panel status and never changes the download.
  On the fixture the printed and assumed windows are identical.
- The hour labels are cross-checked against the gridline calibration:
  label count, label spacing within 10 px and 3 h per tick. On the
  fixture 9 labels match 9 gridlines, both spacings average 387.5 px and
  the largest gap difference is 2.0 px. The result is reported and never
  replaces the gridline calibration.
- A `mag_y_labels` record groups the y-axis labels and the `(nT)` units by
  panel band, found from the panel spines. The fixture has 4 panels with
  3, 2, 4 and 2 labels but only 3 units, so the panel count is not
  inferred from the units and the record notes the ambiguity. Values are
  not rescaled or converted.
- The reading of each MAG plot is cached per file (path and mtime) in its
  own LRU, 20 readings by default, overridable with
  `SMILE_UVI_MAG_READ_CACHE_SIZE`.

### Changed

- `rapidocr-onnxruntime` is pinned to `==1.2.3` in `requirements.txt`.
  Later releases declare `Requires-Python <3.13`, so `pip` does not offer
  them on Python 3.14.10, and 1.4.4 did not detect the `(nT)` units of the
  fixture.

## [2.1.1] - 2026-12-26

### Added

- The burned-in caption of each UVI quick-look frame is read once per
  frame at Download time: observation UTC, mode token, exposure, image
  size, `Max Counts` and the spacecraft position in J2000 (new module
  `smile_caption.py`, with `rapidocr-onnxruntime` as a required
  dependency). The reading is cached in `caption.json` inside the day
  folder and summarised into `frame_meta.json`, so playback and videos
  reuse it without re-running OCR. Issue #33.
- A traffic-light bulb in the orbit panel, in the same visual style as
  the archive status lights, reports whether the printed J2000 position
  agrees with the orbit products at the printed caption UTC (falling
  back to the video-layout estimate only when the caption did not
  parse): green within 0.10
  degrees and 0.5 percent of range, yellow with no caption band, red on
  disagreement, grey when nothing was measured.
- `Exp` and `Max Counts` of the current frame are shown on screen, and
  the caption exposure moves the aurora display window. This is display
  scaling, not radiometry.

### Changed

- Caption header parsing now tolerates the OCR misreading the printed
  spaces as punctuation: a dot between the date and the time and a
  dash before UT, both observed on real 2026-12-02 quick-looks.
- The day caption cache moves to version 2, so records read by the
  first 2.1.1 caption builds are re-read once after the upgrade
  instead of being reused with their unparsed headers.
- The aurora detection no longer discards every row from 440 to the
  bottom of the frame: the caption is found by its printed colour and
  only its row bands are excluded, so the rest of the lower frame is
  usable again. A caption-less frame keeps the identical detection.
  Issue #33.

## [2.1.0] - 2026-12-25

### Added

- The **Help** button, next to **About** in the top bar, opens a dialog
  with the basic usage steps and the full scientific note (limitations,
  assumptions, calculations, telemetry meanings, fit limits). The note no
  longer sits inside the right panel: the Earth and the satellite orbit
  keep the space the note used to occupy. Issue #31.

## [2.0.6] - 2026-12-25

### Removed

- `ControlPanel.set_telemetry()`, the no-op kept for backward
  compatibility, is gone. It had no call site anywhere in the project and no
  test exercised it; `set_status()` is unchanged. Issue #11.

## [2.0.5] - 2026-12-25

### Fixed

- Clicking the check box of a row in the video catalog no longer clears the
  selection and no longer flickers: `_on_tree_click` returns `"break"` so the
  Treeview class binding never changes the selection, instead of calling
  `selection_remove` on whatever row the user had selected.

## [2.0.4] - 2026-12-25

### Fixed

- `pick_mag_daily_product()` no longer returns the first MAG product of an
  equal span. Ties are broken by the highest `item_version` compared
  numerically (so `V10` ranks above `V09`), then the latest `begin_time`,
  then the filename, so the choice no longer depends on the order of the
  TAP response. An empty or reversed window is still skipped.

## [2.0.3] - 2026-12-24

### Added

- `CONTRIBUTING.md` with the setup, test commands, branch prefixes, commit
  types, the pull request checklist and the release process. `README.md` now
  links the changelog, the scientific note and the contributing guide, and its
  architecture table lists all four application modules.

### Fixed

- `README.md` cloned a repository name that does not exist (`smile-uvi`); it
  now points at `davidglt/smile_uvi`.

## [2.0.2] - 2026-12-24

### Added

- Regression tests for interrupted writes: a `KeyboardInterrupt`
  between the write and the rename now leaves no `.part` file after
  `render_frame`, `create_video` or the video sidecar.

## [2.0.1] - 2026-12-23

### Added

- Regression tests for the two paths the 2.0.0 fixes left unproven:
  loading a video now runs to the end and shows frame 0, and the MAG
  quick-look plot is actually drawn inside the rendered frame band.

## [2.0.0] - 2026-12-21

### Added

- Write `manifest_Nsamples.csv` atomically after every download run,
  independently of attitude availability, documenting slot timing, selected
  UVI product metadata and source agency. The manifest is not deleted with a
  video because it is shared by every video of the same day and sample count.

### Changed

- Bound MAG axis-calibration entries with a 50-entry LRU cache by default,
  evicting the oldest entries while preserving cache hits. `SMILE_UVI_AXIS_CACHE_SIZE`
  sets the limit at startup and `configure_axis_cache()` changes it at runtime.
- Release 2.0.0 states the download output contract documented in the README as
  stable: the manifest CSV, the frame metadata and the orbit and attitude
  sidecars are written together after every download. Nothing available in
  1.11.x is removed.

### Fixed

- Remove the temporary `manifest_Nsamples.csv.part` file in `finally`, so
  an interrupted download leaves no orphan `.part` file behind.
- Keep the orbit view usable when the player reports a frame count that
  differs from the number of stored video timestamps. The stored timestamps
  are authoritative, so selecting a video no longer aborts loading before the
  first frame is shown and the view no longer fails on every later redraw.
- Seed the orbit panel's frame count from the stored timestamps when a video
  is selected, so the first redraw before playback starts shows the current
  satellite position instead of an empty panel.
- Query MAG products in the ESA quick-look view `smile.v_ql_data_file_latest`.
  The previous view, `smile.v_data_file_latest`, only carries auxiliary (GSS)
  rows, so every run reported "0 MAG products" and rendered frames showed
  "No MAG data" even on days with published MAG quick-look plots.

## [1.11.7] - 2026-12-20

### Fixed

- Report NSSDC quick-look status using the UVI image listing and distinguish
  API, network, response and server failures.

## [1.11.6] - 2026-12-20

### Changed

- Refresh the About dialog with current archive sources, video, orbit and
  telemetry capabilities, and explicit scientific limitations.

## [1.11.5] - 2026-12-20

### Changed

- Place telemetry in side columns around the Earth/orbit scene instead of
  reserving a bottom footer, increasing the globe size in short panels while
  keeping labels and the complete compressed orbit in separate areas.
- Group GSE coordinates, measured attitude and sub-satellite coordinates into
  one check each; clarify that the distance is measured to Earth's centre.
- Default to UTC, altitude, sub-satellite latitude/longitude and image ellipse
  eccentricity, keeping the other telemetry groups available but unchecked.

### Fixed

- Suppress supported Earth-limb arcs only where they are clearly separated
  from the auroral ellipse, preserving nearby/overlapping signal and uncertain
  cases instead of projecting the separated limb as a second auroral ring.

## [1.11.4] - 2026-12-19

### Added

- Automatically retrieve measured GSE attitude from ESA or NSSDC and retain it
  with video metadata, respecting missing samples and coverage.
- Show balanced, independently selectable telemetry blocks: UTC, altitude,
  GSE coordinates, agency and orbit type on the left; sub-satellite coordinates,
  range, image-oval eccentricity and measured attitude angles on the right.
- Experimentally estimate a fixed camera from multiple image ovals, measured
  quaternions, orbit and UTC. Apply emission-only shell projection only to
  consistent, non-degenerate fits; report rejected fits and retain the polar
  approximation otherwise.
- Explain camera-fit assumptions, method, limits and missing calibrated data
  in the scrollable note, without relabelling the measured attitude angles.
- Keep unvalidated experimental projection off by default, clarify sub-satellite
  coordinates and image ellipse eccentricity, and document scientific limits
  and reproducibility requirements.

### Changed

- Emphasize the missing aurora geolocation requirements in bold in the
  persistent note below the globe.
- Require Pillow 10.1 for scalable overlay text and SciPy for camera fitting.

### Fixed

- Detect flattened, partial and faint UVI ovals in oblique views, checking
  ellipse-fit quality rather than requiring a near-circular shape.
- Preserve image aspect ratio when extracting ellipses and mark estimated
  missing-image slot times in the telemetry.
- Retain the OEM next-midnight sample and report positions outside either
  predictive or measured retained coverage as unavailable instead of freezing.

## [1.11.3] - 2026-12-19

### Added

- Show a persistent note below the globe identifying the approximate aurora
  and listing the calibration, image geometry, alignment, attitude conventions
  and emission-height model needed for real geolocation.

### Fixed

- Isolate the UVI oval instead of copying the quick-look background onto the
  Earth; show the result as an explicitly illustrative circumpolar band.
- Orient continents and sunlight in the orbit's GSE frame using the observation
  UTC and an astronomical Earth-fixed transform. Record actual UVI frame times
  for satellite interpolation rather than stretching playback to a full day.

## [1.11.2] - 2026-12-19

### Added

- Automatically download ESA GSE OEM orbit products or NSSDC MEAS-ORBIT CDF
  products according to the selected archive, then display a synchronized
  3D-style Earth/orbit panel beside the video player with rotating continents.
  Highlight the satellite's travelled path as a persistent trail, while
  keeping the remaining orbit dimmed for context.
- Prioritize the aurora with a stable north-polar observer, fit the complete
  compressed orbit in the panel, and add a **Follow satellite** view toggle.
  Keep UVI highlights luminous across the Earth's shaded regions.

## [1.11.1] - 2026-12-19

### Fixed

- **Thread-safety in worker threads**: `start_download` and
  `start_video` now read all tkinter variables (`var_date`, `var_samples`,
  `var_prefix`, `var_fps`, `var_source`) on the main thread and pass plain
  values to the background workers via `threading.Thread(args=...)`.
  The worker functions (`_worker_download`, `_worker_video`) no longer call
  `.get()` on any `tk.Variable`, eliminating the race condition described in
  tkinter's threading rules. The local variable previously named `source`
  in the render loop of `_worker_download` was renamed to `source_img` to
  avoid shadowing the new `source` parameter.

## [1.10] - 2026-12-07

Reconstructed entry: `__version__` was set to `1.10` in commit `eb9d3b4`
(2026-12-07), replacing `1.1`, and superseded by `1.11.1` in commit `099b6d9`
(2026-12-19). No `v1.10` tag exists in this repository, so the comparison
link below uses commit hashes.

### Added

- Magnetometer (MAG) products: the new `smile_mag_day.py` module lists the
  daily SMILE MAG products of the ESA EMDS service (table
  `smile.v_data_file_latest`) for a UTC date and downloads the selected file.
- A second data source, the CNSA / NSSDC quick-look mirror (`NSSDC_BASE_URL`,
  `NSSDC_LIST_URL`, `NSSDC_IMAGE_URL`, `NSSDC_PAGE_LIMIT`), selectable in the
  top bar through `SOURCE_ESA` / `SOURCE_CNSA`, `SOURCE_LABELS` and
  `DEFAULT_SOURCE`.
- Per-source status lights: `check_tap_status`, `check_nssdc_status` and the
  `SourceStatusWidget` widget, driven by the TAP probe constants
  (`TAP_PROBE_PATHS`, `TAP_PROBE_QUERY`, `TAP_PROBE_TIMEOUT`, `TAP_LINK_URL`)
  and the `MODE_MANUAL` / `MODE_60S` auto-check modes.
- MAG band layout in the main window: `MAG_TABLE`, `FRAME_GAP`,
  `MAG_AXIS_SPINE_FRACTION`, `MAG_AXIS_HOURS_PER_TICK`, `axis_calibration`,
  `mag_axis_calibration_cached`, `gridline_columns`, `draw_fitted_text` and
  `plan_layout`.
- `README.md` gains the sections "MAG (magnetometer) band", "Data sources and
  status lights" and "NSSDC quick-look API".
- `requirements.txt` and `.python-version` are tracked.

### Changed

- `__version__` goes from `1.1` to `1.10`.

[Unreleased]: https://github.com/davidglt/smile_uvi/compare/v2.0.6...HEAD
[2.0.6]: https://github.com/davidglt/smile_uvi/compare/v2.0.5...v2.0.6
[2.0.5]: https://github.com/davidglt/smile_uvi/compare/v2.0.4...v2.0.5
[2.0.4]: https://github.com/davidglt/smile_uvi/compare/v2.0.3...v2.0.4
[2.0.3]: https://github.com/davidglt/smile_uvi/compare/v2.0.2...v2.0.3
[2.0.2]: https://github.com/davidglt/smile_uvi/compare/v2.0.1...v2.0.2
[2.0.1]: https://github.com/davidglt/smile_uvi/compare/v2.0.0...v2.0.1
[2.0.0]: https://github.com/davidglt/smile_uvi/compare/v1.11.7...v2.0.0
[1.11.7]: https://github.com/davidglt/smile_uvi/compare/2779d979202e050d0d6561560c064ce819d4564a...v1.11.7
[1.11.6]: https://github.com/davidglt/smile_uvi/compare/ac70ba9a1e22cd96f9857e54ee056bb68683b9ac...2779d979202e050d0d6561560c064ce819d4564a
[1.11.5]: https://github.com/davidglt/smile_uvi/compare/00bd9ebd0ed0eafbf26c0afb013afe730aca98b5...ac70ba9a1e22cd96f9857e54ee056bb68683b9ac
[1.11.4]: https://github.com/davidglt/smile_uvi/compare/1a3fe3c48e77b744953ce8e0cd8597b832a7d5d7...00bd9ebd0ed0eafbf26c0afb013afe730aca98b5
[1.11.3]: https://github.com/davidglt/smile_uvi/compare/db34a495e5ece08210056ea8dca643046545b832...1a3fe3c48e77b744953ce8e0cd8597b832a7d5d7
[1.11.2]: https://github.com/davidglt/smile_uvi/compare/099b6d9a754cc4d73155fe358789ef6f97d858ab...db34a495e5ece08210056ea8dca643046545b832
[1.11.1]: https://github.com/davidglt/smile_uvi/compare/eb9d3b4f555e48ca67a4d046437df5990b6997ea...099b6d9a754cc4d73155fe358789ef6f97d858ab
[1.10]: https://github.com/davidglt/smile_uvi/compare/4c08f6396bb5c56f08d5276605eeee8b5b5b4f36...eb9d3b4f555e48ca67a4d046437df5990b6997ea
