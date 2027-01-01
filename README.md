

<!-- Updated: 2027-01-01 -->
# SMILE UVI – Daily Sampler

A desktop GUI tool that downloads daily Ultra-Violet Imager (UVI) quick-look
PNG frames from the ESA SMILE mission archive, stacks them with the MAG
magnetometer daily plot, and produces a short MP4 video for quick visual
inspection.

**Version:** 2.1.2

## Features

- **Query** the ESA EMDs TAP service for UVI products on a given UTC day.
- **Filter** results by an optional filename prefix before slot selection.
- **Download** one representative PNG per time slot (configurable count),
  with automatic HTTP retry and PNG integrity validation (magic-byte check
  plus Pillow `verify()`).
- **Render** legend-free frames: the UVI image on top and the full-day MAG
  (magnetometer) quick-look directly below it, both at the **same width**,
  separated by a 5 px black gap. The only drawing on top of the MAG plot is
  the yellow vertical cursor (locked to the plot's x-axis and advancing in
  sync with the video) plus one tick per calibrated hour.
- **Create** an MP4 video from the rendered frames via OpenCV
  (`cv2.VideoWriter`, `mp4v` codec) — no external codec binary required.
- **Play** the resulting video in a built-in OpenCV-based player
  (`cv2.VideoCapture`) with **no captions of its own**: the UVI image and the
  MAG plot of each frame are shown in two separate canvases, with the seek
  bar and Stop/Play/±5 buttons between them, all inside one bordered box.
  One shared scale is applied to both canvases, so their proportions are
  kept, both stay fully visible, and the box never crops its content while
  adapting to the window size.
- **Visualize the orbit** in a 3D-style Earth panel above the right-hand
  controls. With ESA selected, the app downloads the predictive GSE OEM orbit
  file; with CNSA / NSSDC selected, it downloads that day's measured GSE CDF
  orbit file when available. The satellite advances with the video and leaves
  a bright trail along the orbit already travelled; the remaining orbit stays
  dimmed for context. The continents are oriented in the orbit's GSE frame
  using UTC and Astropy's Earth-fixed transformation, not an arbitrary daily
  spin. The extracted UVI oval is shown as an **illustrative polar band**, not
  a geolocated measurement. The display is not to scale. The MAG plot remains
  below the video on the left.
  The default observer looks towards the northern auroral region and frames
  the whole compressed orbit, keeping the Earth as large as the panel allows.
  **Follow satellite** rotates the observer around the polar region with the
  satellite; uncheck it to return to the stable view. Aurora highlights remain
  luminous even on the shaded side of the globe.
- **Display satellite telemetry** in three logical columns: left telemetry,
  central Earth/orbit scene and right telemetry. No telemetry footer reduces
  the scene's available height. Labels and values occupy separate lines in
  the side columns, with responsive font sizing and a central area reserved
  for the complete compressed orbit:
  UTC, approximate altitude, GSE X/Y/Z (km), agency and orbit type on the left;
  geocentric sub-satellite latitude/longitude, Earth-centre distance, image-oval
  eccentricity and measured GSE attitude X/Y/Z angles on the right.
  Checks between the image and note show or hide telemetry without resetting
  playback. **Download** also retrieves the selected agency's `MEAS-ATT` CDF.
  **GSE**, **ATT** and **Lat/Lon** each have one check for their complete group.
  Each group stays on a single side. Only UTC, altitude, sub-satellite
  latitude/longitude and image ellipse eccentricity are selected by default.
  **Earth-centre distance** is the satellite's distance to Earth's centre,
  not its altitude or its distance to the aurora.
- **Estimate a fixed camera**, experimentally, from several image ovals and
  measured quaternions. Only sufficiently consistent fits are used for
  emission-only ray projection; otherwise the illustrative polar band remains.
  The scrollable note documents the assumptions, method, fit status and missing
  calibrated data, with the missing requirements in bold.
  **Experimental projection (unvalidated)** is off by default; preparing a
  camera fit does not activate it.
- **Catalogue** all previously generated videos with bulk delete.
- **Choose the data source** from the top bar: the **ESA TAP server** on the
  left and the **CNSA / NSSDC archive** (`https://smile.nssdc.ac.cn`, the
  Chinese SMILE mirror publishing the same quick-look products) on the
  right, separated by a vertical rule. Each side has its own traffic light,
  clickable URL, **Check** button, and a **Manual** / **Every 60 s**
  auto-check dropdown; the radio button on each side selects the archive
  used for queries and downloads.
- **About** dialog summarizing archive sources, synchronized UVI/MAG videos,
  orbit and telemetry features, and scientific limitations, alongside version,
  author, license, and a button to open the LICENSE file.
- **Help** dialog with the basic usage steps and the full scientific note
  (limitations, assumptions, calculations). The note no longer occupies the
  right panel, leaving the Earth and the orbit the space they need.
- **Quick-look caption** read, at Download time, from the three orange
  lines printed on each UVI frame: observation UTC, mode token, exposure,
  image size, `Max Counts` and the spacecraft position in J2000. The
  reading is cached in `caption.json` inside the day folder and summarised
  into `frame_meta.json`, so playback and videos reuse it without re-running
  OCR. **Exp** and **Max Counts** of the current frame are shown and move
  the aurora display window; a traffic-light bulb in the orbit panel
  reports whether the printed position agrees with the orbit products.
  Issue #33.
- **MAG printed text** read once per 24 h plot at Download time with the
  same OCR as the caption: the printed coverage window, the hour labels
  with their x positions, the `(nT)` units and the y-axis value labels, each
  with its OCR confidence. The printed window is compared with the window
  the app assumes (for an NSSDC product 24 h for `24H`, otherwise 2 h) and
  with the window written in two-hour file names; a mismatch is reported
  in the status line and never changes what is downloaded or plotted. The
  hour labels are cross-checked against the gridline calibration and the
  y labels are grouped by panel; both are only reported. Issue #34.

## Requirements

| Dependency | Version |
|---|---|
| Python | ≥ 3.9 |
| requests | ≥ 2.28 |
| Pillow | ≥ 10.1 |
| opencv-python | ≥ 4.5 |
| cdflib | ≥ 1.2 |
| astropy | ≥ 5.3 |
| scipy | ≥ 1.10 |
| rapidocr-onnxruntime | == 1.2.3 |

`rapidocr-onnxruntime` reads the text printed on the quick-look images.
Its installed footprint is about 285 MB and onnxruntime alone accounts for
roughly 55 MB; the recognition models ship inside the wheel, so the OCR
runs fully offline and downloads no model at run time.

Version 2.1.2 pins `rapidocr-onnxruntime==1.2.3` in `requirements.txt`: later
releases declare `Requires-Python <3.13`, so `pip` does not offer them on
Python 3.14. The OCR confidences documented here were measured with 1.2.3.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/davidglt/smile_uvi.git
cd smile_uvi
```

### 2. Create and activate a virtual environment

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell or CMD)**

```bat
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Usage

```bash
python smile_uvi.py
```

1. Set the **Date**, **Number of frames**, **Video FPS**, and optional
   **Filename prefix** in the right-hand panel.
2. Click **Download** to query the selected archive, fetch the UVI and MAG
   images, and automatically retrieve that archive's orbit and measured-attitude
   files when available. Frames, telemetry and the experimental camera estimate
   are prepared together.
3. Click **Create Video** to encode the frames into an MP4; the layout file
   is copied next to it as `<video>.json`.
4. **Refresh** rescans the catalog and **Delete** removes the checked
   videos; all four buttons sit on one row.
5. The video loads automatically into the player on the left: UVI image on
   top, seek bar and Stop/Play/±5 buttons in the middle, MAG plot below — all
   inside a bordered box that rescales both images when the window changes.
   The orbit view appears above the controls on the right and follows playback,
   seeking, and frame skips.
6. The **Video Catalog** lists all previously generated MP4s.
   Check boxes and click **Delete** to remove them.

Manual check of the catalog checkbox: select a row in the **Video Catalog** so
its video loads in the player, then click the empty box at the start of a
different row. The box toggles, the previously selected row stays selected and
highlighted with no flicker, and the player keeps playing the video it already
loaded. Clicking any other column of a row still loads that row's video.

Videos created before orbit support have no orbit metadata. Run **Download**
and **Create Video** again for that day to add its orbit track.
Regenerate older videos to record each selected UVI product's observation UTC.
Run **Download** and **Create Video** again to add measured attitude and attempt
the multi-frame camera fit. Existing videos without these data retain the polar
approximation. Missing orbit/attitude coverage is shown as unavailable, never as
the last measured value.
The orbit view takes its frame reference from those stored timestamps, so it
keeps working even when the player reports a different number of frames for the
video.
Without those timestamps, the player estimates the time from sampling-slot
centres. Astropy uses its bundled IERS tables without automatic downloads;
Earth-orientation precision depends on their coverage.

NSSDC measured-orbit files can contain only part of a UTC day. In that case,
the globe stops showing a current satellite
position outside that interval instead of holding the last position.

All data is stored under a local `data/` directory:

```
data/
└── YYYYMMDD/
    ├── originals/          # downloaded PNGs
    ├── orbit/              # cached ESA OEM or NSSDC measured-orbit CDF
    ├── attitude/           # cached ESA or NSSDC MEAS-ATT CDF
    ├── frames_Nsamples/    # frames + frame_meta.json + orbit.json + attitude.json
    ├── manifest_Nsamples.csv
    └── smile_uvi_YYYYMMDD_Nsamples_Ffps.mp4
```

The manifest `manifest_Nsamples.csv` is written atomically after each download
run, whether or not attitude data is available. It contains one row per
requested slot, with `slot`, UTC slot boundaries, observation time and
estimation flag, frame/UVI filenames, UVI begin/end times, UVI item version
and source agency. Deleting a video in the catalog removes its MP4, sidecar
JSON and frames folder, but not the manifest: that CSV is shared by every
video of the same day and sample count.

The MAG axis-calibration cache holds at most 50 entries by default. Set
`SMILE_UVI_AXIS_CACHE_SIZE` to a non-negative integer to change that limit,
with `0` disabling the cache; an invalid value falls back to 50 and reports a
warning on stderr.

The printed-text reading of each MAG plot is cached per file (path and
modification time) and holds at most 20 readings by default. Set
`SMILE_UVI_MAG_READ_CACHE_SIZE` to a non-negative integer to change that
limit, with `0` disabling the cache; an invalid value falls back to 20 and
reports a warning on stderr.

Orbit files are fetched from the [ESA SMILE auxiliary orbit archive](https://www.cosmos.esa.int/en/web/smile/orbit-attitude-and-auxiliary-files).
Continent outlines use [Natural Earth 1:110m land data](https://github.com/martynafford/natural-earth-geojson), released under CC0.
The visualization compresses orbital distances for legibility and does not
provide calibrated geolocation of the UVI quick-look image; it is intended as a
visual context panel, not a scientific visualization.

Only local-contrast emission from the detected oval is mapped: the quick-look's
deep-space background, planet limb and captions are not
copied onto the Earth. Its approximate latitude (~70 degrees north), longitude
registration and cyan display colour must not be interpreted as measurements.
When no oval can be resolved, the view reports that instead of drawing one.
An image-space disk circle and an interior/space brightness step identify
recognizable Earth-limb arcs and their connected bright continuation. They
are suppressed only where
it is clearly separated from the fitted auroral ellipse. Nearby or overlapping
segments and uncertain disk fits are preserved to avoid losing information.
This is a conservative heuristic, not a calibrated emission/reflection separation.

The experimental camera fit assumes a rigid camera at the satellite position,
a spherical Earth of radius 6371 km, a circular oval centred on the geographic
north pole at 70 degrees N and 110 km emission altitude, and pinhole optics with
square pixels and no distortion. At least six usable frames (up to 24 sampled
across the video) constrain one mounting rotation, focal length and optical
centre using orbit positions, observation UTC, measured `Quaternion_GSE` and
fitted image ellipses. Both quaternion rotation directions are tried because the
convention is not independently verified. Accepted fits intersect emission-only
pixel rays with the assumed shell; these footprints remain approximate.

Fits must converge, have positive depth and sufficiently independent geometry,
and satisfy median residual ≤5 px and 90th-percentile residual ≤12 px in
512-pixel normalized images. These checks measure consistency with the model,
**not geographic accuracy**. Incompatible ovals, ambiguous geometry or missing
data preserve the polar approximation and report the reason. Do not interpret
an accepted fit as camera calibration or validation of a circular physical oval.

**Image ellipse eccentricity** is the current image ellipse's dimensionless eccentricity,
`sqrt(1 - (b/a)^2)` for semiaxes `a >= b`: zero is circular, values near one
are elongated. It is not the physical aurora's eccentricity or a unique
measurement of camera inclination. Attitude labels remain measured GSE X/Y/Z,
not UVI roll/pitch/yaw. Latitude is geocentric on the displayed spherical Earth;
altitude is Earth-centre distance minus 6371 km, not a precise WGS84 height.

Accurate aurora geolocation additionally requires UVI's pixel-to-ray
calibration (including distortion and quick-look resizing/cropping), the
camera-to-spacecraft alignment, a verified attitude rotation convention and
an emission-height model. A public ESA `MEAS-ATT` file was verified to contain
`Quaternion_GSE` with `qx, qy, qz, qw` labels, but that alone is insufficient.
The [ESA archive guide](https://www.cosmos.esa.int/web/smile/archive-tutorial-and-programmatic-access)
documents the one-year proprietary period for science data and cautions against
scientific use of quick-look plots. No usable UVI calibration coefficients or
camera alignment were found during this investigation; calibrated geographic
registration remains unavailable. The persistent note below the globe lists
these requirements in bold, explains the assumptions and use of available data,
and identifies the current aurora as approximate.
The illustrative detector accepts flattened and partial ovals viewed obliquely,
and checks ellipse-fit quality to reject noise. It uses only the current frame's
visible signal; it does not retain an older aurora or fill in unseen arcs.

For scientific terminology, interpolation details, assumptions, rejection
criteria, reproducibility and the remaining validation requirements, read
[Scientific status and reproducibility](docs/scientific-method.md).
This visualization is not a scientifically validated geolocation or radiometry
pipeline. Experimental projection requires explicit opt-in.

## MAG (magnetometer) band

When frames are rendered, the app also queries MAG products overlapping the
selected day (ESA TAP quick-look view `smile.v_ql_data_file_latest`, or the
NSSDC quick-look API when the CNSA source is selected). Only **one MAG image
is downloaded per day**: the full-day quick-look, i.e. the product with the
widest coverage window (e.g. `SMILE_MAG_QL_24H_YYYYMMDD_V01.png`), chosen by
`pick_mag_daily_product()`. Products covering an equal span are ordered
deterministically: highest `item_version`, then latest `begin_time`, then
filename.

The frame layout is computed by `plan_layout()` from the **real aspect ratios**
of the downloaded images (UVI quick-look is 512×512, the MAG 24 h plot is
4000×2000). It picks one width and derives both heights from the aspect
ratios, so the UVI image and the MAG plot are drawn **exactly the same width**
and neither is stretched or cropped. There are no caption bands any more: the
frame is `width × (uvi_height + FRAME_GAP + mag_height)` with `FRAME_GAP = 5`,
i.e. 1596×2399 for that pair, with a 5 px black separator between the two
images and nothing else.

A **yellow vertical cursor** advances across the graph as the video plays. It
is locked to the plot's own time axis, not to the PNG edges:
`gridline_columns()` finds the light-grey vertical gridlines inside the first
panel, and `axis_calibration()` turns them into the pixel↔time mapping — on
the NSSDC 24 h plot it finds 9 gridlines at columns 500, 888, 1275, 1663,
2050, 2438, 2825, 3213, 3600, i.e. 8 intervals of 387.5 px on average (388 and
387 px alternately) = **3 h each**, 24 h in total, matching the printed hour
labels 00:00 … 00:00. A small yellow
tick is drawn at every calibrated gridline so the axis can be checked against
the printed labels; if the gridlines cannot be detected it falls back to the
panel spines or the image edges. `mag_cursor_fraction()` maps the middle of
each UVI slot onto that axis, so the cursor lands on the hour it represents.

The printed text is a check, never a calibration: the gridline mapping above
is what the cursor uses. On the local 24 h fixture of 2026-12-01
(`SMILE_MAG_QL_24H_20261201_V02.png`) OCR reads 26 lines. The printed window
`2026-12-01 00:00:00-2026-12-02 00:00:00 UTC` (confidence 0.94) equals the
assumed one. The 9 hour labels (0.67 to 0.83) match the 9 gridlines: both
spacings average 387.5 px, the largest gap difference is 2.0 px against a
10 px tolerance, and the labels step 3 h per tick. The 11 y-axis labels
(0.69 to 0.82) fall into 4 panels found from the spines, with 3, 2, 4 and 2
labels, but only 3 `(nT)` units (0.72 to 0.80) are read, so the unit count is
not used to infer the panels and the record notes that panel 1 has no unit.
This is one plot of one day, present only where the data folder holds it.

There are no captions in the frames or in the player: each image carries its
own header (the UVI PNG its observation time and SC position, the MAG plot its
coverage window). The download writes the frame geometry to
`frames_NNsamples/frame_meta.json` — width, `uvi_height`, `split`
(`uvi_height + FRAME_GAP`), `mag_height`, `height` — and `create_video()`
copies it next to the MP4 as `<video>.json`, which is what lets the player cut
each decoded frame exactly between the two images (`_load_frame_split()`). A
video without that file falls back to splitting the frame in half. A MAG query
or image failure never blocks rendering: the frame shows "No MAG data" or
"MAG image unavailable".

`_show_frame()` fits the whole frame into the bordered `stage` box: it takes
the box width and its height minus the controls, computes one scale factor
`min(box_w / frame_w, box_h / frame_h)`, and resizes both halves with it. The
canvases are then sized to those scaled dimensions, so the two images keep
their proportions relative to each other and the pair is always fully visible
inside the box — resizing or dragging the window divider just makes them
bigger or smaller.

## Data sources and status lights

The top bar shows two archives side by side, separated by a vertical rule.
Each one has a radio button (picks the archive used for queries and
downloads), a traffic light, its URL as a clickable link, a **Check**
button, and a mode dropdown:

| Side | Archive | Probed endpoint |
|---|---|---|
| Left | ESA TAP server (`https://emds.esac.esa.int/service/tap`) | `/tap/capabilities`, `/tap/tables`, and a 1-row `/tap/sync` query |
| Right | CNSA / NSSDC SMILE archive (`https://smile.nssdc.ac.cn`) | `POST /product/smile/quicklook/image/list.htm` with `instrument=UVI` and `limit=1` |

| Bulb | Meaning |
|---|---|
| Green | Service answers (NSSDC requires JSON `success: true` and reports the UVI product count) |
| Red — DOWN | Network error, HTTP 5xx, invalid JSON or an NSSDC API error; the detail identifies the failure |
| Red — ROUTES CHANGED | The host replies but the endpoints return 404/405/410, i.e. the query paths moved |
| Amber | A probe is in progress |

Both probes run 300 ms after start-up, and again whenever a download or
query fails. **Check** runs an immediate probe for that archive; the
dropdown on its right picks how often it repeats:

| Mode | Behaviour |
|---|---|
| Manual (default) | No automatic repeats — only start-up, a failed query, or the **Check** button |
| Every 60 s | Automatic probe each 60 s (`MODE_INTERVALS_MS`) |

The probes use their own 15 s timeout and no retry policy, so a down
server is reported quickly instead of waiting for the download session's
retries.

### NSSDC quick-look API

With **CNSA / NSSDC archive** selected, products come from
`POST /product/smile/quicklook/image/list.htm` (form fields `instrument`,
`start_time`, `end_time`, `start`, `limit`, `order`, `type`), paginated by
`NSSDC_PAGE_LIMIT`. The records (`file_name`, `file_path`, `data_time`,
`file_version`, `quick_type`) are normalised to the TAP field names, and
the PNGs are fetched directly from `https://smile.nssdc.ac.cn/quicklook/<file_path>`.
For MAG quick-look files, which only carry a start time, the coverage end
is synthesised from `quick_type` (2 h for `02H`, 24 h for `24H`).

## Architecture

| Module | Role |
|---|---|
| `smile_uvi.py` | GUI (tkinter), HTTP session, query, download, render, video, player |
| `smile_sampling.py` | Timestamp parsing and per-slot sample selection |
| `smile_orbit.py` | Orbit track, globe scene rendering and the orbit sidecar format |
| `smile_camera.py` | Illustrative detector: aurora ellipse fit and camera alignment estimate |

Video encoding and playback are handled entirely by **OpenCV**; no external
codec binary (e.g. ffmpeg) is required at runtime. Tests live in
`test_smile_uvi.py`, `test_smile_sampling.py`, `tests/test_smile_orbit.py`
and `tests/test_worker_args.py`.

## Documentation

- [Changelog](CHANGELOG.md) - version history in Keep a Changelog format.
- [Scientific status and reproducibility](docs/scientific-method.md) -
  terminology, assumptions, rejection criteria and what still needs validation.
- [Contributing guide](CONTRIBUTING.md) - setup, test commands, branches,
  commit types, the pull request checklist and the release process.

## License

This project is licensed under the GNU General Public License v3.0 or
later - see the [LICENSE](LICENSE) file for details.
