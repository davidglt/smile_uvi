<!-- Updated: 2027-01-01 -->
# Scientific status and reproducibility

## Scope

This application provides orbital context and exploratory visualization of
SMILE UVI quick-look images. It is **not a validated auroral geolocation,
radiometric analysis or camera-calibration pipeline**.

Experimental camera projection is **off by default** and requires explicit
activation. A fitted camera is an inferred hypothesis, not an instrument
calibration. A visually convincing result or low fitting residual does not
establish geographic accuracy.

## Measurements, derived quantities and hypotheses

| Quantity | Origin and interpretation |
| --- | --- |
| ESA orbit | Predictive Earth-centred GSE OEM positions, in km. |
| NSSDC orbit | `MEAS-ORBIT` CDF `POSITION_GSE`; displayed positions are interpolated from retained samples, not necessarily direct measurements at the image time. |
| UTC | Catalogue UVI product `begin_time`, not a verified exposure midpoint. Missing-image slots use estimated slot centres, marked `~`; older metadata may not contain per-frame estimation flags. |
| ATT X/Y/Z | `MEAS-ATT` `ATTITUDE_GSE` components, in degrees. The Euler sequence and optical interpretation are not independently verified; do not call them UVI roll/pitch/yaw. |
| Quaternions | `Quaternion_GSE`, with verified `qx,qy,qz,qw` labels and GSE metadata; the direction of the frame rotation is not independently verified. |
| Earth-centre distance | Euclidean distance from the satellite position to the Earth's centre (previously labelled Range). |
| Altitude | Range minus 6371 km, using a sphere; not WGS84 ellipsoidal height. |
| Sub-satellite latitude | Geocentric latitude of the satellite's Earth-fixed radial direction; not an aurora coordinate. |
| Sub-satellite longitude | Earth-fixed longitude, east-positive, in the interval -180 to +180 degrees. |
| Image ellipse eccentricity | A descriptor of an ellipse fitted to processed quick-look contrast, not the physical auroral oval's eccentricity or a unique camera inclination. |
| Aurora footprint | Illustrative polar registration, or an explicitly unvalidated experimental ray projection using the assumptions below. |

Displayed decimal places are formatting choices, **not uncertainty estimates**.
Neither instrument uncertainties nor confidence intervals are currently supplied.

## Time, interpolation and terrestrial orientation

Time tags are interpreted as UTC. Position interpolation is piecewise linear;
both predictive and measured retained-sample coverage and recorded invalid-sample
gaps are respected. OEM samples at the next midnight are retained to bracket the
day's last frames; a position is unavailable rather than frozen if no retained
samples bracket its timestamp.
Measured attitude angles are interpolated component-wise along the shorter
angular path. This is not a full attitude interpolation or a verified Euler
conversion. Camera projection instead uses shortest-path quaternion SLERP.
No measured attitude is extrapolated beyond its coverage or across recorded
invalid-sample gaps.

The GSE basis is constructed in GCRS using the solar direction and ecliptic
north of date, then transformed to ITRS using Astropy at the frame UTC.
Astropy's bundled IERS tables are used with automatic downloads disabled.
Earth-orientation accuracy therefore depends on table coverage; retain and
investigate any warnings. This implementation has not been independently
validated against an agency reference transformation.

The globe uses a sphere and compressed orbital distances for readability.
The observer is an artificial polar-view camera, **not the UVI instrument**.

## Image processing and eccentricity

Images are uniformly resized and padded onto a 512 by 512 canvas, preserving
aspect ratio. Anisotropic resizing would change the fitted eccentricity.
Processing includes grayscale conversion, a five-pixel median filter and
local contrast obtained from Gaussian smoothing at sigma 1.5 and 12 pixels.
Thresholds of 5 and 3, morphological closing and ellipse-fit residual checks
select an oval candidate. Rows from 440 onwards are excluded to reduce caption
contamination; this is a heuristic, not a calibrated image-geometry mask.

For fitted semiaxes `a >= b > 0`, image ellipse eccentricity is
`e = sqrt(1 - (b/a)^2)`. A circle has `e = 0`; elongated ellipses approach one.
Projection, genuine auroral shape, missing arcs, contrast processing and fitting
bias can all affect this value. Its uncertainty and detection bias are not yet
quantified. A missing detection is reported, not replaced with an older oval.

The apparent Earth limb is detected separately using image-space circle
candidates and robust radial fitting. A candidate needs enough visible boundary,
a brighter disk interior than space and small circle residuals. Only a narrow
12-pixel boundary band seeds connected bright arcs (contrast >5, 3-pixel
morphological closing, components of at least 80 pixels). The band and connected
arcs are masked only where an ellipse-scaled separation proxy exceeds 20 pixels
in the normalized image. This proxy uses the smaller
semiaxis, conservatively underestimating separation along the major axis.
Close/overlapping segments, unsupported disk fits and outer arcs without a
disk/space brightness step remain untouched. These are engineering thresholds,
not calibrated classifications: a true auroral arc coincident with the limb
cannot be distinguished photometrically by this method.

Circle candidates use a 256-pixel downsampled image and radii corresponding to
140-420 pixels at full normalized resolution. Radial gradients are sampled over
720 directions in a +/-32-pixel neighbourhood; at least 100 points within
12 pixels of the initial circle are required. Robust fitting uses `soft_l1`
loss with scale 2. One outlier-refit is allowed only if at least 100 points and
70% of the original points agree within 5 pixels. Median and 90th-percentile
circle residuals must be at most 2.5 and 5 pixels. At least 180 directions must
be visible; a positive interior/space difference greater than 5 grayscale
levels must support at least 100 directions and 40% of those visible.

Only detected local-contrast emission is shown. Display colour and intensity
are illustrative, not radiometrically calibrated auroral brightness.

## Quick-look caption as an independent check

The quick-look PNGs print an observation UTC, an exposure, an image size,
a `Max Counts` peak and the spacecraft position in J2000. The app reads
this caption with OCR at Download time and caches it per day in
`caption.json`. The printed J2000 triple is an independent source: on the
twenty frames of 2026-12-01 it equals the NSSDC `MEAS-ORBIT` CDF
`POSITION_J2000` within 0.1 km in 20/20 frames, and the sub-satellite
point derived from the printed columns agrees with the app's GSE-to-ITRS
chain within 0.002 to 0.0205 degrees (mean 0.0144 degrees, 29 samples).
The bulb reports agreement between two independent products, sampled at
the UTC the caption itself prints; the video-layout estimate is only
the fallback for unparseable captions, because it can be tens of
minutes away from the real frame time and a fast-moving spacecraft
turns that offset into a false disagreement.  The bulb is not an
accuracy certification of either product. The printed exposure moves the
aurora display window; that is display scaling, not radiometry.

## MAG printed text as a check

The MAG quick-look prints its coverage window, its hour labels, the `(nT)`
units of the panels and the y-axis values. The app reads them with the same
OCR engine as the UVI caption, once per plot, and uses them only to check
assumptions. No plotted number, calibration or download changes because of
them, and the values are not rescaled or converted from nT.

- Coverage window: the printed window is compared with the window assumed
  from `quick_type` (24 h for `24H`, otherwise 2 h) and, for two-hour
  products, with the window in the file name, within 60 s. On the fixture
  of 2026-12-01 the printed window is identical to the assumed one.
- Hour labels: their count, their spacing and the hours they step are
  compared with the gridline calibration. On the fixture 9 labels match 9
  gridlines, both spacings average 387.5 px, the largest gap difference is
  2.0 px (tolerance 10 px) and the step is 3 h. The gridlines stay the
  calibration.
- Y labels: they are grouped by the panels found from the horizontal
  spines. The fixture has 4 panels with 3, 2, 4 and 2 labels and only 3
  `(nT)` units, so the panel count is not taken from the units and the
  record keeps the ambiguity.

Limits: the measurements are one plot of one day. The OCR confidences are
0.94 for the window, 0.67 to 0.83 for the hour labels, 0.72 to 0.80 for the
units and 0.69 to 0.82 for the y labels, so a mismatch may be an OCR error
rather than a product error and is a prompt to inspect the plot, not a
verdict. They were measured with `rapidocr-onnxruntime` 1.2.3; release 1.4.4
did not detect the units.

## Experimental fixed-camera model

The model assumes:

- a rigid camera at the satellite position, with one constant mounting rotation;
- a spherical Earth of radius 6371 km;
- a circular oval centred on the geographic north pole, at 70 degrees N;
- an emission shell 110 km above the sphere;
- pinhole optics, square pixels, a constant focal length and optical centre;
- negligible optical distortion and no independent camera motion.

These are **hypotheses**, not established UVI geometry. In particular, a real
auroral oval need not be circular, fixed in geographic coordinates or at a
single altitude.

Up to 24 frames sampled across a video are considered. At least six with valid
orbit, quaternion and ellipse data are required. The assumed three-dimensional
circle is transformed into GSE at each frame UTC. A common mounting rotation,
focal length and principal point are fitted jointly to the observed ellipses.
Both quaternion rotation directions and four initial camera roll guesses are
tried; choosing a better fit does not verify the agency's rotation convention.

For projected points, let `rho` be radius in the observed ellipse's normalized
coordinates. The residual is `min(a,b) * (rho - 1)`: an ellipse-scaled radial
proxy expressed in normalized-image pixels, **not exact Euclidean pixel
reprojection error**. SciPy least squares uses `soft_l1` loss with scale 3.
Focal bounds are 100 to 20000 pixels, principal-point bounds -128 to 640 pixels,
and solver termination is limited to 180 evaluations per initialization.

Acceptance requires convergence, positive camera depth, median absolute proxy
residual at most 5 pixels, 90th percentile at most 12 pixels, a focal estimate
away from its bounds and a scaled-Jacobian singular-value ratio at least 1e-6.
These are engineering rejection heuristics, **not statistically calibrated
accuracy criteria**. A local conditioning check does not prove global uniqueness.

Accepted candidates intersect emission-only pixel rays with the assumed shell.
Only forward intersections at latitudes of at least 50 degrees N are retained.
The shell coordinates are displayed on the spherical surface. Missing data or
rejected fits preserve the illustrative polar band and report the reason.
Preparing a candidate during Download does not enable its projection.

## Evidence and requirements before scientific use

Tests cover synthetic recovery of a known fixed mounting and focal length,
ray/shell intersections, rejection of insufficient or locally ambiguous data,
angle wrapping, coverage, aspect-ratio preservation and explicit projection
opt-in. They establish implementation consistency, not validation with SMILE
instrument truth. The tested real 2026-12-18 image sequence did not satisfy the
fixed-camera/circular-oval consistency gate; its projection was rejected.

Before claiming calibrated geolocation or geographic accuracy, obtain:

1. UVI pixel-to-ray calibration and distortion coefficients.
2. Exact quick-look resizing, cropping, projection and exposure-time geometry.
3. Calibrated camera-to-spacecraft alignment and verified attitude conventions.
4. A justified emission-height model and uncertainty propagation.
5. Independent reference data and quantitative geolocation validation.

For a paper, retain original PNG/OEM/CDF files, catalogue records, UTC metadata,
fit observations and rejected-fit reasons. Video JSON metadata retains the
orbit, measured attitude and accepted fit's frame indices, timestamps and
normalized ellipses. Record the Git commit, any uncommitted changes, Python and
dependency versions, IERS data version, selected agency and all processing
settings. Current minimum dependency requirements are not an environment lock.
Do not report the three-dimensional display as a measurement product.

## Source and access references

- [ESA auxiliary orbit and attitude files](https://www.cosmos.esa.int/web/smile/orbit-attitude-and-auxiliary-files)
- [ESA archive tutorial and programmatic access](https://www.cosmos.esa.int/web/smile/archive-tutorial-and-programmatic-access)
- [NSSDC SMILE archive](https://smile.nssdc.ac.cn)
- [NSSDC data policy](https://smile.nssdc.ac.cn/policy)

Respect archive access policies. Quick-look availability does not establish
calibration, scientific suitability or unrestricted access to science data.
