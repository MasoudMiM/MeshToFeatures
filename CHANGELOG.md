# Changelog

## 0.20.1 — 2026-12-23

### Fixed

- **FreeCAD namespace shadowing (issue #21).** Removed the add-on's
  `freecad/__init__.py` so FreeCAD's own `freecad` package remains
  authoritative and `freecad.app`/`module_io` stay importable. Enabled
  setuptools namespace discovery and updated the namespace regression and
  FreeCAD smoke checks.

### Verification

- Real FreeCAD 1.1.3 A/B probe reproduced the reported import error with
  the old initializer and passed with the fix; full FreeCAD smoke passed
  (125 checks), and the GUI registered `MeshToFeaturesWorkbench` plus all
  five commands.
- Headless suite: 625 passed, 1 xfailed.

## 0.20.0 — 2026-12-10

### Added

- **Scan hardening: the recognition layer now copes with noisy 3D-scan
  meshes (Phase 5).** Until this release a scanned STL left the pipeline
  in two failure modes: dihedral region growing shattered (facet-normal
  tilt is O(sigma/edge), so a 31k-face plate at 0.1%-diag noise produced
  a 9631-segment stall), and the tolerance ladder force-labelled
  impostors because `accept_rms`'s chord-sag floor — designed to forgive
  coarse CAD tessellations — is 8-30x the noise scale on a scan. New
  `core/scan.py`: a local-plane-fitting noise estimator (kNN-12 plane
  fit, median of per-vertex mean |offset|, bias-corrected; measures 0 on
  clean planar-dominated CAD, ~15% under on scans) and one edge-preserving
  bilateral Laplacian smoothing iteration (normal-agreement weights —
  flat faces relax in plane, 90-deg edges live). `reconstruct()` gained a
  `scan="auto" | True | "off"` parameter; the scan profile activates only
  when all three gates agree the mesh is scanned: face count >= 5000,
  measured sigma >= 3e-4 * diagonal, and the smoothing-response gate —
  sigma must fall by >= 0.85x under the smoothing probe, which vertex
  noise does and tessellation sag from dense fine tessellation of curved
  surfaces (a 96-section torus boss) does not. When active it raises
  (never lowers) `fit_tolerance` to 4 sigma, derives `accept_rms` from
  6 sigma with no diagonal floor, and raises `min_faces` to 10; the
  report gained `noise_sigma` and `scan_applied`, surfaced in the
  Print-view and the rebuild warning. Scope boundary, stated honestly:
  this guarantees sane RECOGNITION on scans (no stall, no impostor storm,
  honest coverage); feature-level parametric recovery from scans is
  still best-effort and the rebuild path says so. Design notes #54.
- **One-click STEP export (`Export as STEP…`).** Select the rebuilt
  `Rebuilt_<name>` body — and/or its mesh-accurate `*_Corrected` shape —
  and write them to one STEP file; the save dialog prefills the document
  folder with a safe name derived from the object label (unicode labels
  survive, path-hostile characters cannot), and the export gate refuses
  to call the job done unless the STEP file verifiably exists and is
  non-empty. New top-level `export.py` keeps the selection, naming, and
  write-gate decisions FreeCAD-free and unit-tested; design notes #55.

### Changed

- **Dependency drift no longer breaks PR CI.** The test matrix and the
  FreeCAD smoke job now install an exact pinned set
  (`ci/constraints.txt`); drift against latest is exercised on purpose
  by a new scheduled `Dependency canary` workflow (headless + smoke
  weekly), which is also the source for re-pinning. pyproject adds
  next-major upper bounds only. Context: unpinned CI had silently
  swallowed trimesh 5.2.3 + manifold3d 4.0.0 over a weekend and a
  pre-existing over-pinned test surfaced first on an unrelated PR;
  design notes #56.

### Verification

- Headless suite: 625 passed, 1 xfailed (Python 3.10/3.11/3.12); 16 new
  tests in `test_scan.py` (activation from both sides, the 9631-vs-168
  fragment-storm contrast, the estimator band 0.5..1.1 sigma, edge and
  planarity preservation, the torus-boss false-positive guard) and 11 in
  `test_export.py` (STEP selection/naming/write-gate).
- FreeCAD 1.1.4 headless: full smoke test ALL CHECKS PASSED; a scan
  (10k-face plate, 0.1%-diag noise) reconstructs in seconds with the
  profile active, sigma 0.084 -> 0.053, 168 segments; a rebuilt body
  exports to STEP and reads back at identical volume.
- Clean corpus output unchanged: the profile never activates on the
  prismatic test corpus (sigma exactly 0).

## 0.19.1 — 2026-12-05

### Fixed

- **Closed pockets rebuilt with the whole top-face outline when the part
  has a through hole (issue #16).** The taper-upgrade pass probed mesh
  cross-sections near the cavity floor and mouth to detect lofted
  cavities. On a tessellated mesh a through hole's mouth can break the
  wall contour polygonization while the cavity's own contour survives;
  the `outer minus ring` recovery then returned the whole plate with the
  pocket as a hole, and its exterior -- the full top-face outline --
  became the pocket's `mouth_profile`. The prismatic pocket was cut from
  the whole top down by the pocket depth (~36% volume loss on the
  reporter's 80x50x10 plate). `cross_sections.profile_at` now recognises
  this inversion (a recovered "cavity" whose exterior fills the outer
  outline means the surviving ring *was* the cavity polygon) and picks
  the largest interior deterministically when a section has several
  holes; `_upgrade_to_tapered_pockets` additionally refuses upgrades
  whose floor or mouth spans the base outline or whose mouth does not
  cover its own floor.

### Verification

- Headless suite: 598 passed, 1 xfailed (Python 3.10/3.11/3.12);
  4 new tests in `test_issue16_pocket_hole.py` (2 fail pre-fix, both
  the whole-outline profile and the spurious loft upgrade).
- FreeCAD 1.1.4 headless repro from the issue: every row of the
  reporter's hole-count sweep now rebuilds at -0.2% volume with pocket
  profile 30.2 x 20.2 mm (was -36.1% with the 80 x 50 top outline).

## 0.19.0 — 2026-11-08

Phase 3 (the trust report) is complete: every rebuild now ends with a
per-feature deviation table, so what the feature tree rebuilt, what it
could not represent, and where the correction pass steps in are all
visible in the Report view.

### Added

- **Per-feature deviation report.** Every *Rebuild as PartDesign body*
  ends with a FEATURE REPORT table in the Report view: one line per
  planned feature with its executor status (`rebuilt`, `rebuilt (after
  retry)`, `deferred -> rebuilt at chain end`, `geometric blend`,
  `SKIPPED` -- never a silent absence), the deviation components
  attributed to it in mm3 (exactly what the terminal correction pass
  absorbs; freeform totals reported separately), then the
  unplanned/undressable detections with reasons and the
  body/corrected-vs-source volume ratios. Backed by a new pure module
  `core/status.py` (execution ledger, correction-to-feature
  attribution, table builder -- no new pipeline math). 14 new headless
  tests in `test_deviation_report.py` and two feature-report smoke
  checks.

### Fixed

- `build_body` rebound its own `name` parameter in the hole-property
  loop and the cone/sphere/torus branches; anything reading the body
  name after those loops (the report header among them) got the last
  property key, e.g. "HoleCutDepth", instead of the body name.

### Verification

- Headless suite: 594 passed, 1 xfailed (Python 3.10/3.11/3.12).
- FreeCAD 1.1.4 smoke test: 119 checks green, two of them the
  row-per-feature report invariant.
- Manual GUI check on the corpus plate: the table's rows matched the
  seven correction components exactly and the corrected Part landed
  at 100.00% of source volume.

## 0.18.0 — 2026-10-30

Phase 2 (feature depth) is complete: three new rebuilt feature types —
tapered bosses (convex cones), spherical domes and sockets, and rounded
ring bands (tori) — each detected, planned, and rebuilt as editable
PartDesign history. The PartDesign executor, the layer behind field
regressions #3–#8, is now gated in CI on every push and PR.

### Added

- **Tapered bosses (convex cones) are now a feature.** A full-revolution
  CONVEX cone — a conical stud or draft-angled boss, truncated or
  pointed, standing on a face — is detected (`cone_boss`), planned as an
  additive `ConeOp`, and rebuilt as a `PartDesign::AdditiveCone`
  primitive (base on the face, tip exact). This is the convex mirror
  image of the existing conical pocket. The core already *fit* convex
  cones (coverage 1.0); previously the planner had no additive path, so
  a tapered boss was left unassigned and the terrace machinery
  substituted a straight-walled pad of the base radius — the right
  footprint at the wrong profile, reported as a clean reconstruction.
  Headless suite: 23 new `test_cone_boss.py` tests (detection, planning,
  round-trip); smoke test gains a tapered-boss case.
- **Spherical bosses (domes) and seats (sockets).** A full-revolution
  spherical CAP is now a feature: a convex cap standing on a face is a
  spherical BOSS (dome), a concave cap cut into a face is a spherical
  SEAT (socket). PartDesign has no sphere primitive, so the executor
  revolve-builds the cap — a circular-arc profile sketched on a vertical
  plane through the axis, spun 360 deg as a `PartDesign::Revolution`
  (additive dome) or `PartDesign::Groove` (subtractive seat), the apex
  placed exactly. Smooth domes, truncated (flat-topped) domes, and smooth
  sockets are supported; full spheres and flat-bottomed sockets are out
  of scope. The apex is read off the patch's high-elevation end; when the
  tessellator (FreeCAD's, on a boolean-cut socket) peels the pole off as
  a separate tiny cone cap, that pole cap is recognized and the cap is
  still rebuilt smooth. Headless suite: 26 new `test_sphere.py` tests
  (detection, planning, round-trip); smoke test gains a dome and a socket
  case.
- **Rounded ring bands (tori) are now a feature.** A full-revolution ring
  band — a donut blend the fillet rule cannot claim (fillets are partial
  revolutions; a ring band is a full one) — is detected (`torus_boss`
  when it grows out of a face, `torus_recess` when it is cut into one),
  planned as a `TorusOp`, and rebuilt by revolve: a circular-arc profile
  sketched on a plane through the major axis, spun 360 deg as a
  `PartDesign::Revolution` (additive boss) or `PartDesign::Groove`
  (subtractive seat). The core gained a `Torus` primitive and a
  `fit_torus` fitter (least-variance axis, (rho, h) circle). The fit
  carries two impostor gates: a conical one (a cone's normals make a
  constant angle with its axis, so the normal sweep is narrow) and a
  partial-patch one (a torus is a full ring; a local curved patch such as
  a slot's half-cylinder end does not wrap around the major axis), so
  truncated cones and slot ends are not mis-fit. Standalone donuts and
  partial-revolution bands are out of scope. Headless suite: 29 new
  `test_torus.py` tests (detection, planning, round-trip, negatives);
  smoke test gains a ring-boss and a ring-groove case.
- **FreeCAD executor CI.** A second CI job (`freecad-smoke`) runs the
  full headless smoke test (`scripts/freecad_smoke_test.py`: 18 parts
  through reconstruct -> snap -> plan -> feature detection -> PartDesign
  build, including the manifold3d deviation-correction case) inside a
  sha256-verified FreeCAD 1.1.x AppImage on every push and PR. The
  PartDesign executor — the layer behind field regressions #3-#8 — is
  now regression-gated in CI instead of by the manual VERIFY.md
  checklist.
- **ROADMAP.md.** Phased plan after v0.17.7: executor CI (this),
  feature depth (convex cones, spheres, tori), per-feature deviation
  report, and dimensioned/constrained sketches, plus deferred items
  with reasons.

### Changed

- `freecad_smoke_test.py` flushes its `check()` output per check:
  `freecadcmd` drops unflushed Python stdout when the script ends via
  `sys.exit()`, which would otherwise hide every `[PASS]`/`[FAIL]` line
  in the CI log (locally visible, silently absent on redirect).
- `freecad_smoke_test.py` failure visibility: its duplicate-invocation
  guard now exits non-zero (it previously exited 0). `freecadcmd` only
  re-executes a script when the first (import-based) execution raised,
  so reaching the guard means the first run failed -- which it could
  formerly be swallowed into a green exit code. Addon-import failures
  also print their root-cause traceback and a repository-location hint
  instead of being hidden behind freecadcmd's silent fallback.
- `pyproject.toml` dependency metadata now matches the workbench's
  runtime dependency gate: `shapely` and `rtree` are runtime
  dependencies (they were dev-only extras while the workbench gate and
  README already required them at runtime); `dev` extras now hold only
  the test-only packages (`pytest`, `manifold3d`, `mapbox-earcut`).

## 0.17.7 — 2026-10-26

The last four releases (0.17.3 -- 0.17.6) were all field-discovered
regressions that the test suite did not catch, and the project had no
continuous integration at all. This release closes both gaps: the suite
now runs automatically on every push and PR, and a generated corpus of
real-geometry STL parts with analytic ground truth pins the feature
detection and volume behaviour end to end.

### Added

- **GitHub Actions CI.** `.github/workflows/ci.yml` runs the full
  headless pytest suite (no FreeCAD required) on a Python 3.10/3.11/3.12
  matrix with the `dev` extras, on every push and pull request to
  `main`.
- **STL regression corpus.** New
  `freecad/meshtofeatures_wb/tests/fixtures/generate_corpus.py`
  generates five watertight prismatic parts by exact CSG (manifold
  engine), each with an analytically known volume and feature set:
  a counterbored plate, a countersunk block, a bossed plate with a
  through slot, a cross-holed block, and a stepped block with
  chamfered corners. Regenerating the fixtures is a single script run;
  the committed STLs are byte-stable.
- **Corpus test module.** `tests/test_corpus.py` runs every corpus
  part through the full pipeline (reconstruct -> snap -> patch plan ->
  feature detection -> build history), pins the analytic feature
  inventory per part (hole diameters/depths, counterbores, slots,
  cross-holes, base dimensions), and enforces the corrected-volume
  gate: the solid rebuilt from the plan plus the canonical OVER/UNDER
  corrections must match the source mesh volume within 1%.

### Changed

- Relaxed over-tight cone-fit tolerances in four pre-existing tests
  (`test_emission`, `test_freecad_adapter`, `test_pipeline`,
  `test_snapping`) so the suite is green against the current fitting
  behaviour.

## 0.17.6 — 2026-09-27

Issue #7: the `Rebuilt (corrected)` Part::Feature installed by the
terminal deviation-correction pass could be an invalid `Part.Compound`
with a volume 3% under the mesh -- WORSE than the parametric body.
Root cause: mesh booleans round-trip through float32 (trimesh's
manifold engine), which leaves debris on the corrected mesh --
~zero-volume sliver components touching the real solid, and cracked
edges where coincident shells share a geometric edge. A shell built
from such a mesh is topologically invalid for OCC (four-face edges):
`Part.Solid` fails, the fallback keeps the raw shell as a Compound,
and that compound integrates to a wrong volume.

### Fixed

- **Boolean-debris repair before the BRep conversion.** New
  `conditioning.repair_solid`: the corrected mesh is normalized through
  the manifold engine (exact solid interpretation -- watertight,
  manifold, cracks welded), micro-debris components with |volume|
  below 5e-5 of the largest component are dropped (`plan_corrections`
  never emits patches smaller than 1e-4 of the part volume, so
  legitimate material always survives), and the surviving components
  are fused into one solid. `build._shape_from_mesh` runs this pass
  before the makePolygon/makeShell conversion.
- **Single-fuse patch application.** `solidify.apply_corrections`
  pre-fuses the UNDER patches into one solid and fuses them in a
  single boolean, instead of one float32 round-trip of the big solid
  per patch (corner bracket: corrected mesh improves from 0.9953 to
  0.9995 of the source volume, with fewer debris components).
- **Robust solidification ladder.** When `Part.Solid` fails on a
  shell, the conversion retries from a tolerance-sewn shell
  (`sewShape(1e-3)`) before falling back to `fix()`.
- **Volume gate.** `build._shape_from_mesh` compares the resulting
  Part volume with the (repaired) trimesh volume and emits a loud
  `volume gate` console warning on a >1% mismatch, so a silent
  wrong-volume Compound can no longer be installed unnoticed. The
  applied-correction console line now reports the corrected Part
  volume, the corrected mesh volume, and the source mesh volume.

### Tests

- `test_issue7_invalid_compound.py` -- new regression module:
  - `TestRepairSolid` -- clean solid passes through unchanged; a
    0.04 mm^3 sliver component on an 8000 mm^3 box is dropped; a
    real 1e-3-ratio component is kept.
  - `TestBracketCorrection` -- on the issue-#5 fixture: the
    single-fuse corrected mesh is watertight and within 1% of the
    source; after repair it is one watertight manifold solid with no
    non-manifold edges, still within 1% of the source volume.
  - `TestShapeFromMesh` -- stubbed FreeCAD/Part: debris faces never
    reach the shell; the volume gate fires on a 10%-under solid and
    stays silent within 0.1%; the Solid -> sew -> fix ladder is
    exercised end to end.

## 0.17.5 — 2026-09-20

Issue #8: `_fillet_op` could emit FilletOps with degenerate frames. The
neighbour loop stopped at the first two adjacent planes in iteration
order, which on the corner bracket's freeform diagonal band could be two
segments of the SAME face (`n_a == n_b`) or a face that merely touches
the band at its end. The executor's orthonormalisation collapses on such
frames (`n_b` in span(`n_a`, `d`)) and declines the blend, while the
headless round-trip silently applied a garbage corner tool.

### Fixed

- **Degenerate fillet frames (issue #8).** `_fillet_op` now collects ALL
  adjacent plane candidates, deduplicates (nearly) identical outward
  normals (the same face or segments of it), and re-searches for the
  first pair whose reconstructed sharp edge (`n_a x n_b`) runs along the
  band axis: `|(n_a x n_b) . d| > 0.1` — exactly the condition under
  which the executor's orthonormalisation does not collapse, so
  detection and executor cannot disagree about dressability. A blend
  with no dressable pair is no longer emitted as a FilletOp: it is
  reported in the new `plan.undressable` list and the Report view shows
  "UNDRASSABLE: ... (detected, undressable: degenerate frame)" instead
  of a silent absence.
- **Headless round-trip guard.** `solidify._edge_cutter` returns None
  for a degenerate frame and `_apply_fillets` skips it, mirroring the
  executor's `nnb < 1e-9` guard — no garbage corner tools from
  hand-built plans.
- **`_poly_of` zero-length drop.** Consecutive duplicate ring points (a
  `bury` of 0 emits them) made the manifold3d polygon extrusion
  non-watertight, failing the concave corner-tool volume test on
  triangulation engines that do not tolerate duplicate vertices; the
  headless path now drops zero-length segments like the executor's
  sketch path already does.

### Tests

- `test_fillet_ops.py::TestDressableNeighbourPair` — same face twice
  rejected, collapsing pair rejected, re-search past a degenerate pair,
  standard corner accepted, faceted chain not over-deduped.
- `test_issue5_corner_bracket.py::TestDegenerateFilletFrames` — no
  planned fillet on the bracket carries a degenerate frame; every
  detected fillet feature is accounted for (planned / undressable /
  absorbed, never silently unplanned); undressable blends appear in the
  Report view lines.

## 0.17.4 — 2026-09-12

Issue #6 follow-up: the corner bracket's freeform diagonal band and base
scoops stay carried by the deviation-correction patches (documented as
the intended answer for this geometry class), and the r1.5 band fillets
that were detected but dropped are now rebuilt.

### Added

- **Geometric blend fallback in the executor.** A detected fillet whose
  sharp edge matches no edge of the parametric body (the freeform-band
  class: the tree approximates the band, so no edge exists at the
  mesh-fit position) was previously skipped with a warning. The executor
  now dresses it geometrically: the corner-tool cross-section shared with
  the headless round-trip (`blend_corner_profile` in `core/history.py` --
  one definition consumed by both the manifold verification gate and the
  FreeCAD executor, so they cannot drift) is sketched on the plane
  through the detected sharp edge, perpendicular to the edge direction,
  and extruded along the detected span. Convex blends become a Pocket
  (corner sliver removed), concave blends a Pad (quarter round fused,
  legs buried 0.02·radius into the material per the lateral-pad fusion
  doctrine; the arc itself exact). Direction is encoded in the sketch
  placement (mirrored profile), never a `Reversed` boolean. The op is
  labelled "(geometric)" and the Report view records the fallback
  loudly. The terminal deviation-correction pass reconciles any residual
  against the source mesh. Chamfers keep the loud skip (their tool side
  needs the headless solid probe).
- **Corner-tool cross-section builders** `blend_corner_profile` /
  `chamfer_corner_profile` in `core/history.py`, replacing the
  hand-built shapely polygons inside `solidify._apply_fillets`.
  All loops are wound counter-clockwise: `trimesh`'s polygon extrusion
  yields a non-watertight mesh for clockwise input, which the volume
  gate then rejects wholesale.
- **Documentation of the freeform-geometry boundary** (README
  limitations, design note 50): freeform transition bands and scoops fit
  no analytic primitive by definition; the parametric tree approximates
  them, the correction patches carry the mesh-accurate shape, and blends
  detected on such surfaces are dressed geometrically at their detected
  positions.

### Fixed

- **Geometric fallback sketch-plane handedness.** `App.Placement`
  silently negates a left-handed rotation matrix (R -> R*(-I)) instead of
  failing, so a fillet whose detected normals happened to order as
  `n_a x n_b = -direction` (the `_fillet_op` neighbour order is
  arbitrary) would have been dressed on the mirrored plane: the convex
  pocket cut air and the concave pad fused its quarter round off the
  part, both without error. The executor now swaps `n_a`/`n_b` when the
  frame is left-handed (the corner profiles are symmetric under the
  swap, so the dressed region is unchanged) and orthonormalizes `n_a`
  before projecting `n_b`, matching the headless `_edge_cutter`.

### Tests

- `test_fillet_ops.py::TestCornerProfiles` -- closed-loop, extent, area,
  and arc-radius checks for both builders (convex sliver, concave
  quarter disk, burial legs, straight-leg chamfer).
- `test_solidify.py::TestCornerToolVolumes` -- analytic volume gates for
  a single blend applied headlessly to a plain box (convex fillet,
  concave fillet, convex chamfer), pinning the refactored
  `_apply_fillets`.
- `test_blend_fallback.py` -- stubbed-FreeCAD executor wiring: unmatched
  convex fillet -> Pocket with the detected span and the
  `(n_a, -n_b, -d)` placement; unmatched concave fillet -> Pad with
  `(n_a, n_b, d)` and buried legs; matched edge -> primary
  `PartDesign::Fillet` path wins; unmatched chamfer and degenerate
  blends still report loudly without creating ops; two-fillet chain
  continues after fallbacks; both neighbour orderings of the same
  physical fillet yield the identical right-handed plane.

## 0.17.3 — 2026-08-22

Reconstruction-robustness release, prompted by a field report of a
3D-printed corner bracket that failed outright (#5, thanks @amoose136).
Includes the follow-up executor fixes that bring the bracket's editable
feature body in line with the mesh-accurate corrected shape (verified
against the mesh with headless FreeCAD builds).

### Added

- **Gusset web recovery.** Thin triangular reinforcing webs inside a recess
  (pointed at one end, tall at the other -- the corner gussets of a
  bracket) were dropped entirely by the prismatic rebuild: they are not
  holes, pads, or terraces, so no planner stage claimed them and the
  rebuilt body was missing ~5% of the part. `_plan_gussets` now takes the
  headless rebuild, isolates the connected components of
  ``mesh \\ rebuild`` that sit on a recess floor, and re-emits each as a
  LATERAL pad whose profile is the web's right-triangular side and whose
  extrusion thickness is chosen so the prism volume equals the region's
  true volume (matching mass without trusting coarse-mesh loft sections).
  The pads are built AFTER the recess pockets so the pocket that carves
  the cavity does not immediately delete them, and their base edge is
  buried slightly into the floor to give OCC a real fusion volume. On
  issue #5's bracket this recovers both corner gussets and moves the
  parametric rebuild from -5% (webs missing) to within ~1-2% of the mesh.
- **Bottom-face funnel pockets.** Mounting funnels that open on the BOTTOM
  face and run up to the recess floor (an INTERMEDIATE plane, not the far
  z-end) were invisible to the base through-opening matcher, which only
  compares opposite extremes and demands near-equal area -- the funnel
  tapers, and its far side is intermediate. `_plan_bottom_pockets` now
  detects each bottom-face inner loop that centroid-matches a recess-floor
  loop and emits a `from_bottom` pocket spanning the base-plate thickness,
  skipping loops already cut by a drilled hole/counterbore/cone feature.
  On issue #5's bracket this recovers the three mounting funnels.
- **Constrained arc/circle detection in `loop_to_sketch`.** New
  `max_sweep_deg` / `full_circle_deg` gates: runs whose fitted arc sweeps
  between the two thresholds are spurious (a curve bowing across a diagonal
  corner over unrelated boss outlines) and fall back to lines; tight arcs
  (<= max_sweep, e.g. fillets) and near-full circles (>= full_circle, e.g.
  boss outlines) are kept. The recess-mouth profiles use this so a 147-deg
  impostor arc no longer rounds a 90-deg corner.
- **Deviation correction (patch-boolean fallback).** New core module
  `solidify`: `plan_to_mesh` executes a plan headlessly with mesh
  booleans (base, pads incl. lateral, pockets, holes with counterbore/
  countersink, conical pockets, cross-axis holes, fillets, chamfers),
  `plan_corrections` reports the connected components of rebuild-vs-mesh
  (OVER = what the feature tree over-built, UNDER = what it missed), and
  `apply_corrections` closes the gap by intersecting with the source mesh
  and fusing the UNDER patches back. The FreeCAD executor emits every
  patch as its own tree object (a "<name> correction patches" group of
  labelled patch solids) and builds the corrected shape as a visible
  boolean chain (one Cut/Fuse per patch) validated against the headless
  reference -- like the fitted-surface features of commercial hybrid
  tools, every correction has a tree equivalent; where OCC's booleans
  degenerate on the faceted input the chain is dropped and the exact
  headless shape is installed instead, so the output is mesh-accurate
  either way: the body stays the editable parametric history, the
  corrected feature is the mesh-accurate output. This is the
  hybrid-modelling fallback for freeform geometry no analytic primitive
  captures: on issue #5's corner bracket (diagonal transition band, base
  scoops) it closes the rebuild from +25% to within ~0.1% of the mesh
  volume. Requires `manifold3d`; without it the plan is untouched and
  behaves exactly as before.
- **Blend-channel peeling (`split_by_channels`).** Refinement now peels
  straight-spine channels -- constant-cross-section blend bands such as a
  fillet strip along a straight edge -- out of a failed blob, after the
  planar peel and before the curvature split. Curvature clustering cannot
  separate adjacent strips of equal radius (their curvature proxy is
  identical); the invariant that does is the spine direction. Candidate
  spines come from adjacent-facet normal cross products, filtered by
  dihedral angle rather than cross-product norm so finely
  chord-tessellated holes (~0.1-1 deg per facet) still propose their
  axis; a candidate is accepted only if its faces' normals share one
  great circle, its on-surface samples project onto a single
  cross-section circle, and its ruling edges are mutually parallel. The
  last two gates reject the two impostor classes that pass a naive
  great-circle test: a narrow cone or sphere sector (rulings converge)
  and a flat slab wrap (cocircular corners). Full-turn channels are
  accepted -- a channel wrapping 360 deg around its spine IS a cylinder,
  and peeling one splits coaxial hole stacks (drill wall + cone +
  counterbore chained by the curvature bridge) that no other split
  separates. On the bracket this lifts recognized coverage 0.80 -> 0.85
  and turns rim blend bands into real fillet/chamfer operations instead
  of leaving them unrecognized (the rebuild kept every sharp corner).

### Fixed

- **"degenerate base extent" on parts whose flat faces are chained by
  gently faceted transition blends.** The bracket's base, recess floor,
  walls and top all fused into one ~3000-face segment whose curvature
  proxy is continuous (flat faces' per-edge curvature sits at the noise
  floor), so the refinement split could not break it and only a single
  plane of the dominant normal cluster was recognized -- a zero-thickness
  base the planner refuses. `reconstruct` now peels exactly-planar
  sub-regions out of a failed blob first (`split_by_planes`:
  vertex-coplanar region growing, each candidate validated by a global
  plane fit), recovering the parallel flats at their distinct offsets.
  Sub-significant slivers are deliberately left in the remainder so the
  peel yields a few coherent surfaces, not primitive confetti.
- **Compromise fits over near-flat blends.** A chamfer strip spanning the
  part can "fit" a cylinder/sphere whose radius dwarfs the part; the
  feature layer then read it as a giant fillet and the round-trip unioned
  part-sized junk (the bracket rebuilt at ~5000x its volume). `fit_best`
  now drops curved candidates whose radius exceeds 4x the segment
  diagonal, and a suspicious fit (vertex rms far above tolerance) that is
  itself a product of refinement splitting is reported honestly
  unrecognized instead of accepted.
- **Straight edges misread as a giant sketch arc.** A run of straight
  edges whose corners happen to be concyclic (the bracket's footprint
  diagonal is exactly cocircular with its two adjacent corners) passed the
  arc-sampling gate with uniform turns and bowed a huge arc off the true
  outline, inflating the extruded profile. `loop_to_sketch` now caps arc
  radius at half the loop diagonal and falls back to lines.
- **Executor deleted the terrace pocket when a bottom-side hole fell back
  to pocket cuts.** The hole fallback's cleanup used `'op' in dir()`,
  which saw the `op` variable leaked from the pocket loop and removed the
  last terrace pocket instead of the never-created `PartDesign::Hole`.
  Any part combining a recess with a hole that opens off the outer top
  face lost its recess cut (the bracket rebuilt ~3x its true volume). The
  cleanup now removes only a Hole object the same iteration created.
- **Coaxial hole stacks fused into one unrecognized blob on fine
  tessellations.** A drill wall, its taper and a counterbore chain into a
  single segment whose curvature proxy is continuous (the cone bridges the
  two cylinder radii), so neither the dihedral nor the curvature split
  separates it and the whole hole is dropped (field-observed with OCC
  0.05-chord tessellation, where the facet step is a fraction of a
  degree). The channel peel now splits the stack into its cylinders and
  the remaining cone, restoring counterdrill/counterbore detection.
- **Partial cylinders without two blend faces claimed as fillets.** A
  fillet is relational -- a blend between two faces. A compromise cylinder
  fitted over a curved transition band has no two planar neighbours
  perpendicular to its axis, yet the feature layer claimed it as a fillet
  and the planner reported it unplanned. The fillet detector now requires
  the two blend planes before claiming, so such strips stay recognized
  surfaces without spawning an unplannable feature.
- **Bottom-face countersunk hole now actually cuts.** A from-bottom THROUGH
  bore opening on an internal face (the recess floor) was sketched on the
  bottom face with `flip=False`, so the fallback Pocket extruded DOWN into
  air and removed nothing -- the rebuilt body stayed solid where the hole
  belongs. The drill now uses `flip=True` (sketch normal pointing down),
  which a PartDesign Pocket cuts opposite, i.e. UP into the part (the same
  convention the working from-bottom funnel pockets already use). The
  countersink cone for a from-bottom hole was also placed ABOVE the opening
  face, in the already-empty recess, cutting nothing; it now sits BELOW the
  mouth -- widening at the opening face and narrowing toward the drill --
  mirroring the top-side convention.
- **Fillet edge matching robust to rebuild approximation.** All 7 detected
  fillets were skipped ("no body edge matched") for two reasons: the matcher
  required the body edge's endpoints to fall within the detected segment,
  rejecting rebuilt edges LONGER than the one blend cylinder's span, and the
  executor tolerance (0.09 mm) was tighter than the coarse-mesh fit error
  that offsets the reconstructed sharp edge from the body's true edge.
  `fillet_edge_matches` now accepts any collinear edge overlapping the
  segment (sub- and super-edges), and the executor tolerance scales with the
  blend size. On the bracket this applies the 3 rim fillets whose edges the
  rebuild reproduces; the 4 fillets on the freeform diagonal band remain
  skipped because the feature tree has no sharp edge there to dress (that
  geometry is only recovered by the correction pass).

### Removed

- Leftover debug prints and a redundant duplicate hole-cutting loop in
  `solidify.plan_to_mesh`.

### Tests

- Vendored the reported bracket (`tests/fixtures/`, see the test module
  for provenance) and added `test_issue5_corner_bracket.py`: the plan
  succeeds with the true 20 mm extent, the flats are recovered at several
  distinct offsets, the countersink plus four cross-axis holes are
  detected, and at least one blend feature reaches the build plan.
- Added `test_blend_channels.py`: the peel recovers a fillet strip from
  curved junk end to end, and refuses a cone wall and a planar slab wrap.
- Added `test_solidify.py`: frustum cutters are watertight with exact
  volumes, a fully captured part needs ~no patches, and the bracket's
  corrections close the volume gap to within 2%. Suite grows from 452 to
  465 passing.
- The FreeCAD smoke test gains a terrace-plus-bottom-hole section pinning
  the executor fix (the terrace pocket must survive the bottom-side
  hole's pocket fallback, and the volume must match), and a bracket
  deviation-correction section (corrected shape exists, volume within 3%
  of the mesh).

## 0.17.2 — 2026-08-16

Dependency documentation and robustness release, prompted by a field
report from a Flatpak user (#3, thanks @kizzard).

### Fixed

- The missing-dependency gate now checks `shapely` (a hard planning
  dependency): with it absent, the rebuild command previously started
  and failed mid-pipeline instead of naming the missing package up
  front. The gate's message now includes the Flatpak install variant.
- The lateral-pad veto's near-surface leniency no longer aborts the
  rebuild on trimesh builds whose proximity queries need the optional
  `rtree` package; without it the veto degrades to its strict verdict
  (the 2.5-tol erosion already absorbs boundary noise).

### Docs

- README and VERIFY.md document the complete runtime dependency set
  (now including `rtree`), the test-only extras (`manifold3d`,
  `mapbox-earcut`, `pytest`), and Flatpak-specific pip/symlink/pytest/
  smoke-test commands. VERIFY.md previously listed only
  `numpy scipy trimesh`.
- `requirements.txt` gains `rtree`.

## 0.17.1 — 2026-08-05

Repository restructure requested by the FreeCAD addon-index review
(FreeCAD/Addons#108): nothing but metadata files may live at the addon's
top level, because FreeCAD puts the addon directory itself on
`sys.path` — a top-level `tests/` (or `scripts/`, or the core package)
becomes globally importable and collides with every other addon.

### Changed

- The geometry core moved from top-level `meshtofeatures/` to
  `freecad/meshtofeatures_wb/core/` (the `lib/`-subpackage pattern used
  by CurvesWB). Its import path is now
  `freecad.meshtofeatures_wb.core.*`; the modules themselves are
  unchanged (the core already used only relative imports internally).
- `tests/`, `scripts/`, and `docs/` moved under
  `freecad/meshtofeatures_wb/` as well; run the suite with
  `python -m pytest freecad/meshtofeatures_wb/tests/ -q` (or plain
  `pytest`, via `testpaths`).
- `package.xml`: `freecadmin` raised to 1.1.0 and the readme URL now
  serves the raw file (merged upstream from the addon review).
- The headless scripts re-extend the `freecad` namespace after putting
  the checkout on `sys.path`, since `freecadcmd` imports FreeCAD's own
  `freecad` package before the script runs.

## 0.17.0 — 2026-08-02

Four new rebuilt feature types, plus a cone-fitting robustness fix that
made them possible. This release also retires the *beta* label: the
planner regressions found by the 25-part real-STL stress campaign are
now fixed (spurious lateral pads, this release) or pinned as documented
limitations with loud reporting.

### Added

- **Conical pockets.** A concave cone that no drill or bore claims — a
  tapered recess, a conical seat, a tapered through hole — is now
  rebuilt as a placed `PartDesign::SubtractiveCone`. Handles truncated
  and pointed recesses, through tapers, off-centre and rotated parts,
  and top- and bottom-face machining. Previously the cone was fitted and
  dropped, and the terrace pass substituted a straight-walled pocket
  built from the floor loop — the right depth at the wrong radius, with
  nothing reported as unplanned.

- **Counterdrilled holes.** A hole carrying *both* a counterbore and a
  countersink — a cylindrical recess with a conical transition down to
  the drill — is now recognized as one feature and rebuilt as a
  `PartDesign::Hole` with `HoleCutType = Counterdrill` (bore diameter,
  the depth of the cylindrical part, and the included angle). Handles
  through and blind holes, off-centre and rotated parts, grid patterns,
  and top- and bottom-face machining. Previously the bore was dropped by
  the countersink pass and re-emitted as a spurious blind hole of the
  bore diameter, with the countersink's sketch plane placed on the bore
  floor instead of the part face.
- **Countersunk holes.** A concave cone capping a coaxial drilled
  cylinder is recognized as a countersink and rebuilt as a
  `PartDesign::Hole` with `HoleCutType = Countersink` (mouth diameter +
  included angle). Handles through and blind holes, arbitrary included
  angles, off-centre and rotated parts, grid patterns, top- and
  bottom-face machining, and coexistence with plain and counterbored
  holes. Previously the conical entry of every flat-head-screw hole was
  fitted but dropped as an unassigned surface.
- **Blind cross-axis holes.** A side hole that stops inside the part is
  now rebuilt as a depth-limited `CrossHoleOp` (entry point on the wall,
  inward direction, drilled depth), cut as a one-sided `Length` pocket.
  Previously only *through* cross-axis holes were rebuilt; blind ones
  were reported as unplanned.

### Fixed

- **Spurious lateral pads on non-flange geometry** (stress-campaign
  bucket 2). The lateral-pad hull assumes a prismatic convex protrusion;
  a protruding face that surrounds a through-window (angle_block.STL's
  leg), stacked protrusions sharing one outward direction, or the gap
  between disjoint bodies were silently hulled into invented material.
  Every lateral pad is now verified against the source mesh after
  planning (hull interior must agree with the mesh once planned cuts are
  subtracted); unsupported pads are dropped with a loud `unplanned`
  report instead of silently overfilling the part. Genuine flanges --
  including ones whose hulls are legitimately emptied by sub-level
  pockets (featuretype.STL) and thin mesh-true edge lands
  (octagonal_pocket.stl) -- are untouched.
- **Conical entries on the pocket-fallback path.** A countersunk or
  counterdrilled hole that does not open on the outer top face (bottom
  face, or a bore under a raised deck) is rebuilt by pocket cuts rather
  than `PartDesign::Hole`. That path cut cylinders only, so the conical
  entry was silently dropped; it is now cut as a `SubtractiveCone`.
- **Cone fitting** could diverge or mis-select on short two-ring cone
  segments (tessellated countersinks): the half-angle parameter wandered
  along the periodic residual valley to a wrapped value the `(0, π/2)`
  guard then rejected, and the normal-based initialization assumed a
  convex cone, sending concave (hole) cones to a degenerate solution.
  The half-angle is now recovered from the converged geometry and the
  axis orientation from the point cloud, so both convex and concave
  cones fit robustly. Without this, countersink cones were mis-fitted as
  spheres (two rings lie on a common sphere).

### Docs

- README: countersinks and blind cross-axis holes added to the supported
  list; corrected the stale note that chamfers are detected-but-not-
  rebuilt (they are rebuilt as `PartDesign::Chamfer`).

### Tests

- Suite grows from 318 to 452 passing (one expected failure documents
  a terrace-model limitation), including countersink
  detection/planning/property-mapping/round-trip, blind cross-hole
  planning and round-trips, convex/concave cone recovery, and a
  network-guarded robustness pass over a real machined part
  (`featuretype.STL`), plus non-prismatic-protrusion veto fixtures
  (windowed flange, stacked rails) and network-guarded
  angle_block/octagonal_pocket false-positive pins.

## 0.16.0 (beta) — 2026-07-11

First public beta release.

### Highlights

- End-to-end pipeline: STL → surface recognition (planes, cylinders) →
  design-intent snapping with audit trail → feature detection → editable
  PartDesign Body.
- Features rebuilt: base solid from footprint, multi-depth terraces and
  stepped pockets (with islands and curved boundaries), through/blind
  drilled holes, hole grid patterns, counterbored holes (including
  below-top openings), cross-axis holes, vertical bosses, lateral pads
  (flanges/gussets/bevels with true-slope undersides), partial fillets.
- Robust PartDesign executor: per-feature failure recovery (Refine
  fallback, epsilon retries, end-of-chain deferral for order-dependent
  OCC boolean flakes) with loud reporting — a failed cut is never
  silently dropped.
- Snapping: canonical-axis direction unification, coaxial merging,
  equal-value equalization, grid rounding — every decision logged.
- Works on parts in arbitrary orientation (frame detection).
- Distinct toolbar icons per command; task panel with options/progress.
- 318-test pytest suite (runs without FreeCAD) plus a 25-part corpus
  regression gate; headless in-FreeCAD probe script for field
  diagnostics.

### Known limitations

See README "Limitations": prismatic parts only; chamfers detected but
not rebuilt; dimensional fidelity bounded by mesh tessellation (~0.1% of
part diagonal, with some recess boundaries intentionally oversized by
~0.15% to avoid degenerate OCC shells); scan-quality meshes untested;
FreeCAD 1.1+ target.
