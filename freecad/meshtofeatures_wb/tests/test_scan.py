# SPDX-License-Identifier: LGPL-2.1-or-later
"""Scan profile tests: the noise estimator, the denoiser, and the auto
activation doctrine (core/scan.py + the reconstruct() scan wiring).

The doctrine under test: clean CAD meshes must NEVER see the scan profile
(bit-identical results with scan="auto" and scan="off"), noisy dense scans
MUST see it and must not shatter into the fragment storm a raw run
produces, and every scan number the user sees must come from the estimator.

The shared meshes are module fixtures: the pipeline cases on a scan-density
mesh are the expensive part of the doctrine, so each runs exactly once.
"""

import numpy as np
import pytest
import trimesh

from freecad.meshtofeatures_wb.core.pipeline import reconstruct
from freecad.meshtofeatures_wb.core.scan import (
    MIN_SCAN_FACES, NOISE_TRIGGER_FRACTION, SMOOTH_RESPONSE_RATIO,
    estimate_scan_noise, smooth_scan)

# probe scale: 0.1% of the plate diagonal -- a real structured-light scan
SIGMA = 0.001 * 94.87


def _plate() -> trimesh.Trimesh:
    """The Tier A probe part: 80x50x10 plate, four O8 through holes, one
    30x20 pocket 8 deep. Ground truth: 11 planes + 4 cylinders."""
    m = trimesh.creation.box(extents=[80, 50, 10])
    tools = [trimesh.creation.cylinder(radius=4.0, height=30, sections=64)
             .apply_translation([x, y, 0])
             for x, y in [(-25, 15), (25, 15), (-25, -15), (25, -15)]]
    m = m.difference(trimesh.util.concatenate(tools))
    return m.difference(trimesh.creation.box(extents=[30, 20, 8])
                        .apply_translation([20, -10, 1]))


PLATE = _plate()


def _scan(seed: int = 7, max_edge: float = 8.0) -> trimesh.Trimesh:
    """Densify like a scan tessellation, then jitter every vertex."""
    out = PLATE.copy().subdivide_to_size(max_edge=max_edge)
    rng = np.random.default_rng(seed)
    verts = np.asarray(out.vertices, dtype=float)
    return trimesh.Trimesh(vertices=verts + rng.normal(
        scale=SIGMA, size=verts.shape), faces=out.faces, process=False)


CLEAN_DENSE = PLATE.copy().subdivide_to_size(max_edge=8.0)
SCAN = _scan()
SMOOTHED = smooth_scan(SCAN)
SCAN_REP = reconstruct(SCAN)


class TestEstimator:
    def test_clean_prismatic_measures_zero(self):
        assert estimate_scan_noise(PLATE) == pytest.approx(0.0)

    def test_clean_fine_curved_measures_zero(self):
        # a 64-section cylinder is CAD-tessellated: sag is below noise
        mesh = trimesh.creation.cylinder(radius=5.0, height=20.0, sections=64)
        assert estimate_scan_noise(mesh) < 3e-4 * 21.0  # under the trigger

    def test_recovers_injected_sigma(self):
        for seed in (1, 2, 3):
            est = estimate_scan_noise(_scan(seed=seed))
            # under-reads by design (plane fits absorb noise); the band
            # keeps the 4 sigma / 6 sigma tolerance multipliers sound
            assert 0.5 * SIGMA <= est <= 1.1 * SIGMA

    def test_deterministic_per_seed(self):
        assert (estimate_scan_noise(SCAN, seed=11)
                == estimate_scan_noise(SCAN, seed=11))

    def test_degenerate_meshes(self):
        empty = trimesh.Trimesh(vertices=np.zeros((0, 3)),
                                faces=np.zeros((0, 3), int))
        assert estimate_scan_noise(empty) == 0.0
        single = trimesh.Trimesh(vertices=np.array(
            [[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]), faces=np.array([[0, 1, 2]]))
        # three coplanar points are exactly their own plane
        assert estimate_scan_noise(single) == pytest.approx(0.0)


class TestSmoother:
    def test_reduces_noise_without_attacking_shape(self):
        # one iteration measurably denoises (the doctrine is
        # self-calibrating: whatever residual noise survives is re-measured
        # and the tolerances widen to it -- the band below only pins that
        # the smoother neither fails nor over-consumes geometry)
        ratio = estimate_scan_noise(SMOOTHED) / estimate_scan_noise(SCAN)
        assert 0.05 < ratio < 0.8
        # topology preserved exactly (same faces, same vertex count)
        assert np.array_equal(SMOOTHED.faces, SCAN.faces)
        assert len(SMOOTHED.vertices) == len(SCAN.vertices)
        # displacement bounded far under the feature scale: the O8 holes
        # stand 8 mm apart wall-to-wall at the nearest pair
        disp = np.linalg.norm(SMOOTHED.vertices - SCAN.vertices, axis=1)
        assert disp.max() < 4.0

    def test_preserves_sharp_edges(self):
        # the 90-degree plate-wall edges survive: the sharpest dihedral
        # stays near right angle (a plain Laplacian would round it away)
        assert np.percentile(SMOOTHED.face_adjacency_angles, 99.9) \
            > np.deg2rad(75)

    def test_preserves_planarity(self):
        # a clean plane's Laplacian drift is IN-PLANE only (relaxation of
        # the irregular triangulation): the surface itself must not bend.
        # Take the flat top-face patch far from every feature: its z-spread
        # is the off-plane bending.
        clean = PLATE.copy().subdivide_to_size(max_edge=8.0)
        sm = smooth_scan(clean)

        def spread(mesh):
            v = np.asarray(mesh.vertices)
            patch = v[(v[:, 2] > 4.99) & (np.abs(v[:, 0]) < 4)
                      & (np.abs(v[:, 1]) < 6)]
            return float(patch[:, 2].std())
        assert spread(sm) < 1e-6

    def test_zero_iterations_is_identity_copy(self):
        out = smooth_scan(PLATE, iterations=0)
        assert out is not PLATE
        assert np.array_equal(np.asarray(out.vertices),
                              np.asarray(PLATE.vertices))


class TestScanProfileWiring:
    def test_clean_plate_never_activates(self):
        auto = reconstruct(PLATE)
        off = reconstruct(PLATE, scan="off")
        assert not auto.scan_applied and auto.noise_sigma is None
        assert auto.kinds() == off.kinds()
        assert auto.coverage == off.coverage

    def test_dense_corpus_like_mesh_never_activates(self):
        # a dense tessellation of a prismatic CAD part stays under BOTH
        # activation conditions (sigma 0), no matter the face count
        dense = PLATE.copy().subdivide_to_size(max_edge=2.4)
        assert len(dense.faces) >= MIN_SCAN_FACES
        rep = reconstruct(dense)
        assert not rep.scan_applied
        assert rep.coverage == 1.0

    def test_noisy_scan_activates_and_survives(self):
        assert SCAN_REP.scan_applied
        assert SCAN_REP.noise_sigma == pytest.approx(
            estimate_scan_noise(SMOOTHED), rel=1e-9)
        # the profile's promise: no fragment storm. The raw first-pass
        # segmentation of the same mesh yields thousands of fragments
        # (asserted in test_manual_off); the profile yields hundreds,
        # covering most of the area.
        assert len(SCAN_REP.surfaces) + len(SCAN_REP.unrecognized) < 2000
        assert SCAN_REP.coverage > 0.9

    def test_manual_off_reproduces_legacy_behaviour(self):
        # (1) no scan-side widening with scan="off": sigma is not even
        # measured, so the report keeps its pre-profile shape
        rep = reconstruct(PLATE, scan="off")
        assert not rep.scan_applied and rep.noise_sigma is None
        # (2) legacy behaviour on the scan IS the fragment storm: region
        # growing alone (before any fitting) shatters it -- pinned as the
        # ratio against the SAME tessellation without noise, because the
        # absolute fragment count follows trimesh's region-growing
        # internals (measured: clean 15 vs storm 169x..206x across
        # trimesh 5.0/5.2; the clean baseline is version-stable)
        from freecad.meshtofeatures_wb.core.segmentation import (
            adaptive_angle_threshold, segment_mesh)
        clean = segment_mesh(CLEAN_DENSE, adaptive_angle_threshold(CLEAN_DENSE))
        segs = segment_mesh(SCAN, adaptive_angle_threshold(SCAN))
        assert len(segs) >= 20 * len(clean)

    def test_manual_on_activates_below_the_face_floor(self):
        assert len(PLATE.faces) < MIN_SCAN_FACES
        rep = reconstruct(PLATE, scan=True)
        assert rep.scan_applied  # forced, even though auto would not trigger

    def test_activation_thresholds_agree_with_the_doctrine(self):
        # NOISE_TRIGGER_FRACTION sits between clean-CAD residuals (0) and
        # scan noise (1e-3 * diag): check both sides
        dense = PLATE.copy().subdivide_to_size(max_edge=8.0)
        diag = float(np.linalg.norm(dense.bounds[1] - dense.bounds[0]))
        assert len(dense.faces) >= MIN_SCAN_FACES
        assert estimate_scan_noise(dense) < NOISE_TRIGGER_FRACTION * diag
        assert estimate_scan_noise(SCAN) >= NOISE_TRIGGER_FRACTION * diag
        # and the smoothing-response gate separates the SAME sigma that is
        # noise (falls) from the same sigma that is tessellation sag (stays)
        assert (estimate_scan_noise(SMOOTHED)
                <= SMOOTH_RESPONSE_RATIO * estimate_scan_noise(SCAN))

    def test_dense_torus_boss_never_activates(self):
        # the exact false-positive class: a 96-section torus boss measures
        # sigma ~ its tessellation sag (above the magnitude gate, above
        # the face floor) -- the smoothing-response gate is what rejects it
        pytest.importorskip("freecad.meshtofeatures_wb.tests.test_torus")
        from freecad.meshtofeatures_wb.tests.test_torus import rounded_ring_boss
        mesh = rounded_ring_boss()
        assert len(mesh.faces) >= MIN_SCAN_FACES
        assert estimate_scan_noise(mesh) >= NOISE_TRIGGER_FRACTION * 65.0
        rep = reconstruct(mesh)
        assert not rep.scan_applied and rep.noise_sigma is None
