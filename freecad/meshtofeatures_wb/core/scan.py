# SPDX-License-Identifier: LGPL-2.1-or-later
"""Scan profile: estimate tessellation noise and condition noisy scans.

The pipeline's default tolerances are sized for CAD-exported tessellations,
where a segment's vertices sit on their true analytic surface to ~machine
precision and the only fit residual is chord sag. A 3D scan violates both
assumptions: every vertex carries position noise sigma, which (i) shatters
dihedral-angle region growing (adjacent facet normals tilt apart by
O(sigma/edge), so a flat face fragments into confetti and fitting stalls
for minutes on thousands of tiny segments) and (ii) bounds every achievable
fit residual at sigma, which the CAD-scale tolerance ladder reads either
as "suspicious" everywhere or -- through the chord-sag floor baked into
``accept_rms`` -- as license to accept compromise models over noise.

The scan profile fixes both, in this order:

1. :func:`estimate_scan_noise` measures sigma with local plane fits: for
   sampled vertices, the k nearest vertices are planed and their offsets
   accumulated. On a clean tessellation of an analytic surface the
   residual is chord sag (0 on planes, tiny on fine curves); on a noisy
   scan it is dominated by vertex noise. The estimator UNDER-reads noisy
   meshes by ~10-15% (least-squares plane fits absorb part of the noise),
   so the tolerance multipliers below carry that margin.
2. :func:`smooth_scan` runs bilateral Laplacian smoothing: a vertex moves
   toward the normal-agreement-weighted mean of its neighbours, so flat
   faces (fixed points) converge fast while displacement across a feature
   edge is exponentially suppressed. Unlike plain Laplacian smoothing it
   does not round sharp edges.
3. Tolerances are then re-derived from the POST-smoothing sigma:
   ``fit_tolerance = max(cad_default, 4 sigma)``, ``accept_rms = 6 sigma``
   (no diagonal floor -- the floor exists to forgive chord sag, which a
   fine scan tessellation does not have), and a segment needs at least
   10 faces to be fit at all: segments under that cannot carry
   overdetermined evidence about their surface.

Activation (``scan="auto"``): noisy scans only. Three conditions, because
neither measurement alone is sound:

* ``n_faces >= 5000`` -- a CAD-exported part is sparser than a scan, and
  this floor rejects the low-poly coarse-tessellation false positives.
* ``sigma_raw >= 3e-4 * diag`` -- above any chord sag a dense tessellation
  of a PLANAR-dominated prismatic part produces.
* the smoothing-response gate: a second estimate AFTER smoothing must show
  ``sigma_after <= 0.85 * sigma_raw``. Vertex noise is local and one
  bilateral iteration removes a third of it or more; chord sag from dense
  fine tessellation of curved surfaces (a 96-section torus boss measures
  sigma ~ its sag: the false positive this gate exists to reject) barely
  moves, because the operator does not attack true curvature in one
  iteration. When the ratio gate rejects, the pipeline runs unsmoothed on
  the original mesh, exactly as if the profile had never existed.

Manual ``scan=True``/``scan="off"`` overrides exist; with ``"off"`` the
pipeline behaves exactly as before this module existed.
"""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial import cKDTree

__all__ = ["estimate_scan_noise", "smooth_scan",
           "MIN_SCAN_FACES", "NOISE_TRIGGER_FRACTION",
           "SMOOTH_RESPONSE_RATIO"]

#: vertices sampled for the noise estimate (kNN over the full vertex set,
#: so sample count only bounds the per-vertex work, not the tree build)
_SAMPLE_VERTICES = 4000
#: neighbours of the local plane fit; must exceed the 3 planar degrees of
#: freedom comfortably -- 12 leaves the dof correction below well-conditioned
_NEIGHBORHOOD = 12

#: auto scan mode engages only on meshes this dense: a CAD-exported part
#: is sparser than a scan, and the coarse-tessellation false positives the
#: sigma gate can produce (curvature sag misread as noise on faceted curved
#: CAD) live far below this floor
MIN_SCAN_FACES = 5000
#: sigma above this fraction of the bounding-box diagonal is scan noise:
#: it exceeds any chord sag a >=5000-face CAD tessellation of a prismatic
#: part can produce, while real scan noise sits at 1e-3 .. 1e-2 * diag
NOISE_TRIGGER_FRACTION = 3e-4
#: third activation gate: one bilateral iteration removes a third of real
#: vertex noise or more, but does not attack true curvature in a single
#: pass, so sigma must fall by at least this ratio when the noise is real
SMOOTH_RESPONSE_RATIO = 0.85


def estimate_scan_noise(mesh: trimesh.Trimesh, k: int = _NEIGHBORHOOD,
                        n_samples: int = _SAMPLE_VERTICES,
                        seed: int = 0) -> float:
    """Robust estimate of per-vertex position noise sigma, in mesh units.

    For each sampled vertex the ``k`` nearest vertices (including itself)
    are least-squares planed, and the mean absolute perpendicular offset
    of ALL k members from that plane is accumulated; the median over
    samples is returned, divided by ``sqrt(1 - 3/k)`` to undo the bias of
    fitting the plane through the very points that are measured.

    The median (not the mean) is the estimator statistic: noisy scans put
    their ENTIRE vertex population in the noise mode, while clean curved
    tessellations put only their curved-region vertices in a positive mode,
    so the median separates scan noise (positive) from clean parts (0 on
    planar-dominated meshes, small on curved ones) as sharply as possible.

    Deterministic for a fixed ``seed``. O(n log n) in the vertex count.
    """
    pts = np.asarray(mesh.vertices, dtype=float)
    n = len(pts)
    if n == 0:
        return 0.0
    k = int(min(k, n))
    if k < 3:
        return 0.0
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, n_samples, replace=False) if n > n_samples \
        else np.arange(n)
    _, nn = cKDTree(pts).query(pts[idx], k=k)
    nb = pts[nn]                                   # (m,k,3)
    centroid = nb.mean(axis=1)
    _, _, vt = np.linalg.svd(nb - centroid[:, None, :], full_matrices=False)
    normal = vt[:, -1]                             # least-variance direction
    offsets = np.abs(np.einsum("mkd,md->mk", nb - centroid[:, None, :], normal))
    per_vertex = np.sqrt(np.mean(offsets * offsets, axis=1))
    return float(np.median(per_vertex) / np.sqrt(max(1.0 - 3.0 / k, 1e-6)))


def smooth_scan(mesh: trimesh.Trimesh, iterations: int = 1,
                lam: float = 0.5) -> trimesh.Trimesh:
    """Bilateral Laplacian smoothing: feature-preserving denoising.

    Each iteration moves every vertex by ``lam`` times the weighted mean
    offset to its edge neighbours, the weights being
    ``exp(-(dnormal/tau)^2)`` on the per-vertex normal difference with
    ``tau`` at twice the median normal difference. Consequences:

    * a flat face is a fixed point of the operator -- noise riding on a
      plane converges fast without shrinking the plane;
    * across a sharp feature edge the normal difference is O(1) and the
      weight is exponentially small, so the two faces pull against almost
      nothing but their own side -- feature edges stay crisp;
    * curved surfaces drift slightly (their normal differences sit near
      the median). One or two iterations move this far under the scan
      noise scale; it is why the profile defaults to ONE iteration and
      measures sigma after smoothing.

    The input is never mutated; the returned mesh keeps faces, vertex
    count and winding, so face indices and watertightness are preserved.
    """
    out = mesh.copy()
    if iterations <= 0 or len(out.vertices) == 0:
        return out
    v = np.asarray(out.vertices, dtype=float)
    e = np.asarray(out.edges_unique)
    for _ in range(iterations):
        nrm = np.asarray(out.vertex_normals)
        dn = np.linalg.norm(nrm[e[:, 0]] - nrm[e[:, 1]], axis=1)
        tau = 2.0 * max(float(np.median(dn)), 1e-9)
        w = np.exp(-(dn / tau) ** 2)
        acc = np.zeros_like(v)
        den = np.zeros(len(v))
        for dst, src in ((0, 1), (1, 0)):
            np.add.at(acc, e[:, dst], w[:, None] * v[e[:, src]])
            np.add.at(den, e[:, dst], w)
        avg = np.where(den[:, None] > 0,
                       acc / np.maximum(den, 1e-12)[:, None], v)
        out = trimesh.Trimesh(vertices=v + lam * (avg - v),
                              faces=out.faces, process=False)
    return out
