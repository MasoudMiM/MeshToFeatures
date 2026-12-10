# SPDX-License-Identifier: LGPL-2.1-or-later
"""Headless end-to-end smoke test to run INSIDE FreeCAD's Python.

Usage (from the addon root):
    freecadcmd scripts/freecad_smoke_test.py
or on Windows:
    "C:/Program Files/FreeCAD 1.x/bin/FreeCADCmd.exe" scripts/freecad_smoke_test.py

It builds a native Part cylinder, tessellates it, runs the full
reconstruct -> snap -> plan -> emit pipeline, checks the results, and
saves a document you can open to inspect visually.
"""

import os as _os
import sys as _sys
if _os.environ.get("_MTF_SMOKE_DONE") == "1":
    # freecadcmd processes a .py argument as a MODULE IMPORT (loadModule)
    # and, only if that import raises, falls back to runFile() -- a second
    # execution of this file. Reaching the guard therefore means the first
    # execution raised; exit NON-zero so the failure cannot be swallowed
    # into a green run. The last [PASS] line above marks where it stopped.
    _sys.stderr.write("[smoke] second invocation reached: the first run "
                      "failed -- the last [PASS] line above marks where "
                      "it stopped\n")
    _sys.stderr.flush()
    _os._exit(1)
_os.environ["_MTF_SMOKE_DONE"] = "1"

import math
import os
import sys
import tempfile

ADDON_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if ADDON_ROOT not in sys.path:
    sys.path.insert(0, ADDON_ROOT)

import pkgutil  # noqa: E402
import freecad  # noqa: E402  (FreeCAD's own, or ours -- both pkgutil-style)
freecad.__path__ = pkgutil.extend_path(freecad.__path__, "freecad")

import FreeCAD as App  # noqa: E402
import Part  # noqa: E402

fails = []


def check(name, cond, info=""):
    status = "PASS" if cond else "FAIL"
    # flush=True: freecadcmd drops unflushed Python stdout when the script
    # ends via sys.exit(), so each check must reach the CI log immediately
    print(f"[{status}] {name}" + (f"  ({info})" if info else ""), flush=True)
    if not cond:
        fails.append(name)


# --- dependencies ----------------------------------------------------------
try:
    import numpy as np
    import scipy  # noqa: F401
    import trimesh
    check("python dependencies importable", True)
except ImportError as exc:
    check("python dependencies importable", False, str(exc))
    print("Install into FreeCAD's Python, e.g.: "
          f"'{sys.executable}' -m pip install numpy scipy trimesh",
          flush=True)
    sys.exit(1)

# regression check for the freecad namespace-shadowing bug: FreeCAD's own
# submodules must remain importable AFTER our addon's freecad/ dir is on the
# path (this is what broke STL import in v0.3.0)
try:
    from freecad import module_io  # noqa: F401
    check("freecad namespace merges (module_io importable)", True)
except ImportError as exc:
    check("freecad namespace merges (module_io importable)", False, str(exc))

try:
    from freecad.meshtofeatures_wb.core.pipeline import reconstruct  # noqa: E402
    from freecad.meshtofeatures_wb.core.snapping import snap_report  # noqa: E402
    from freecad.meshtofeatures_wb.core.emission import plan_patches  # noqa: E402
    from freecad.meshtofeatures_wb import emit  # noqa: E402
except Exception:  # noqa: BLE001
    # freecadcmd's import-failure fallback re-runs this file, where the
    # guard above would exit non-zero with no root cause; print it here.
    import traceback
    traceback.print_exc()
    print("[FAIL] addon import failed -- the smoke script must run from "
          "its repository location (it resolves the addon root from its "
          "own path: four levels above freecad/meshtofeatures_wb/scripts/)",
          flush=True)
    sys.exit(1)

# --- build & tessellate a known solid --------------------------------------
solid = Part.makeCylinder(10.0, 30.0)  # r=10, h=30, axis +Z at origin
verts, faces = solid.tessellate(0.05)
tm = trimesh.Trimesh(
    vertices=np.array([[v.x, v.y, v.z] for v in verts]),
    faces=np.array(faces), process=True)
check("tessellation is watertight", tm.is_watertight, f"{len(tm.faces)} faces")

# --- core pipeline ----------------------------------------------------------
report = reconstruct(tm)
check("kinds == cylinder + 2 planes",
      report.kinds() == ["cylinder", "plane", "plane"], str(report.kinds()))

result = snap_report(report)
cyls = result.report.by_kind("cylinder")
check("one cylinder after snapping", len(cyls) == 1)
if cyls:
    c = cyls[0].fit.primitive
    check("radius snapped to exactly 10.0", c.radius == 10.0, f"r={c.radius}")
    check("axis snapped to exactly +/-Z",
          abs(abs(float(c.axis[2])) - 1.0) < 1e-15, f"axis={c.axis}")
for a in result.actions:
    print(f"    [{a.kind}] {'OK ' if a.accepted else 'REJ'} {a.detail}")

# --- emission ----------------------------------------------------------------
patches = plan_patches(result.report)
check("one patch per surface", len(patches) == len(result.report.surfaces))

doc = App.newDocument("MeshToFeaturesSmoke")
group = emit.emit_report(doc, patches, result.actions, group_label="SmokeTest")
part_objs = [o for o in group.Group]
check("all patches emitted as Part features",
      len(part_objs) == len(patches), f"{len(part_objs)}/{len(patches)}")

areas_ok = True
for obj, spec in zip(part_objs, patches):
    if spec.kind == "cylinder":
        expected = 2 * math.pi * spec.primitive.radius * (spec.v_range[1] - spec.v_range[0])
        ok = abs(obj.Shape.Area - expected) / expected < 1e-6
        areas_ok &= ok
        check("cylinder face area matches 2*pi*r*h", ok,
              f"{obj.Shape.Area:.6f} vs {expected:.6f}")
    check(f"{obj.Label}: shape is valid", obj.Shape.isValid())

# --- plane-with-hole emission (annulus) ------------------------------------
washer = Part.makeCylinder(15.0, 4.0).cut(Part.makeCylinder(6.0, 4.0))
wv, wf = washer.tessellate(0.05)
wtm = trimesh.Trimesh(vertices=np.array([[v.x, v.y, v.z] for v in wv]),
                      faces=np.array(wf), process=True)
wrep = reconstruct(wtm)
wpatches = plan_patches(wrep)
plane_specs = [p for p in wpatches if p.kind == "plane"]
check("washer: two plane patches", len(plane_specs) == 2)
check("washer: each plane has one hole",
      all(len(p.holes) == 1 for p in plane_specs),
      str([len(p.holes) for p in plane_specs]))
wgroup = emit.emit_report(doc, wpatches, group_label="WasherTest")
expected_area = math.pi * (15.0**2 - 6.0**2)
for obj, spec in zip(wgroup.Group, wpatches):
    check(f"washer {obj.Label}: shape is valid", obj.Shape.isValid())
    if spec.kind == "plane":
        ok = abs(obj.Shape.Area - expected_area) / expected_area < 0.01
        check("washer plane area = pi(R^2 - r^2), hole excluded", ok,
              f"{obj.Shape.Area:.2f} vs {expected_area:.2f}")

# --- PartDesign rebuild (washer: base circle + through hole) ----------------
from freecad.meshtofeatures_wb.core.features import detect_features  # noqa: E402
from freecad.meshtofeatures_wb.core.patterns import detect_patterns  # noqa: E402
from freecad.meshtofeatures_wb.core.history import plan_history  # noqa: E402
from freecad.meshtofeatures_wb import build  # noqa: E402
wfeats = detect_features(wrep, wpatches)
wplan = plan_history(wrep, wfeats, detect_patterns(wfeats), wpatches)
body = build.build_body(doc, wplan, name="RebuiltWasher")
expected_vol = math.pi * (15.0**2 - 6.0**2) * 4.0
ok = abs(body.Shape.Volume - expected_vol) / expected_vol < 0.01
check("rebuilt washer body volume within 1%", ok,
      f"{body.Shape.Volume:.2f} vs {expected_vol:.2f}")
check("rebuilt body shape is valid", body.Shape.isValid())

# --- STEP export of the rebuilt deliverable (quick win) ---------------------
from freecad.meshtofeatures_wb import export as mtf_export  # noqa: E402
_step_path = os.path.join(tempfile.gettempdir(), "mtf_smoke_rebuilt.step")
check("export selection: the rebuilt body is exportable",
      mtf_export.select_exportable([body]) == [body])
check("export filename: safe default derived from the label",
      mtf_export.step_filename(body.Label) == "RebuiltWasher.step")
try:
    if os.path.exists(_step_path):
        os.remove(_step_path)
    mtf_export.export_step([body], _step_path)
    _shp = Part.read(_step_path)
    _ok = abs(_shp.Volume - body.Shape.Volume) / body.Shape.Volume < 1e-3
    check("STEP round-trip: volume within 0.1%", _ok,
          f"{_shp.Volume:.2f} vs {body.Shape.Volume:.2f}")
    check("STEP round-trip: valid shape", _shp.isValid())
except Exception as _exc:  # noqa: BLE001
    check("STEP export runs", False, str(_exc))
finally:
    if os.path.exists(_step_path):
        os.remove(_step_path)

# --- PartDesign Hole feature (counterbored plate) ---------------------------
cb_solid = Part.makeBox(40, 30, 5, App.Vector(-20, -15, 0)) \
    .cut(Part.makeCylinder(4.0, 50, App.Vector(0, 0, -20))) \
    .cut(Part.makeCylinder(6.0, 2.0, App.Vector(0, 0, 3.0)))
cv, cf = cb_solid.tessellate(0.05)
ctm = trimesh.Trimesh(vertices=np.array([[v.x, v.y, v.z] for v in cv]),
                      faces=np.array(cf), process=True)
crep = snap_report(reconstruct(ctm)).report
cpatches = plan_patches(crep)
cfeats = detect_features(crep, cpatches)
cplan = plan_history(crep, cfeats, detect_patterns(cfeats), cpatches)
cbody = build.build_body(doc, cplan, name="RebuiltCounterbore")
check("counterbore body uses a PartDesign::Hole feature",
      any(o.TypeId == "PartDesign::Hole" for o in cbody.Group))
check("counterbore body volume within 1%",
      abs(cbody.Shape.Volume - cb_solid.Volume) / cb_solid.Volume < 0.01,
      f"{cbody.Shape.Volume:.2f} vs {cb_solid.Volume:.2f}")
check("counterbore body shape is valid", cbody.Shape.isValid())

# --- per-feature deviation report (phase 3) ----------------------------------
# build_body must attach one report row per planned feature -- the trust
# table shown in the Report view; never a silent partial table.
freq = getattr(cplan, "feature_report", None) or []
_planned = (1 + len(cplan.pads) + len(cplan.pockets) + len(cplan.holes)
            + len(cplan.cross_holes) + len(cplan.cones) + len(cplan.spheres)
            + len(cplan.tori) + len(cplan.fillets) + len(cplan.chamfers))
check("feature report has one row per planned feature",
      len(freq) == _planned + len(cplan.unplanned) + len(cplan.undressable),
      f"{len(freq)} rows for {_planned} planned")
check("feature report all-clean: every executed feature rebuilt",
      all(r.status == "rebuilt" for r in freq))

# --- PartDesign Hole feature (countersunk plate) ----------------------------
# drill (d5) through a 5 mm plate with a 90 deg countersink to d10 at the top
cs_solid = Part.makeBox(40, 30, 5, App.Vector(-20, -15, 0)) \
    .cut(Part.makeCylinder(2.5, 50, App.Vector(0, 0, -20))) \
    .cut(Part.makeCone(2.5, 5.0, 2.5, App.Vector(0, 0, 2.5)))
csv, csf = cs_solid.tessellate(0.05)
cstm = trimesh.Trimesh(vertices=np.array([[v.x, v.y, v.z] for v in csv]),
                       faces=np.array(csf), process=True)
csrep = snap_report(reconstruct(cstm)).report
cspatches = plan_patches(csrep)
csfeats = detect_features(csrep, cspatches)
csplan = plan_history(csrep, csfeats, detect_patterns(csfeats), cspatches)
cscount = [h for h in csplan.holes if h.countersink_diameter]
check("countersink plan found a countersunk hole", len(cscount) >= 1,
      f"{len(cscount)} countersunk of {len(csplan.holes)} holes")
csbody = build.build_body(doc, csplan, name="RebuiltCountersink")
check("countersink body uses a PartDesign::Hole feature",
      any(o.TypeId == "PartDesign::Hole" for o in csbody.Group))
check("countersink body volume within 2%",
      abs(csbody.Shape.Volume - cs_solid.Volume) / cs_solid.Volume < 0.02,
      f"{csbody.Shape.Volume:.2f} vs {cs_solid.Volume:.2f}")
check("countersink body shape is valid", csbody.Shape.isValid())

# --- PartDesign Hole feature (counterdrilled plate) -------------------------
# drill (d5) through a 14 mm plate, a 90 deg taper opening out to d10, then a
# 3 mm deep d10 bore up to the top face: HoleCutType = Counterdrill. There is
# NO annular shoulder here -- the bore wall runs straight into the cone.
cd_solid = Part.makeBox(40, 30, 14, App.Vector(-20, -15, 0)) \
    .cut(Part.makeCylinder(2.5, 60, App.Vector(0, 0, -20))) \
    .cut(Part.makeCone(2.5, 5.0, 2.5, App.Vector(0, 0, 8.5))) \
    .cut(Part.makeCylinder(5.0, 3.5, App.Vector(0, 0, 11.0)))
cdv, cdf = cd_solid.tessellate(0.05)
cdtm = trimesh.Trimesh(vertices=np.array([[v.x, v.y, v.z] for v in cdv]),
                       faces=np.array(cdf), process=True)
cdrep = snap_report(reconstruct(cdtm)).report
cdpatches = plan_patches(cdrep)
cdfeats = detect_features(cdrep, cdpatches)
cdplan = plan_history(cdrep, cdfeats, detect_patterns(cdfeats), cdpatches)
cdcount = [h for h in cdplan.holes
           if h.countersink_diameter and h.counterbore_diameter]
check("counterdrill plan found a counterdrilled hole", len(cdcount) == 1,
      f"{len(cdcount)} counterdrilled of {len(cdplan.holes)} holes")
check("counterdrill did not leave a spurious bore hole",
      len(cdplan.holes) == 1, f"{len(cdplan.holes)} holes planned")
if cdcount:
    from freecad.meshtofeatures_wb.core.history import hole_op_properties
    cdprops = hole_op_properties(cdcount[0])
    check("counterdrill maps to HoleCutType Counterdrill",
          cdprops["HoleCutType"] == "Counterdrill", cdprops["HoleCutType"])
    check("counterdrill bore diameter ~10",
          abs(cdprops["HoleCutDiameter"] - 10.0) < 0.3,
          f"{cdprops['HoleCutDiameter']:.3f}")
    check("counterdrill cut depth is the CYLINDRICAL part (~3)",
          abs(cdprops["HoleCutDepth"] - 3.0) < 0.3,
          f"{cdprops['HoleCutDepth']:.3f}")
cdbody = build.build_body(doc, cdplan, name="RebuiltCounterdrill")
cdholes = [o for o in cdbody.Group if o.TypeId == "PartDesign::Hole"]
check("counterdrill body uses a PartDesign::Hole feature", bool(cdholes))
# the enum string must be one OCC/PartDesign actually accepts -- if FreeCAD
# rejected "Counterdrill" the property would still read its previous value
check("PartDesign::Hole accepted the Counterdrill cut type",
      any(getattr(o, "HoleCutType", "") == "Counterdrill" for o in cdholes),
      ", ".join(str(getattr(o, "HoleCutType", "?")) for o in cdholes))
check("counterdrill body volume within 2%",
      abs(cdbody.Shape.Volume - cd_solid.Volume) / cd_solid.Volume < 0.02,
      f"{cdbody.Shape.Volume:.2f} vs {cd_solid.Volume:.2f}")
check("counterdrill body shape is valid", cdbody.Shape.isValid())

# --- standalone conical pocket (SubtractiveCone primitive) ------------------
# an r8 -> r3 truncated conical recess, 5 mm deep, in a 12 mm plate
cp_solid = Part.makeBox(50, 40, 12, App.Vector(-25, -20, 0)) \
    .cut(Part.makeCone(3.0, 8.0, 5.0, App.Vector(0, 0, 7.0)))
cpv, cpf = cp_solid.tessellate(0.05)
cptm = trimesh.Trimesh(vertices=np.array([[v.x, v.y, v.z] for v in cpv]),
                       faces=np.array(cpf), process=True)
cprep = snap_report(reconstruct(cptm)).report
cppatches = plan_patches(cprep)
cpfeats = detect_features(cprep, cppatches)
cpplan = plan_history(cprep, cpfeats, detect_patterns(cpfeats), cppatches)
check("conical pocket planned as a ConeOp", len(cpplan.cones) == 1,
      f"{len(cpplan.cones)} cones, {len(cpplan.pockets)} pockets")
check("conical pocket did not also emit a terrace pocket",
      cpplan.pockets == [], f"{len(cpplan.pockets)} pockets")
if cpplan.cones:
    _c = cpplan.cones[0]
    check("conical pocket radii recovered",
          abs(_c.r_mouth - 8.0) < 0.2 and abs(_c.r_far - 3.0) < 0.2,
          f"r_mouth {_c.r_mouth:.3f}, r_far {_c.r_far:.3f}")
cpbody = build.build_body(doc, cpplan, name="RebuiltConicalPocket")
check("conical pocket body uses a SubtractiveCone primitive",
      any(o.TypeId == "PartDesign::SubtractiveCone" for o in cpbody.Group),
      ", ".join(sorted({o.TypeId.split("::")[-1] for o in cpbody.Group})))
check("conical pocket body volume within 2%",
      abs(cpbody.Shape.Volume - cp_solid.Volume) / cp_solid.Volume < 0.02,
      f"{cpbody.Shape.Volume:.2f} vs {cp_solid.Volume:.2f}")
check("conical pocket body shape is valid", cpbody.Shape.isValid())

# --- BOTTOM-face countersink: the pocket-fallback taper ---------------------
# A countersink that opens on the bottom face cannot use PartDesign::Hole
# (flipped sketches misbehave), so the executor falls back to pockets. That
# path cut cylinders only and silently dropped the cone; it now cuts the
# taper as a SubtractiveCone. The volume check is what verifies it -- a cone
# built the wrong way round would remove visibly the wrong amount.
bcs_solid = Part.makeBox(40, 30, 5, App.Vector(-20, -15, 0)) \
    .cut(Part.makeCylinder(2.5, 50, App.Vector(0, 0, -20))) \
    .cut(Part.makeCone(5.0, 2.5, 2.5, App.Vector(0, 0, 0)))
bcsv, bcsf = bcs_solid.tessellate(0.05)
bcstm = trimesh.Trimesh(vertices=np.array([[v.x, v.y, v.z] for v in bcsv]),
                        faces=np.array(bcsf), process=True)
bcsrep = snap_report(reconstruct(bcstm)).report
bcspatches = plan_patches(bcsrep)
bcsfeats = detect_features(bcsrep, bcspatches)
bcsplan = plan_history(bcsrep, bcsfeats, detect_patterns(bcsfeats),
                       bcspatches)
bcsholes = [h for h in bcsplan.holes if h.countersink_diameter]
check("bottom countersink planned from the bottom face",
      bool(bcsholes) and bcsholes[0].from_top is False,
      f"{len(bcsholes)} countersunk holes")
bcsbody = build.build_body(doc, bcsplan, name="RebuiltBottomCountersink")
check("bottom countersink cut its taper as a SubtractiveCone",
      any(o.TypeId == "PartDesign::SubtractiveCone" for o in bcsbody.Group),
      ", ".join(sorted({o.TypeId.split("::")[-1] for o in bcsbody.Group})))
check("bottom countersink body volume within 2%",
      abs(bcsbody.Shape.Volume - bcs_solid.Volume) / bcs_solid.Volume < 0.02,
      f"{bcsbody.Shape.Volume:.2f} vs {bcs_solid.Volume:.2f}")
check("bottom countersink body shape is valid", bcsbody.Shape.isValid())

# --- regression: bottom-side hole fallback must not delete the terrace ------
# Issue #5's bracket had BOTH a recess (terrace pocket) and a bottom-face
# countersink. The hole's pocket-fallback cleanup used `'op' in dir()`, which
# saw `op` leaked from the pocket loop and deleted the terrace pocket instead
# of the (never-created) Hole -- the rebuilt body lost its recess cut and
# ballooned ~3x. Guard: with a terrace AND a bottom-side hole present, the
# terrace pocket must survive and the volume must match.
tb_solid = Part.makeBox(40, 30, 14, App.Vector(-20, -15, 0)) \
    .cut(Part.makeBox(20, 15, 5, App.Vector(-10, -7.5, 9))) \
    .cut(Part.makeCylinder(2.5, 50, App.Vector(12, 10, -20))) \
    .cut(Part.makeCone(5.0, 2.5, 2.5, App.Vector(12, 10, 0)))
tbv, tbf = tb_solid.tessellate(0.05)
tbtm = trimesh.Trimesh(vertices=np.array([[v.x, v.y, v.z] for v in tbv]),
                       faces=np.array(tbf), process=True)
tbrep = snap_report(reconstruct(tbtm)).report
tbpatches = plan_patches(tbrep)
tbfeats = detect_features(tbrep, tbpatches)
tbplan = plan_history(tbrep, tbfeats, detect_patterns(tbfeats), tbpatches)
check("terrace+bottom-hole plan has a pocket and a bottom-side hole",
      len(tbplan.pockets) >= 1
      and any(h.countersink_diameter and not h.from_top
              for h in tbplan.holes),
      f"{len(tbplan.pockets)} pockets, "
      f"{sum(1 for h in tbplan.holes if h.countersink_diameter)} csink holes")
tbbody = build.build_body(doc, tbplan, name="RebuiltTerraceBottomHole")
check("terrace pocket survives the bottom-hole fallback",
      any(o.TypeId == "PartDesign::Pocket" for o in tbbody.Group),
      ", ".join(sorted({o.TypeId.split("::")[-1] for o in tbbody.Group})))
check("terrace+bottom-hole body volume within 2%",
      abs(tbbody.Shape.Volume - tb_solid.Volume) / tb_solid.Volume < 0.02,
      f"{tbbody.Shape.Volume:.2f} vs {tb_solid.Volume:.2f}")
check("terrace+bottom-hole body shape is valid", tbbody.Shape.isValid())

# --- horizontal fillets rebuilt as PartDesign::Fillet ------------------------
fp = Part.makeBox(40, 30, 10, App.Vector(-20, -15, 0))
top_edges = [e for e in fp.Edges
             if abs(e.Vertexes[0].Z - 10) < 1e-6
             and abs(e.Vertexes[-1].Z - 10) < 1e-6
             and abs(e.Vertexes[0].X - e.Vertexes[-1].X) < 1e-6]
fp = fp.makeFillet(3.0, top_edges)          # fillet both long top edges
fv, ff = fp.tessellate(0.05)
ftm = trimesh.Trimesh(vertices=np.array([[v.x, v.y, v.z] for v in fv]),
                      faces=np.array(ff), process=True)
frep = snap_report(reconstruct(ftm)).report
fpatches = plan_patches(frep)
ffeats = detect_features(frep, fpatches)
fplan = plan_history(frep, ffeats, detect_patterns(ffeats), fpatches)
check("fillet plan carries 2 fillet ops", len(fplan.fillets) == 2,
      str(len(fplan.fillets)))
fbody = build.build_body(doc, fplan, name="RebuiltFilleted")
check("body contains PartDesign::Fillet features",
      sum(1 for o in fbody.Group if o.TypeId == "PartDesign::Fillet") == 2)
check("filleted body volume within 1%",
      abs(fbody.Shape.Volume - fp.Volume) / fp.Volume < 0.01,
      f"{fbody.Shape.Volume:.2f} vs {fp.Volume:.2f}")
check("filleted body shape is valid", fbody.Shape.isValid())

# --- chamfers rebuilt as PartDesign::Chamfer --------------------------------
cp = Part.makeBox(40, 30, 10, App.Vector(-20, -15, 0))
top_e = [e for e in cp.Edges
         if abs(e.Vertexes[0].Z - 10) < 1e-6
         and abs(e.Vertexes[-1].Z - 10) < 1e-6
         and abs(e.Vertexes[0].X - e.Vertexes[-1].X) < 1e-6]
cp = cp.makeChamfer(2.0, top_e)
cv2, cf2 = cp.tessellate(0.05)
cptm = trimesh.Trimesh(vertices=np.array([[v.x, v.y, v.z] for v in cv2]),
                       faces=np.array(cf2), process=True)
cprep = snap_report(reconstruct(cptm)).report
cppat = plan_patches(cprep)
cpfeats = detect_features(cprep, cppat)
cpplan = plan_history(cprep, cpfeats, detect_patterns(cpfeats), cppat)
check("chamfer plan carries 2 chamfer ops", len(cpplan.chamfers) == 2,
      str(len(cpplan.chamfers)))
cpbody = build.build_body(doc, cpplan, name="RebuiltChamfered")
check("body contains PartDesign::Chamfer features",
      sum(1 for o in cpbody.Group if o.TypeId == "PartDesign::Chamfer") == 2)
check("chamfered body volume within 1%",
      abs(cpbody.Shape.Volume - cp.Volume) / cp.Volume < 0.01,
      f"{cpbody.Shape.Volume:.2f} vs {cp.Volume:.2f}")

# --- cross-axis hole rebuilt as midplane through-all pocket ------------------
xs = Part.makeBox(40, 30, 10, App.Vector(-20, -15, 0)) \
    .cut(Part.makeCylinder(3.0, 80, App.Vector(-40, 0, 5), App.Vector(1, 0, 0)))
xv, xf = xs.tessellate(0.05)
xtm = trimesh.Trimesh(vertices=np.array([[v.x, v.y, v.z] for v in xv]),
                      faces=np.array(xf), process=True)
xrep = snap_report(reconstruct(xtm)).report
xpat = plan_patches(xrep)
xfeats = detect_features(xrep, xpat)
xplan = plan_history(xrep, xfeats, detect_patterns(xfeats), xpat)
check("cross-hole plan carries 1 op", len(xplan.cross_holes) == 1,
      str(len(xplan.cross_holes)))
xbody = build.build_body(doc, xplan, name="RebuiltCrossHole")
check("cross-hole body volume within 1%",
      abs(xbody.Shape.Volume - xs.Volume) / xs.Volume < 0.01,
      f"{xbody.Shape.Volume:.2f} vs {xs.Volume:.2f}")
check("cross-hole body shape is valid", xbody.Shape.isValid())

# --- BLIND cross-axis hole rebuilt as a one-sided Length pocket --------------
# a d6 hole entering the -x face, drilled 25 mm in (blind, floors inside)
bxs = Part.makeBox(40, 30, 10, App.Vector(-20, -15, 0)) \
    .cut(Part.makeCylinder(3.0, 25, App.Vector(-20, 0, 5), App.Vector(1, 0, 0)))
bxv, bxf = bxs.tessellate(0.05)
bxtm = trimesh.Trimesh(vertices=np.array([[v.x, v.y, v.z] for v in bxv]),
                       faces=np.array(bxf), process=True)
bxrep = snap_report(reconstruct(bxtm)).report
bxpat = plan_patches(bxrep)
bxfeats = detect_features(bxrep, bxpat)
bxplan = plan_history(bxrep, bxfeats, detect_patterns(bxfeats), bxpat)
bxblind = [c for c in bxplan.cross_holes if not c.through]
check("blind cross-hole plan carries 1 blind op", len(bxblind) == 1,
      f"{len(bxblind)} blind of {len(bxplan.cross_holes)} cross-holes")
bxbody = build.build_body(doc, bxplan, name="RebuiltBlindCrossHole")
check("blind cross-hole body volume within 2%",
      abs(bxbody.Shape.Volume - bxs.Volume) / bxs.Volume < 0.02,
      f"{bxbody.Shape.Volume:.2f} vs {bxs.Volume:.2f}")
check("blind cross-hole body shape is valid", bxbody.Shape.isValid())

# --- multi-level step part: exercises from-bottom/from-top pocket sides ------
sp = Part.makeBox(40, 30, 6, App.Vector(-20, -15, 0)) \
    .fuse(Part.makeBox(16, 10, 4, App.Vector(-8, -5, 6))).removeSplitter()
sv, sf = sp.tessellate(0.05)
sptm = trimesh.Trimesh(vertices=np.array([[v.x, v.y, v.z] for v in sv]),
                       faces=np.array(sf), process=True)
sprep = snap_report(reconstruct(sptm)).report
sppat = plan_patches(sprep)
spfeats = detect_features(sprep, sppat)
spplan = plan_history(sprep, spfeats, detect_patterns(spfeats), sppat)
check("step plan carries 1 step", len(spplan.step_labels) == 1,
      str(spplan.step_labels))
spbody = build.build_body(doc, spplan, name="RebuiltStep")
check("step body volume within 1%",
      abs(spbody.Shape.Volume - sp.Volume) / sp.Volume < 0.01,
      f"{spbody.Shape.Volume:.2f} vs {sp.Volume:.2f}")
check("step body shape is valid", spbody.Shape.isValid())

# --- lateral pad: rectangular flange protruding off the -y wall ------------
# design note 36: base 40x30x10 with a full-width flange y[-20,-15] z[3,8].
fl = Part.makeBox(40, 30, 10, App.Vector(-20, -15, 0)) \
    .fuse(Part.makeBox(40, 5, 5, App.Vector(-20, -20, 3))).removeSplitter()
flv, flf = fl.tessellate(0.05)
fltm = trimesh.Trimesh(vertices=np.array([[v.x, v.y, v.z] for v in flv]),
                       faces=np.array(flf), process=True)
flrep = snap_report(reconstruct(fltm)).report
flpat = plan_patches(flrep)
flfeats = detect_features(flrep, flpat)
flplan = plan_history(flrep, flfeats, detect_patterns(flfeats), flpat)
n_lateral = sum(1 for p in flplan.pads if getattr(p, "axis", None) is not None)
check("flange plan carries 1 lateral pad", n_lateral == 1, str(n_lateral))
flbody = build.build_body(doc, flplan, name="RebuiltFlange")
check("flange body volume within 1%",
      abs(flbody.Shape.Volume - fl.Volume) / fl.Volume < 0.01,
      f"{flbody.Shape.Volume:.2f} vs {fl.Volume:.2f}")
check("flange body shape is valid", flbody.Shape.isValid())

# --- two lugs on one side: multiple lateral pads must not bridge the gap ----
tl = Part.makeBox(40, 30, 10, App.Vector(-20, -15, 0)) \
    .fuse(Part.makeBox(10, 5, 5, App.Vector(-18, -20, 3))) \
    .fuse(Part.makeBox(10, 5, 5, App.Vector(8, -20, 3))).removeSplitter()
tlv, tlf = tl.tessellate(0.05)
tltm = trimesh.Trimesh(vertices=np.array([[v.x, v.y, v.z] for v in tlv]),
                       faces=np.array(tlf), process=True)
tlrep = snap_report(reconstruct(tltm)).report
tlpat = plan_patches(tlrep)
tlfeats = detect_features(tlrep, tlpat)
tlplan = plan_history(tlrep, tlfeats, detect_patterns(tlfeats), tlpat)
n_tl = sum(1 for p in tlplan.pads if getattr(p, "axis", None) is not None)
check("two-lug plan carries 2 lateral pads", n_tl == 2, str(n_tl))
tlbody = build.build_body(doc, tlplan, name="RebuiltTwoLug")
check("two-lug body volume within 1%",
      abs(tlbody.Shape.Volume - tl.Volume) / tl.Volume < 0.01,
      f"{tlbody.Shape.Volume:.2f} vs {tl.Volume:.2f}")
check("two-lug body shape is valid", tlbody.Shape.isValid())

# --- curved protrusions: horizontal cylinder -> circular lateral pad --------
# a peg boss (axis perpendicular to the wall) and a rounded rail (axis
# parallel to the wall); both become a circular lateral pad.
bs = Part.makeBox(40, 30, 10, App.Vector(-20, -15, 0)).fuse(
    Part.makeCylinder(3, 6, App.Vector(0, -15, 5), App.Vector(0, -1, 0))
).removeSplitter()
rl = Part.makeBox(40, 30, 10, App.Vector(-20, -15, 0)).fuse(
    Part.makeCylinder(3, 40, App.Vector(-20, -15, 5), App.Vector(1, 0, 0))
).removeSplitter()
for tag, solid in (("boss", bs), ("rail", rl)):
    sv, sf = solid.tessellate(0.02)
    tm = trimesh.Trimesh(vertices=np.array([[v.x, v.y, v.z] for v in sv]),
                         faces=np.array(sf), process=True)
    rep = snap_report(reconstruct(tm)).report
    pat = plan_patches(rep)
    fts = detect_features(rep, pat)
    pln = plan_history(rep, fts, detect_patterns(fts), pat)
    ncirc = sum(1 for p in pln.pads if getattr(p, "axis", None) is not None)
    check(f"{tag} plan carries a circular lateral pad", ncirc == 1, str(ncirc))
    body = build.build_body(doc, pln, name=f"Rebuilt{tag.capitalize()}")
    check(f"{tag} body volume within 1%",
          abs(body.Shape.Volume - solid.Volume) / solid.Volume < 0.01,
          f"{body.Shape.Volume:.2f} vs {solid.Volume:.2f}")
    check(f"{tag} body shape is valid", body.Shape.isValid())

import math as _math
# --- frame/ring base: an octagonal through-opening the base must carry ------
_oct = [App.Vector(12 * _math.cos(i * _math.pi / 4),
                   12 * _math.sin(i * _math.pi / 4), -5) for i in range(8)]
_prism = Part.Face(Part.makePolygon(_oct + [_oct[0]])).extrude(
    App.Vector(0, 0, 20))
frm = Part.makeBox(40, 40, 10, App.Vector(-20, -20, 0)).cut(_prism)
fmv, fmf = frm.tessellate(0.02)
fmtm = trimesh.Trimesh(vertices=np.array([[v.x, v.y, v.z] for v in fmv]),
                       faces=np.array(fmf), process=True)
fmrep = snap_report(reconstruct(fmtm)).report
fmpat = plan_patches(fmrep)
fmfeats = detect_features(fmrep, fmpat)
fmplan = plan_history(fmrep, fmfeats, detect_patterns(fmfeats), fmpat)
check("frame plan carries a base through-hole",
      len(getattr(fmplan.base, "hole_profiles", [])) == 1,
      str(len(getattr(fmplan.base, "hole_profiles", []))))
fmbody = build.build_body(doc, fmplan, name="RebuiltFrame")
check("frame body volume within 3%",
      abs(fmbody.Shape.Volume - frm.Volume) / frm.Volume < 0.03,
      f"{fmbody.Shape.Volume:.2f} vs {frm.Volume:.2f}")
check("frame body shape is valid", fmbody.Shape.isValid())

# --- from-bottom counterbored holes: ThroughAll cuts the wrong way on a
#     flipped (from-bottom) sketch, so a Length cut through the base is used --
cbp = Part.makeBox(40, 30, 10, App.Vector(-20, -15, 0))
for cx, cy in [(-8, 0), (8, 0)]:
    cbp = cbp.cut(Part.makeCylinder(2.0, 40, App.Vector(cx, cy, -15)))   # through
    cbp = cbp.cut(Part.makeCylinder(4.0, 3.0, App.Vector(cx, cy, 7)))    # cbore @ top
cbp.rotate(App.Vector(0, 0, 0), App.Vector(1, 0, 0), 180)   # cbore face -> bottom
cbv, cbf = cbp.tessellate(0.05)
cbtm = trimesh.Trimesh(vertices=np.array([[v.x, v.y, v.z] for v in cbv]),
                       faces=np.array(cbf), process=True)
cbrep = snap_report(reconstruct(cbtm)).report
cbpat = plan_patches(cbrep)
cbfeats = detect_features(cbrep, cbpat)
cbplan = plan_history(cbrep, cbfeats, detect_patterns(cbfeats), cbpat)
cbholes = [h for h in cbplan.holes if h.counterbore_diameter]
check("cbore plan found a counterbored hole", len(cbholes) >= 1,
      f"{len(cbholes)} cbore holes")
check("cbore hole is from-bottom (the path that failed)",
      bool(cbholes) and not cbholes[0].from_top,
      f"from_top={cbholes[0].from_top if cbholes else '?'}")
cbbody = build.build_body(doc, cbplan, name="RebuiltCBoreBottom")
check("cbore body volume within 5% (holes+counterbores actually cut)",
      abs(cbbody.Shape.Volume - cbp.Volume) / cbp.Volume < 0.05,
      f"{cbbody.Shape.Volume:.2f} vs {cbp.Volume:.2f}")
check("cbore body shape is valid", cbbody.Shape.isValid())

# --- tapered boss (AdditiveCone primitive) --------------------------------
# an r9 -> r5 truncated tapered boss (a conical stud) 6 mm tall on a 10 mm
# plate: additive material standing on the top face. Rebuilt as a
# PartDesign::AdditiveCone -- base (r9) on the face, tip (r5) exact. The
# volume check is what verifies it: a boss built the wrong way round (a
# straight r5 cylinder, or a subtractive cut into the plate) is visibly off.
tbo_solid = Part.makeBox(50, 40, 10, App.Vector(-25, -20, 0)) \
    .fuse(Part.makeCone(9.0, 5.0, 6.0, App.Vector(0, 0, 10.0)))
tbv, tbf = tbo_solid.tessellate(0.05)
tbotm = trimesh.Trimesh(vertices=np.array([[v.x, v.y, v.z] for v in tbv]),
                        faces=np.array(tbf), process=True)
tbrep = snap_report(reconstruct(tbotm)).report
tbp = plan_patches(tbrep)
tbfeats = detect_features(tbrep, tbp)
tbplan = plan_history(tbrep, tbfeats, detect_patterns(tbfeats), tbp)
tbocones = [c for c in tbplan.cones if c.additive]
check("tapered boss planned as an additive ConeOp", len(tbocones) == 1,
      f"{len(tbplan.cones)} cones, {len(tbplan.pockets)} pockets")
check("tapered boss did not also emit a terrace pocket",
      tbplan.pockets == [], f"{len(tbplan.pockets)} pockets")
if tbocones:
    _c = tbocones[0]
    check("tapered boss radii recovered",
          abs(_c.r_mouth - 9.0) < 0.2 and abs(_c.r_far - 5.0) < 0.2,
          f"r_mouth {_c.r_mouth:.3f}, r_far {_c.r_far:.3f}")
tbo_body = build.build_body(doc, tbplan, name="RebuiltTaperedBoss")
check("tapered boss body uses an AdditiveCone primitive",
      any(o.TypeId == "PartDesign::AdditiveCone" for o in tbo_body.Group),
      ", ".join(sorted({o.TypeId.split("::")[-1] for o in tbo_body.Group})))
check("tapered boss body volume within 2%",
      abs(tbo_body.Shape.Volume - tbo_solid.Volume) / tbo_solid.Volume < 0.02,
      f"{tbo_body.Shape.Volume:.2f} vs {tbo_solid.Volume:.2f}")
check("tapered boss body shape is valid", tbo_body.Shape.isValid())

# --- spherical dome (Revolution primitive) --------------------------------
# an r10 sphere whose rim (r8) sits on the top face of a 10 mm plate: a
# convex spherical cap (dome) 4 mm tall (R - a_lo, a_lo = sqrt(R^2 - 8^2) = 6).
# Rebuilt as a PartDesign::Revolution of a circular-arc profile -- PartDesign
# has no sphere primitive. The volume check is what verifies it: a dome built
# the wrong way round (a straight r8 pad, or a subtractive cut) is visibly off.
_dome_sphere = Part.makeSphere(10.0, App.Vector(0, 0, 4.0))   # centre z=4
_dome_cap = _dome_sphere.common(
    Part.makeBox(100, 100, 50, App.Vector(-50, -50, 10.0)))   # z >= 10
dome_solid = Part.makeBox(50, 40, 10, App.Vector(-25, -20, 0)) \
    .fuse(_dome_cap).removeSplitter()
dv, df = dome_solid.tessellate(0.05)
dometm = trimesh.Trimesh(vertices=np.array([[v.x, v.y, v.z] for v in dv]),
                         faces=np.array(df), process=True)
dorep = snap_report(reconstruct(dometm)).report
dop = plan_patches(dorep)
dofeats = detect_features(dorep, dop)
doplan = plan_history(dorep, dofeats, detect_patterns(dofeats), dop)
dospheres = [s for s in doplan.spheres if s.additive]
check("dome planned as an additive SphereOp", len(dospheres) == 1,
      f"{len(doplan.spheres)} spheres, {len(doplan.pads)} pads")
check("dome did not also emit a terrace pad",
      doplan.pads == [], f"{len(doplan.pads)} pads")
if dospheres:
    _s = dospheres[0]
    check("dome radii recovered",
          abs(_s.radius - 10.0) < 0.2 and abs(_s.rim_radius - 8.0) < 0.2,
          f"R {_s.radius:.3f}, rim {_s.rim_radius:.3f}")
dome_body = build.build_body(doc, doplan, name="RebuiltDome")
check("dome body uses a Revolution feature",
      any(o.TypeId == "PartDesign::Revolution" for o in dome_body.Group),
      ", ".join(sorted({o.TypeId.split("::")[-1] for o in dome_body.Group})))
check("dome body volume within 2%",
      abs(dome_body.Shape.Volume - dome_solid.Volume) / dome_solid.Volume < 0.02,
      f"{dome_body.Shape.Volume:.2f} vs {dome_solid.Volume:.2f}")
check("dome body shape is valid", dome_body.Shape.isValid())

# --- spherical socket (Groove primitive) ----------------------------------
# the concave mirror: an r10 sphere whose rim (r8) opens at the top face, cut
# 4 mm down into the plate to a smooth bottom. Rebuilt as a
# PartDesign::Groove (subtractive revolution) of a circular-arc profile.
_seat_sphere = Part.makeSphere(10.0, App.Vector(0, 0, 16.0))   # centre z=16
_seat_cap = _seat_sphere.common(
    Part.makeBox(100, 100, 50, App.Vector(-50, -50, -40.0)))   # z <= 10
seat_solid = Part.makeBox(50, 40, 10, App.Vector(-25, -20, 0)) \
    .cut(_seat_cap)
sv, sf = seat_solid.tessellate(0.05)
seattm = trimesh.Trimesh(vertices=np.array([[v.x, v.y, v.z] for v in sv]),
                         faces=np.array(sf), process=True)
seatrep = snap_report(reconstruct(seattm)).report
seatp = plan_patches(seatrep)
seatfeats = detect_features(seatrep, seatp)
seatplan = plan_history(seatrep, seatfeats, detect_patterns(seatfeats), seatp)
seatspheres = [s for s in seatplan.spheres if not s.additive]
check("socket planned as a subtractive SphereOp", len(seatspheres) == 1,
      f"{len(seatplan.spheres)} spheres, {len(seatplan.pockets)} pockets")
if seatspheres:
    _s = seatspheres[0]
    check("socket radii recovered",
          abs(_s.radius - 10.0) < 0.2 and abs(_s.rim_radius - 8.0) < 0.2,
          f"R {_s.radius:.3f}, rim {_s.rim_radius:.3f}")
seat_body = build.build_body(doc, seatplan, name="RebuiltSocket")
check("socket body uses a Groove feature",
      any(o.TypeId == "PartDesign::Groove" for o in seat_body.Group),
      ", ".join(sorted({o.TypeId.split("::")[-1] for o in seat_body.Group})))
check("socket body volume within 2%",
      abs(seat_body.Shape.Volume - seat_solid.Volume) / seat_solid.Volume < 0.02,
      f"{seat_body.Shape.Volume:.2f} vs {seat_solid.Volume:.2f}")
check("socket body shape is valid", seat_body.Shape.isValid())

# --- rounded ring boss (Revolution primitive) -----------------------------
# a full-revolution ring band (major R=10, minor r=3) standing on the top face
# of a 10 mm plate: the tube centre sits 2 mm above the face and the tube is
# sunk into the plate. Rebuilt as a PartDesign::Revolution of a circular-arc
# profile -- PartDesign has no torus primitive. The volume check verifies it: a
# band built the wrong way round (a straight-walled pad of the rim radius) is
# visibly off.
_ring_torus = Part.makeTorus(10.0, 3.0, App.Vector(0, 0, 12.0))   # tube z[9,15]
_ring_band = _ring_torus.common(
    Part.makeBox(100, 100, 50, App.Vector(-50, -50, 10.0)))       # z >= 10
ring_solid = Part.makeBox(50, 40, 10, App.Vector(-25, -20, 0)) \
    .fuse(_ring_band).removeSplitter()
rv, rf = ring_solid.tessellate(0.05)
ringtm = trimesh.Trimesh(vertices=np.array([[v.x, v.y, v.z] for v in rv]),
                         faces=np.array(rf), process=True)
ringrep = snap_report(reconstruct(ringtm)).report
ringp = plan_patches(ringrep)
ringfeats = detect_features(ringrep, ringp)
ringplan = plan_history(ringrep, ringfeats, detect_patterns(ringfeats), ringp)
ringtori = [t for t in ringplan.tori if t.additive]
check("ring boss planned as an additive TorusOp", len(ringtori) == 1,
      f"{len(ringplan.tori)} tori, {len(ringplan.pads)} pads")
check("ring boss did not also emit a terrace pad",
      ringplan.pads == [], f"{len(ringplan.pads)} pads")
if ringtori:
    _t = ringtori[0]
    check("ring boss radii recovered",
          abs(_t.major_radius - 10.0) < 0.2 and abs(_t.minor_radius - 3.0) < 0.2,
          f"R {_t.major_radius:.3f}, r {_t.minor_radius:.3f}")
ring_body = build.build_body(doc, ringplan, name="RebuiltRingBoss")
check("ring boss body uses a Revolution feature",
      any(o.TypeId == "PartDesign::Revolution" for o in ring_body.Group),
      ", ".join(sorted({o.TypeId.split("::")[-1] for o in ring_body.Group})))
check("ring boss body volume within 2%",
      abs(ring_body.Shape.Volume - ring_solid.Volume) / ring_solid.Volume < 0.02,
      f"{ring_body.Shape.Volume:.2f} vs {ring_solid.Volume:.2f}")
check("ring boss body shape is valid", ring_body.Shape.isValid())

# --- ring groove (Groove primitive) ---------------------------------------
# the concave mirror: a full-revolution ring band cut into the top face -- the
# tube centre sits 2 mm below the face, leaving an annular groove. Rebuilt as a
# PartDesign::Groove (subtractive revolution) of a circular-arc profile.
_seat_ring_torus = Part.makeTorus(10.0, 3.0, App.Vector(0, 0, 8.0))  # tube z[5,11]
_seat_ring_band = _seat_ring_torus.common(
    Part.makeBox(100, 100, 50, App.Vector(-50, -50, -40.0)))        # z <= 10
seat_ring_solid = Part.makeBox(50, 40, 10, App.Vector(-25, -20, 0)) \
    .cut(_seat_ring_band)
srv, srf = seat_ring_solid.tessellate(0.05)
seat_ring_tm = trimesh.Trimesh(
    vertices=np.array([[v.x, v.y, v.z] for v in srv]),
    faces=np.array(srf), process=True)
seat_ring_rep = snap_report(reconstruct(seat_ring_tm)).report
seat_ring_p = plan_patches(seat_ring_rep)
seat_ring_feats = detect_features(seat_ring_rep, seat_ring_p)
seat_ring_plan = plan_history(seat_ring_rep, seat_ring_feats,
                              detect_patterns(seat_ring_feats), seat_ring_p)
seat_ring_tori = [t for t in seat_ring_plan.tori if not t.additive]
check("ring groove planned as a subtractive TorusOp",
      len(seat_ring_tori) == 1,
      f"{len(seat_ring_plan.tori)} tori, {len(seat_ring_plan.pockets)} pockets")
if seat_ring_tori:
    _t = seat_ring_tori[0]
    check("ring groove radii recovered",
          abs(_t.major_radius - 10.0) < 0.2 and abs(_t.minor_radius - 3.0) < 0.2,
          f"R {_t.major_radius:.3f}, r {_t.minor_radius:.3f}")
seat_ring_body = build.build_body(doc, seat_ring_plan, name="RebuiltRingSeat")
check("ring groove body uses a Groove feature",
      any(o.TypeId == "PartDesign::Groove" for o in seat_ring_body.Group),
      ", ".join(sorted({o.TypeId.split("::")[-1] for o in seat_ring_body.Group})))
check("ring groove body volume within 2%",
      abs(seat_ring_body.Shape.Volume - seat_ring_solid.Volume)
      / seat_ring_solid.Volume < 0.02,
      f"{seat_ring_body.Shape.Volume:.2f} vs {seat_ring_solid.Volume:.2f}")
check("ring groove body shape is valid", seat_ring_body.Shape.isValid())

# --- deviation correction: freeform blends the feature tree cannot capture --
# issue #5's corner bracket rebuilds +25% over-volume parametrically (its
# diagonal band and base scoops fit no primitive); the correction pass
# intersects the body with the source mesh and fuses back the UNDER
# patches, closing the gap. Requires manifold3d (headless booleans).
_fixture = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "tests", "fixtures",
                        "Simple_Corner_Bracket.stl")
try:
    from freecad.meshtofeatures_wb.core.solidify import (
        add_corrections, boolean_engine_available)
except Exception:                                          # noqa: BLE001
    boolean_engine_available = lambda: False               # noqa: E731
if os.path.exists(_fixture) and boolean_engine_available():
    brm = trimesh.load(_fixture, force="mesh")
    brrep = snap_report(reconstruct(brm)).report
    brpat = plan_patches(brrep)
    brfeats = detect_features(brrep, brpat)
    brplan = plan_history(brrep, brfeats, detect_patterns(brfeats), brpat)
    brcorrs = add_corrections(brplan, brm)
    check("bracket deviation corrections computed", len(brcorrs) > 0,
          f"{len(brcorrs)} patches")
    brbody = build.build_body(doc, brplan, name="RebuiltBracket")
    brcorrected = doc.getObject("RebuiltBracket_Corrected") \
        or next((o for o in doc.Objects
                 if o.Label == "RebuiltBracket (corrected)"), None)
    check("bracket corrected shape exists", brcorrected is not None,
          str(brcorrected))
    if brcorrected is not None:
        brv = brcorrected.Shape.Volume
        check("bracket corrected volume within 2% of the mesh",
              abs(brv - brm.volume) / brm.volume < 0.02,
              f"{brv:.2f} vs {brm.volume:.2f}")
else:
    print("SKIP bracket deviation correction "
          "(fixture or manifold3d missing)")

out = os.path.join(tempfile.gettempdir(), "meshtofeatures_smoke.FCStd")
doc.saveAs(out)
print(f"\nDocument saved to: {out}  (open it in FreeCAD to inspect)",
      flush=True)

print("\n" + ("ALL CHECKS PASSED" if not fails else f"FAILED: {fails}"),
      flush=True)
sys.exit(0 if not fails else 1)
