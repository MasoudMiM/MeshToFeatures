# SPDX-License-Identifier: LGPL-2.1-or-later
"""GUI commands for the meshtofeatures workbench."""

from __future__ import annotations

import os

import FreeCAD as App  # type: ignore
import FreeCADGui as Gui  # type: ignore

_ICON_DIR = os.path.join(os.path.dirname(__file__), "resources")


def _missing_dependencies() -> list[str]:
    missing = []
    for name in ("numpy", "scipy", "trimesh", "shapely"):
        try:
            __import__(name)
        except ImportError:
            missing.append(name)
    return missing


def _selected_mesh_objects():
    return [
        o for o in Gui.Selection.getSelection()
        if getattr(o, "TypeId", "") == "Mesh::Feature"
    ]


def _run(snap: bool) -> None:
    missing = _missing_dependencies()
    if missing:
        App.Console.PrintError(
            "[meshtofeatures] missing Python packages: " + ", ".join(missing)
            + ". Install them into FreeCAD's Python, e.g.:\n"
            "    <FreeCAD python> -m pip install " + " ".join(missing)
            + "\n  (Flatpak: flatpak run --command=python3 org.freecad.FreeCAD"
            " -m pip install --user " + " ".join(missing) + ")\n"
            "  See README 'Dependencies' for details.\n")
        return

    if App.GuiUp:
        from . import ui
        for mesh_obj in _selected_mesh_objects():
            ui.run_async(mesh_obj, snap=snap, rebuild=False)
        return

    from .core.pipeline import reconstruct
    from .core.snapping import snap_report
    from .core.emission import plan_patches
    from .core.features import detect_features
    from .core.patterns import detect_patterns
    from . import emit

    doc = App.ActiveDocument or App.newDocument("Reconstruction")
    for mesh_obj in _selected_mesh_objects():
        App.Console.PrintMessage(f"[meshtofeatures] reconstructing '{mesh_obj.Label}'...\n")
        tm = emit.mesh_object_to_trimesh(mesh_obj)
        report = reconstruct(tm)
        actions = None
        if snap:
            result = snap_report(report)
            report, actions = result.report, result.actions
            for a in actions:
                status = "OK " if a.accepted else "REJECTED "
                App.Console.PrintMessage(f"[meshtofeatures]   [{a.kind}] {status}{a.detail}\n")
        patches = plan_patches(report)
        features = detect_features(report, patches)
        pats = detect_patterns(features)
        pattern_lines = [f"PATTERN: {p.description}" for p in pats.patterns]
        in_pattern = {id(m) for p in pats.patterns for m in p.members}
        feature_lines = [f"FEATURE: {f.description}" for f in features.features
                         if id(f) not in in_pattern]
        for line in pattern_lines + feature_lines:
            App.Console.PrintMessage(f"[meshtofeatures]   {line}\n")
        group = emit.emit_report(
            doc, patches, actions,
            group_label=f"Reconstruction of {mesh_obj.Label}",
            features=features, patterns=pats)
        App.Console.PrintMessage(
            f"[meshtofeatures] '{mesh_obj.Label}': {len(report.surfaces)} surfaces "
            f"recognized ({', '.join(report.kinds()) or 'none'}), "
            f"{len(report.unrecognized)} unrecognized, "
            f"coverage {report.coverage:.1%} -> group '{group.Label}'\n")
        if report.scan_applied:
            App.Console.PrintMessage(
                "[meshtofeatures] scan profile engaged: noise "
                f"sigma {report.noise_sigma:.4g}, denoised, tolerances "
                "noise-scaled\n")


class _BaseCommand:
    snap = True
    text = ""
    tooltip = ""
    icon = "meshtofeatures.svg"

    def GetResources(self):  # noqa: N802 (FreeCAD API)
        return {
            "Pixmap": os.path.join(_ICON_DIR, self.icon),
            "MenuText": self.text,
            "ToolTip": self.tooltip,
        }

    def IsActive(self):  # noqa: N802
        return bool(_selected_mesh_objects())

    def Activated(self):  # noqa: N802
        try:
            _run(snap=self.snap)
        except Exception as exc:  # noqa: BLE001 - report, never crash the GUI
            import traceback
            App.Console.PrintError(
                f"[meshtofeatures] reconstruction failed: {exc}\n"
                + traceback.format_exc())


class ReconstructSnapped(_BaseCommand):
    snap = True
    icon = "mtf_reconstruct_snapped.svg"
    text = "Reconstruct surfaces (snapped)"
    tooltip = ("Segment the selected mesh, fit analytic surfaces, and snap "
               "parameters to inferred design intent (with audit trail)")


class ReconstructRaw(_BaseCommand):
    snap = False
    icon = "mtf_reconstruct_raw.svg"
    text = "Reconstruct surfaces (raw fits)"
    tooltip = ("Segment the selected mesh and fit analytic surfaces without "
               "any parameter snapping")


class RebuildBody(_BaseCommand):
    icon = "mtf_rebuild_body.svg"
    text = "Rebuild as PartDesign body"
    tooltip = ("Reconstruct, detect features, infer the build history, and "
               "create an editable PartDesign Body (prismatic parts)")

    def Activated(self):  # noqa: N802
        try:
            missing = _missing_dependencies()
            if missing:
                App.Console.PrintError(
                    "[meshtofeatures] missing: " + ", ".join(missing) + "\n")
                return
            if App.GuiUp:
                from . import ui
                for mesh_obj in _selected_mesh_objects():
                    ui.run_async(mesh_obj, snap=True, rebuild=True)
                return
            from .core.pipeline import reconstruct
            from .core.snapping import snap_report
            from .core.emission import plan_patches
            from .core.features import detect_features
            from .core.patterns import detect_patterns
            from .core.history import plan_history
            from . import build, emit
            doc = App.ActiveDocument or App.newDocument("Rebuilt")
            for mesh_obj in _selected_mesh_objects():
                tm = emit.mesh_object_to_trimesh(mesh_obj)
                report = snap_report(reconstruct(tm)).report
                patches = plan_patches(report)
                feats = detect_features(report, patches)
                plan = plan_history(report, feats, detect_patterns(feats),
                                    patches)
                plan.src_volume = float(tm.volume)  # feature-report ratio denom
                try:
                    from .core.solidify import add_corrections
                    add_corrections(plan, tm)
                except Exception as exc:  # noqa: BLE001 - optional step
                    App.Console.PrintWarning(
                        f"[meshtofeatures] deviation correction "
                        f"skipped: {exc}\n")
                body = build.build_body(doc, plan,
                                        name=f"Rebuilt_{mesh_obj.Name}")
                App.Console.PrintMessage(
                    f"[meshtofeatures] '{mesh_obj.Label}' -> body "
                    f"'{body.Label}': base {plan.base.length:g}, "
                    f"{len(plan.holes)} hole op(s), {len(plan.pockets)} "
                    f"pocket(s), {len(plan.pads)} pad(s); unplanned: "
                    f"{plan.unplanned or 'none'}\n")
                if report.scan_applied:
                    App.Console.PrintWarning(
                        "[meshtofeatures] scan profile engaged: noise "
                        f"sigma {report.noise_sigma:.4g}, denoised, "
                        "tolerances noise-scaled; parametric rebuild from "
                        "scanned meshes is best-effort, inspect the "
                        "feature report\n")
        except Exception as exc:  # noqa: BLE001
            import traceback
            App.Console.PrintError(f"[meshtofeatures] rebuild failed: {exc}\n"
                                   + traceback.format_exc())


class ExportStep(_BaseCommand):
    icon = "mtf_export_step.svg"
    text = "Export as STEP..."
    tooltip = ("Write the selected rebuilt Body and/or corrected shape to a "
               "STEP file (the body keeps its parametric history in the "
               "document; the STEP carries the shape)")

    def IsActive(self):  # noqa: N802
        from . import export
        return bool(export.select_exportable(Gui.Selection.getSelection()))

    def Activated(self):  # noqa: N802
        try:
            from . import export
            objs = export.select_exportable(Gui.Selection.getSelection())
            if not objs:
                App.Console.PrintWarning(
                    "[meshtofeatures] select a rebuilt body or corrected "
                    "shape first\n")
                return
            if not App.GuiUp:
                App.Console.PrintError(
                    "[meshtofeatures] this command needs the GUI; in a "
                    "script call export_step(objs, path) from "
                    "meshtofeatures.export\n")
                return
            from PySide import QtWidgets  # FreeCAD's Qt shim
            doc = App.ActiveDocument
            folder = (os.path.dirname(doc.FileName)
                      if doc is not None and doc.FileName
                      else os.path.expanduser("~"))
            suggested = os.path.join(folder,
                                     export.step_filename(objs[0].Label))
            path, _selected = QtWidgets.QFileDialog.getSaveFileName(
                None, "Export as STEP", suggested, "STEP (*.step *.stp)")
            if not path:
                return
            if not path.lower().endswith((".step", ".stp")):
                path += ".step"
            export.export_step(objs, path)
            App.Console.PrintMessage(
                "[meshtofeatures] exported "
                + ", ".join(f"'{o.Label}'" for o in objs)
                + f" -> {path}\n")
        except Exception as exc:  # noqa: BLE001
            import traceback
            App.Console.PrintError(
                f"[meshtofeatures] STEP export failed: {exc}\n"
                + traceback.format_exc())


class OpenPanel(_BaseCommand):
    icon = "mtf_panel.svg"
    text = "MeshToFeatures panel..."
    tooltip = "Open the MeshToFeatures task panel (options, progress, results)"

    def Activated(self):  # noqa: N802
        try:
            missing = _missing_dependencies()
            if missing:
                App.Console.PrintError(
                    "[meshtofeatures] missing: " + ", ".join(missing) + "\n")
                return
            from . import ui
            Gui.Control.showDialog(
                ui.MeshToFeaturesTaskPanel(_selected_mesh_objects()))
        except Exception as exc:  # noqa: BLE001
            import traceback
            App.Console.PrintError(f"[meshtofeatures] panel failed: {exc}\n"
                                   + traceback.format_exc())


COMMANDS = {
    "MeshToFeatures_OpenPanel": OpenPanel(),
    "MeshToFeatures_ReconstructSnapped": ReconstructSnapped(),
    "MeshToFeatures_ReconstructRaw": ReconstructRaw(),
    "MeshToFeatures_RebuildBody": RebuildBody(),
    "MeshToFeatures_ExportStep": ExportStep(),
}


def register() -> None:
    for name, cmd in COMMANDS.items():
        Gui.addCommand(name, cmd)
