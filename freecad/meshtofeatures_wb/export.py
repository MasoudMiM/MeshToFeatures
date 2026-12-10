# SPDX-License-Identifier: LGPL-2.1-or-later
"""STEP export of the workbench's deliverables (the "I need the STEP"
end of the workflow -- ROADMAP quick win).

The decisions live here, out of the GUI command, so they are testable
headlessly:

* what is exportable: ``PartDesign::Body`` (the parametric deliverable)
  and ``Part::Feature`` (the mesh-accurate ``_Corrected`` shape among
  them) -- filtered by ``TypeId``, so this module never imports FreeCAD;
* the default file name: an object label sanitized to a single safe
  ``.step`` name;
* the actual write: :func:`export_step`, a thin gate over ``Part.export``
  that refuses to call the job done when the file was not produced --
  an empty STEP that silently "succeeds" is the failure mode this gate
  exists to catch.
"""

from __future__ import annotations

import os
import re

__all__ = ["EXPORTABLE_TYPES", "select_exportable", "step_filename",
           "export_step"]

#: The workbench's deliverable objects (design note 55): the editable
#: PartDesign body and any Part::Feature -- which includes the
#: mesh-accurate ``*_Corrected`` shapes emitted by the correction pass.
EXPORTABLE_TYPES = ("PartDesign::Body", "Part::Feature")

_UNSAFE = re.compile(r"[^\w.-]+", re.UNICODE)


def select_exportable(selection):
    """The exportable subset of a selection, in selection order."""
    return [o for o in selection
            if getattr(o, "TypeId", "") in EXPORTABLE_TYPES]


def step_filename(label: str) -> str:
    """A safe ``.step`` file name derived from an object label: runs of
    filesystem-hostile characters (spaces, slashes, brackets, control
    chars) collapse to a single underscore, ends are trimmed, and a
    label that sanitizes to nothing yields ``mesh.step``. Unicode
    letters survive -- users name parts in their own language."""
    base = _UNSAFE.sub("_", str(label)).strip("._-") or "mesh"
    return base + ".step"


def export_step(objects, path: str) -> str:
    """Write ``objects`` into one STEP file at ``path`` (parent
    directories are created on demand); returns the path. Raises
    :class:`ValueError` on an empty selection or a missing/empty output
    file: the STEP must verifiably contain the shapes or the caller
    hears about it."""
    if not objects:
        raise ValueError("export_step: nothing to export")
    import Part  # late on purpose: keeps this module FreeCAD-free
    parent = os.path.dirname(str(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    Part.export(objects, str(path))
    if not os.path.isfile(str(path)) or os.path.getsize(str(path)) == 0:
        raise ValueError(f"export_step: STEP file not written: {path}")
    return str(path)
