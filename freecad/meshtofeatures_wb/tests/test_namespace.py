# SPDX-License-Identifier: LGPL-2.1-or-later
"""Regression tests for FreeCAD's `freecad` namespace package."""

import os
import subprocess
import sys
import tempfile

ADDON_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))


def test_addon_has_no_freecad_init():
    assert not os.path.exists(os.path.join(ADDON_ROOT, "freecad", "__init__.py"))


def test_namespace_merges_with_freecad_side_package():
    with tempfile.TemporaryDirectory() as tmp:
        fc_side = os.path.join(tmp, "freecad_side")
        fc_init = os.path.join(fc_side, "freecad", "__init__.py")
        os.makedirs(os.path.dirname(fc_init))
        with open(fc_init, "w") as f:
            f.write(
                "__path__ = __import__('pkgutil').extend_path(__path__, __name__)\n")
        for module_name, marker in (
                ("app", "freecad-side-app"), ("module_io", "freecad-side")):
            module_path = os.path.join(fc_side, "freecad", module_name + ".py")
            with open(module_path, "w") as f:
                f.write(f"MARKER = {marker!r}\n")

        code = (
            "import sys;"
            f"sys.path.insert(0, {fc_side!r});"
            f"sys.path.insert(0, {ADDON_ROOT!r});"
            "import freecad;"
            "from freecad import app, module_io;"
            "import freecad.meshtofeatures_wb;"
            "assert app.MARKER == 'freecad-side-app';"
            "assert module_io.MARKER == 'freecad-side';"
            f"assert freecad.__file__ == {fc_init!r};"
            "print('MERGED')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr
        assert "MERGED" in proc.stdout
