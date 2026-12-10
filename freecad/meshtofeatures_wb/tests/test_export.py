# SPDX-License-Identifier: LGPL-2.1-or-later
"""STEP export decisions, headless: selection, file naming, and the
write gate. The module under test never imports FreeCAD (design note
55), so these are plain unit tests; the real ``Part.export`` round-trip
is covered by scripts/freecad_smoke_test.py in FreeCAD itself.
"""

import sys
import types

import pytest

from freecad.meshtofeatures_wb.export import (
    EXPORTABLE_TYPES, export_step, select_exportable, step_filename)


def _make(type_id, label="obj"):
    obj = types.SimpleNamespace(Label=label)
    if type_id is not None:
        obj.TypeId = type_id
    return obj


class TestSelection:
    def test_bodies_and_features_are_exportable(self):
        assert EXPORTABLE_TYPES == ("PartDesign::Body", "Part::Feature")
        body = _make("PartDesign::Body", "Rebuilt_plate")
        feat = _make("Part::Feature", "Rebuilt_plate (corrected)")
        sel = select_exportable([body, feat])
        assert sel == [body, feat]

    def test_meshes_and_foreign_objects_are_rejected(self):
        mesh = _make("Mesh::Feature", "source STL")
        spreadsheet = _make("Spreadsheet::Sheet", "notes")
        no_type = _make(None, "unknown")
        body = _make("PartDesign::Body", "Rebuilt")
        assert select_exportable([mesh, spreadsheet, no_type, body]) == [body]

    def test_selection_order_is_preserved(self):
        a = _make("Part::Feature", "a")
        b = _make("PartDesign::Body", "b")
        assert select_exportable([a, b]) == [a, b]


class TestFilename:
    def test_ordinary_label(self):
        assert step_filename("Rebuilt_plate") == "Rebuilt_plate.step"

    def test_hostile_characters_collapse(self):
        name = step_filename("Plate 40x20 (v2) / top")
        assert name == "Plate_40x20_v2_top.step"

    def test_path_traversal_cannot_survive(self):
        assert "/" not in step_filename("../../evil")
        assert step_filename("../../evil") == "evil.step"

    def test_empty_and_punctuation_labels_fall_back(self):
        assert step_filename("") == "mesh.step"
        assert step_filename("   ") == "mesh.step"
        assert step_filename("...") == "mesh.step"

    def test_unicode_labels_survive(self):
        assert step_filename("Бракет v2") == "Бракет_v2.step"


class TestExportStep:
    def test_empty_selection_raises_without_touching_disk(self, tmp_path):
        path = tmp_path / "out" / "a.step"
        with pytest.raises(ValueError):
            export_step([], str(path))
        assert not path.exists()

    def test_writes_via_part_export_and_creates_parents(self, tmp_path,
                                                         monkeypatch):
        calls = []

        def fake_export(objs, p):
            calls.append((list(objs), p))
            with open(p, "w") as fh:
                fh.write("ISO-10303-21;")

        fake_part = types.ModuleType("Part")
        fake_part.export = fake_export
        monkeypatch.setitem(sys.modules, "Part", fake_part)

        obj = _make("PartDesign::Body", "Rebuilt")
        path = tmp_path / "deep" / "dir" / "rebuilt.step"
        out = export_step([obj], str(path))
        assert out == str(path)
        assert calls == [([obj], str(path))]
        assert path.read_text().startswith("ISO-10303-21")

    def test_empty_output_file_raises(self, tmp_path, monkeypatch):
        fake_part = types.ModuleType("Part")
        fake_part.export = lambda objs, p: None
        monkeypatch.setitem(sys.modules, "Part", fake_part)
        path = tmp_path / "silent.step"
        with pytest.raises(ValueError):
            export_step([_make("Part::Feature")], str(path))
