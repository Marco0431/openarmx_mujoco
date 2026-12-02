"""Regression tests for geometry replacement and warm-cache reuse."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import view_ros2_visual_meshes as visual


class MeshCacheTests(unittest.TestCase):
    def test_replacing_an_obj_updates_the_geometry(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "part.obj"
            with patch.object(visual, "VISUAL_MESH_DIR", Path(directory) / "cache"):
                for x in (1, 2):
                    geometry = f"v 0 0 0\nv {x} 0 0\nv 0 1 0\nf 1 2 3\n"
                    source.write_text(geometry, encoding="utf-8")
                    [(path, _)] = visual.convert_visual_mesh_parts(str(source), [1, 1, 1])
                    self.assertEqual(Path(path).read_text(encoding="utf-8"), geometry)

    def test_dae_cache_reuses_parts_and_invalidates_on_source_or_mirror_change(self):
        bundled = next((visual.ROOT / "meshes").rglob("link0.dae"))
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "part.dae"
            source.write_bytes(bundled.read_bytes())
            with patch.object(visual, "VISUAL_MESH_DIR", Path(directory) / "cache"):
                def convert(scale):
                    return visual.convert_visual_mesh_parts(str(source), scale)

                first = convert([1, 1, 1])
                with patch.object(visual.trimesh, "load", side_effect=AssertionError("unexpected decode")):
                    self.assertEqual(convert([2, 1, 1]), first)
                self.assertNotEqual(convert([-1, 1, 1])[0][0], first[0][0])
                source.write_bytes(source.read_bytes() + b"\n")
                updated = convert([1, 1, 1])
                self.assertNotEqual(updated[0][0], first[0][0])
                Path(updated[0][0]).unlink()
                self.assertEqual(convert([1, 1, 1]), updated)
                self.assertTrue(Path(updated[0][0]).is_file())
