"""Run with the same Python environment as pack_real_dataset.py."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from safetensors.torch import load_file

from pack_real_dataset import pack_hpatches, pack_pose_csv, save_deterministic_safetensors


class RealDatasetTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        seq = self.root / "i_test"
        seq.mkdir()
        image = np.tile(np.arange(160, dtype=np.uint8)[None, :, None], (128, 1, 3))
        self.assertTrue(cv2.imwrite(str(seq / "1.ppm"), image))
        for i in range(2, 7):
            self.assertTrue(cv2.imwrite(str(seq / f"{i}.ppm"), image[:, ::-1]))
            np.savetxt(seq / f"H_1_{i}", [[-1, 0, 159], [0, 1, 0], [0, 0, 1]])

    def test_shared_reference_and_flip(self):
        for size, width in ((None, 160), ((64, 80), 80)):
            digests = []
            for index in range(2):
                tensors = pack_hpatches(self.root, None, size)
                path = self.root / f"suite{index}.safetensors"
                digests.append(save_deterministic_safetensors(tensors, path))
            self.assertEqual(digests[0], digests[1])
            data = load_file(path)
            self.assertEqual(len(data), 15)
            for i in range(1, 6):
                key = f"h_{i:02d}"
                np.testing.assert_array_equal(data[key + "_img_a"].numpy()[:, ::-1], data[key + "_img_b"])
                np.testing.assert_allclose(data[key + "_H"], [[-1, 0, width + 1], [0, 1, 0], [0, 0, 1]])

    def test_principal_point(self):
        for origin in (0, 1):
            csv_path = self.root / "pairs.csv"
            intrinsics = f"100,100,{79.5 + origin},{63.5 + origin}"
            csv_path.write_text(
                "img_a,img_b,fx_a,fy_a,cx_a,cy_a,fx_b,fy_b,cx_b,cy_b,"
                "r11,r12,r13,r21,r22,r23,r31,r32,r33,tx,ty,tz\n"
                f"i_test/1.ppm,i_test/2.ppm,{intrinsics},{intrinsics},1,0,0,0,1,0,0,0,1,1,0,0\n",
                encoding="utf-8",
            )
            for size in (None, (64, 80), (32, 128)):
                data = pack_pose_csv(csv_path, origin == 0, None, size)
                h, w = size or (128, 160)
                expected = [[100 * w / 160, 0, (w + 1) / 2], [0, 100 * h / 128, (h + 1) / 2], [0, 0, 1]]
                for name in ("p_01_K_a", "p_01_K_b"):
                    np.testing.assert_allclose(data[name], expected)

    def test_nonpositive_max_pairs_rejected(self):
        csv_path = self.root / "pairs.csv"
        csv_path.write_text(
            "img_a,img_b,fx_a,fy_a,cx_a,cy_a,fx_b,fy_b,cx_b,cy_b,"
            "r11,r12,r13,r21,r22,r23,r31,r32,r33,tx,ty,tz\n"
            "i_test/1.ppm,i_test/2.ppm,100,100,80.5,64.5,100,100,80.5,64.5,1,0,0,0,1,0,0,0,1,1,0,0\n",
            encoding="utf-8",
        )
        script = Path(__file__).resolve().with_name("pack_real_dataset.py")
        for bad in (0, -1):
            with self.assertRaises(ValueError):
                pack_hpatches(self.root, bad, None)
            with self.assertRaises(ValueError):
                pack_pose_csv(csv_path, False, bad, None)
            out_path = self.root / f"bad_{bad}.safetensors"
            proc = subprocess.run(
                [sys.executable, str(script), "--hpatches-dir", str(self.root), "--max-pairs", str(bad), "--output", str(out_path)],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(out_path.exists())


if __name__ == "__main__":
    unittest.main()
