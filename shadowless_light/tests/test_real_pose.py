import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from benchmarks.real_pose import evaluate
from training import real_pose
from training.train_simcc_pose import AmodalHandCropDataset, _load_pose_index


class RealPoseTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.session = self.root / "desk-1"
        self.session.mkdir()
        (self.session / "session.json").write_text(json.dumps({"camera": "picam", "split": "test"}))
        self.image = self.session / "mixed_0000.jpg"
        cv2.imwrite(str(self.image), np.full((100, 120, 3), 128, np.uint8))
        self.points = np.array([[30 + i * 2, 30 + i, 2] for i in range(21)], dtype=float)
        self.points[8, 2] = 1
        self.points[12, 2] = 0
        self.out = self.root / "dataset"

    def approve(self):
        self.image.with_suffix(".txt").write_text(real_pose.label_line(self.points, 120, 100))

    def test_round_trip(self):
        self.approve()
        for i in (1, 2):
            (self.session / f"mixed_{i:04d}.jpg").write_bytes(self.image.read_bytes())
        (self.session / "mixed_0001.txt").write_text("")
        real_pose.export(self.root, self.out)
        items = _load_pose_index(self.out, "test")
        self.assertEqual(len(items), 1)
        _, _, labels = items[0]
        self.assertEqual(labels[12].tolist(), [0, 0, 0])
        _, _, flags = AmodalHandCropDataset(items, augment=False)[0]
        np.testing.assert_array_equal(flags.numpy(), self.points[:, 2])

        # A good pose head must not hide a failure in the deployment detector.
        backend = SimpleNamespace(detect=lambda im: [], pose_on_box=lambda im, box: (self.points[:, :2], None))
        metrics = evaluate(backend, items)["picam/mixed"]
        self.assertEqual(metrics["gt_crop_tips"], 1)
        self.assertEqual(metrics["pipeline_tips"], 0)
        self.assertEqual(metrics["visible_tips"], 3)

    def test_blind_review(self):
        args = SimpleNamespace(root=self.root, session=self.session.name, manual=False)
        with patch.object(real_pose, "edit", return_value="") as editor, patch.object(cv2, "destroyAllWindows"):
            real_pose.review(args)
        self.assertFalse(editor.call_args.args[1].any())
        with self.assertRaisesRegex(ValueError, "No reviewed"):
            real_pose.export(self.root, self.out)

    def test_duplicate_rejected(self):
        self.approve()
        other = self.root / "desk-2"
        other.mkdir()
        (other / "session.json").write_text(json.dumps({"camera": "webcam", "split": "train"}))
        for path in self.session.glob("mixed_*"):
            (other / path.name).write_bytes(path.read_bytes())
        with self.assertRaisesRegex(ValueError, "Repeated"):
            real_pose.export(self.root, self.out)
        self.assertFalse(self.out.exists())

    def test_same_video_different_frames_rejected(self):
        self.approve()
        for name, split in [("desk-1", "test"), ("desk-2", "train")]:
            folder = self.root / name
            folder.mkdir(exist_ok=True)
            (folder / "session.json").write_text(json.dumps(
                {"camera": "picam", "split": split, "video_hash": "same-file"}
            ))
        with self.assertRaisesRegex(ValueError, "Video reused"):
            real_pose.export(self.root, self.out)

    def test_invalid(self):
        for bad in (-1, 120, np.nan):
            self.points[4, 0] = bad
            with self.assertRaises(ValueError):
                real_pose.label_line(self.points, 120, 100)
        with self.assertRaises(ValueError):
            real_pose.label_line(np.zeros((21, 3)), 120, 100)

    def test_editor(self):
        events = iter([ord("o"), ord("d"), ord("x"), 13])
        points = self.points.copy()
        with patch.multiple(cv2, namedWindow=lambda *a: None, setMouseCallback=lambda *a: None,
                            imshow=lambda *a: None, getWindowProperty=lambda *a: 1, waitKey=lambda t: next(events)):
            line = real_pose.edit(cv2.imread(str(self.image)), points, "test")
        flags = np.array(line.split()[5:], float).reshape(21, 3)[:, 2]
        self.assertEqual(flags[:3].tolist(), [1, 0, 2])


if __name__ == "__main__":
    unittest.main()
