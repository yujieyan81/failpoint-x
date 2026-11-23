import json
import os
from pathlib import Path
import tempfile
import unittest

from training.critic.feature_cache import checkpoint_digest, completed, feature_export


@unittest.skipUnless(os.name == "posix", "GPU training cache requires POSIX file locks")
class FeatureCacheTests(unittest.TestCase):
    def test_preview_full_and_changed_weights_at_same_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "out"
            params = Path(tmp) / "weights"
            params.write_bytes(b"old")
            digest = checkpoint_digest(params)
            with feature_export(root, 2, digest) as preview:
                self.assertNotEqual(preview, root)
            with feature_export(root, 0, digest) as full:
                self.assertEqual(full, root)
            params.write_bytes(b"new")
            with self.assertRaisesRegex(ValueError, "different extraction inputs"):
                with feature_export(root, 0, checkpoint_digest(params)):
                    self.fail("reused stale checkpoint")

    def test_completed_export_requires_matching_marker_and_products(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "dataset.json"
            data = Path(tmp) / "dataset.feat.npy"
            expected = {"repo": "dataset", "params_digest": "A", "limit": 0}
            self.assertFalse(completed(marker, expected, [data]))
            marker.write_text(json.dumps(expected))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                completed(marker, expected, [data])
            data.write_bytes(b"saved features")
            self.assertTrue(completed(marker, expected, [data]))
            with self.assertRaisesRegex(ValueError, "incompatible"):
                completed(marker, {**expected, "limit": 1}, [data])
            with self.assertRaisesRegex(ValueError, "legacy"):
                with feature_export(Path(tmp), 0, "A"):
                    self.fail("accepted unbound legacy cache")
