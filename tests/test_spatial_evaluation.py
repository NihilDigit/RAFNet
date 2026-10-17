import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from prism.evaluation.ensemble import (
    infer_logits_for_model,
    validate_and_build_dataloader,
)
from prism.models import MODELS


class SpatialEvaluationTests(unittest.TestCase):
    def test_checkpoint_inference_preserves_whole_images_and_row_alignment(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rng = np.random.default_rng(43)
            data = {"a": rng.normal(size=(12, 4)).astype(np.float32),
                    "b": rng.normal(size=(12, 4)).astype(np.float32),
                    "labels": np.arange(12) % 5,
                    "context": {"bbox_cxcywh_norm": rng.random((12, 4)).astype(np.float32)},
                    "metadata": {"modalities": ["a", "b"], "img_paths": ["a.jpg"] * 4 + ["b.jpg"] * 7 + ["c.jpg"]}}
            features_path = root / "features.pkl"
            with features_path.open("wb") as stream:
                pickle.dump(data, stream)
            cfg = {"model": {"name": "strict_context_graph_fusion_classifier", "params": {
                "modalities": ["a", "b", "bbox_ctx", "img_uid"], "input_dims": [4, 4, 4, 1], "hidden_dim": 4}},
                "training": {"whole_images": True, "batch_size": 4, "output_dir": str(root / "runs")},
                "datasets": {"test": {"name": "multimodal_features", "params": {
                    "features_path": str(features_path), "modalities": ["a", "b", "bbox_ctx", "img_uid"]}}}}
            model = MODELS.build(cfg["model"]["name"], **cfg["model"]["params"]).eval()
            checkpoint = root / "runs" / "seed_43" / "best_model.pth"
            checkpoint.parent.mkdir(parents=True)
            torch.save(model.state_dict(), checkpoint)
            loader = validate_and_build_dataloader([cfg])
            x = torch.stack([loader.dataset[i][0] for i in range(12)])
            with torch.no_grad():
                expected = model(x)[0].numpy()
            devices = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
            for device in devices:
                result = infer_logits_for_model("test", cfg, loader, torch.device(device),
                                                use_amp=False, preload_data=True)
                self.assertEqual(result["seeds"], [43])
                np.testing.assert_allclose(result["logits"][0], expected, atol=1e-6, rtol=1e-5)
            with self.assertRaisesRegex(ValueError, "complete-image batches"):
                infer_logits_for_model("test", cfg, DataLoader(loader.dataset, batch_size=4), torch.device("cpu"))
            data["metadata"]["img_paths"][0], data["metadata"]["img_paths"][5] = "b.jpg", "a.jpg"
            with features_path.open("wb") as stream:
                pickle.dump(data, stream)
            with self.assertRaisesRegex(ValueError, "label alignment"):
                validate_and_build_dataloader([cfg])
            data["a"], data["b"], data["labels"] = data["a"][:1], data["b"][:1], data["labels"][:1]
            data["context"]["bbox_cxcywh_norm"] = data["context"]["bbox_cxcywh_norm"][:1]
            data["metadata"]["img_paths"] = ["single.jpg"]
            with features_path.open("wb") as stream:
                pickle.dump(data, stream)
            single_loader = validate_and_build_dataloader([cfg])
            single = infer_logits_for_model("single", cfg, single_loader, torch.device("cpu"), use_amp=False)
            self.assertEqual(single["logits"][0].shape, (1, 5))
            with torch.no_grad():
                expected_single = model(single_loader.dataset[0][0].unsqueeze(0))[0].numpy()
            np.testing.assert_allclose(single["logits"][0], expected_single, atol=1e-6, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
