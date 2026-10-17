import json
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from prism.models.gated import GatedFusionClassifier
from prism.models.multimodal import MultiModalClassifier
from prism.scripts.train import evaluate_gated, train_single_seed
from prism.training.loop import evaluate
from prism.utils import load_config


class GatedIdentity(torch.nn.Module):
    def forward(self, x):
        return x, x.new_zeros(())


class FusionProtocolTests(unittest.TestCase):
    def test_both_evaluators_keep_fixed_labels(self):
        labels = torch.arange(5)
        x = torch.eye(5)[torch.tensor([3, 1, 2, 3, 4])]
        loader = DataLoader(TensorDataset(x, labels), batch_size=3)
        for model, function in [(torch.nn.Identity(), evaluate), (GatedIdentity(), evaluate_gated)]:
            result = function(model, loader, torch.nn.CrossEntropyLoss(), torch.device("cpu"))
            self.assertEqual(result["macro_f1_non_null_fixed"], 75.)
            self.assertEqual(result["macro_f1_no_null"], 60.)

    def test_capacity_control_and_backward(self):
        params = {"modalities": ["grouprec", "convnext"], "input_dims": [1024, 1024], "hidden_dim": 256, "dropout": .3}
        gated = GatedFusionClassifier(**params)
        mlp = MultiModalClassifier(**params, classifier_hidden_dim=384)
        counts = [sum(p.numel() for p in model.parameters()) for model in (gated, mlp)]
        self.assertLess(abs(counts[0] - counts[1]) / counts[0], .001)
        loss = torch.nn.CrossEntropyLoss()(mlp(torch.randn(4, 2048)), torch.arange(4))
        loss.backward()
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in mlp.parameters()))

    def test_selection_and_scheduler_use_explicit_metric(self):
        cfg = load_config("prism/configs/paper/gated.yaml")
        cfg["training"].update(num_epochs=2, batch_size=8, independent_data_order=True,
                               selection_metric="macro_f1_non_null_fixed")
        cfg["model"] = {"name": "multimodal_classifier", "params": {
            "modalities": ["grouprec", "convnext"], "input_dims": [4, 4], "hidden_dim": 8,
            "num_classes": 5, "dropout": .3}}
        scheduler_values = []
        result_base = {"loss": 1., "accuracy": 50., "accuracy_no_null": 50., "macro_f1": 50.}
        evaluations = [{**result_base, "macro_f1_no_null": old, "macro_f1_non_null_fixed": fixed}
                       for old, fixed in [(60., 75.), (70., 70.), (60., 75.)]]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "features.pkl"
            with path.open("wb") as stream:
                pickle.dump({"grouprec": np.ones((16, 4), dtype=np.float32),
                             "convnext": np.zeros((16, 4), dtype=np.float32),
                             "labels": np.arange(16) % 5, "metadata": {"modalities": ["grouprec", "convnext"]}}, stream)
            for split in cfg["datasets"].values():
                split["params"]["features_path"] = str(path)
            with patch("torch.cuda.is_available", return_value=False), \
                    patch("prism.scripts.train.evaluate", side_effect=evaluations), \
                    patch("prism.scripts.train.SCHEDULERS.build", return_value=SimpleNamespace(step=scheduler_values.append)):
                result = train_single_seed(SimpleNamespace(model="selection_smoke", gpu=0), cfg, 41, Path(folder), "test_config")
            self.assertEqual(result["best_epoch"], 1)
            self.assertEqual(result["best_val_selection_score"], 75.)
            self.assertEqual(result["best_val_macro_f1_no_null"], 60.)
            self.assertEqual(scheduler_values, [75., 70.])
            history = json.loads((Path(folder) / "seed_41/training_history.json").read_text())
            self.assertEqual(history["val"][0]["macro_f1_non_null_fixed"], 75.)


if __name__ == "__main__":
    unittest.main()
