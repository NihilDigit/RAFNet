import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from prism.scripts.train import train_single_seed


class TrainingDeviceTests(unittest.TestCase):
    def test_inconsistent_cuda_visibility_fails_before_training(self):
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.device_count", return_value=0),
            self.assertRaisesRegex(RuntimeError, "visible-device count disagree"),
        ):
            train_single_seed(SimpleNamespace(), {}, 43, Path("unused"), "unused")


if __name__ == "__main__":
    unittest.main()
