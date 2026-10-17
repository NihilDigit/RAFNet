import unittest

import torch

from prism.data.image_batches import WholeImageBatchSampler
from prism.models.strict_context_graph import StrictContextGraphFusionClassifier


class StrictSpatialTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)
        self.model = StrictContextGraphFusionClassifier(
            modalities=["grouprec", "convnext", "bbox_ctx", "img_uid"],
            input_dims=[4, 4, 4, 1], hidden_dim=4, graph_k=8,
        ).eval()
        self.x = torch.randn(12, 13)
        self.x[:, -1] = torch.tensor([0] * 4 + [1] * 7 + [2])

    def test_image_packing_order_and_singleton(self):
        with torch.no_grad():
            packed = self.model(self.x)[0]
            separate = torch.cat([self.model(self.x[:4])[0], self.model(self.x[4:11])[0],
                                  self.model(self.x[11:])[0]])
            torch.testing.assert_close(packed, separate, atol=1e-6, rtol=1e-5)
            order = torch.randperm(12)
            torch.testing.assert_close(self.model(self.x[order])[0], packed[order], atol=1e-6, rtol=1e-5)
            changed = self.x.clone()
            changed[4:11, :8] += 100
            torch.testing.assert_close(self.model(changed)[0][:4], packed[:4])
        fused = torch.randn(1, 8, requires_grad=True)
        out = self.model._context_aggregate(fused, torch.rand(1, 4), torch.zeros(1, 1))
        torch.testing.assert_close(out, fused, atol=0, rtol=0)

    def test_undersubscribed_graph_and_backward(self):
        fused = torch.randn(3, 8, requires_grad=True)
        coords = torch.tensor([[0., 0., 1., 1.], [1., 0., 1., 1.], [0., 1., 1., 1.]])
        result = self.model._context_aggregate(fused, coords, torch.zeros(3, 1))
        weights = torch.softmax(torch.tensor([-1., -1.]), 0)
        expected = fused[0] + self.model.graph_alpha * self.model.graph_update((fused[1:] * weights[:, None]).sum(0))
        torch.testing.assert_close(result[0], expected)
        result.sum().backward()
        self.assertTrue(torch.isfinite(fused.grad).all())

    def test_sampler_keeps_whole_images_and_no_singleton_batches(self):
        ids = torch.tensor([0] * 4 + [1] * 7 + [2])
        for shuffle in (False, True):
            sampler = WholeImageBatchSampler(ids, 4, shuffle)
            for _ in range(5):
                batches = list(sampler)
                self.assertEqual(sorted(i for batch in batches for i in batch), list(range(12)))
                self.assertTrue(all(len(batch) >= 2 for batch in batches))
                for uid in ids.unique():
                    locations = [b for b, batch in enumerate(batches) if (ids[batch] == uid).any()]
                    self.assertEqual(len(locations), 1)

    def test_matched_models_receive_identical_image_batches(self):
        ids = torch.arange(20).repeat_interleave(3)
        torch.manual_seed(43)
        first = WholeImageBatchSampler(ids, 12, True)
        torch.rand(1000)
        second = WholeImageBatchSampler(ids, 12, True)
        for _ in range(3):
            self.assertEqual(list(first), list(second))


if __name__ == "__main__":
    unittest.main()
