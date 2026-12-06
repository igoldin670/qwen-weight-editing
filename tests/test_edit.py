import unittest

import numpy as np
import torch

from edit import SHAPE, projection


class ProjectionTests(unittest.TestCase):
    def test_change_is_local_and_undo_is_the_original(self):
        torch.set_num_threads(2)
        generator = torch.Generator().manual_seed(1)
        original = torch.randn(SHAPE, generator=generator).bfloat16()
        reference = original.clone()
        contrast = np.linspace(0.1, 1, SHAPE[1], dtype=np.float32)
        candidate = projection(original, contrast, 8, 0.25)
        self.assertEqual(candidate.dtype, original.dtype)
        self.assertTrue(torch.equal(original, reference))
        self.assertEqual(int((candidate != original).any(dim=0).sum()), 8)
        self.assertTrue(torch.equal(candidate[:, :-8], original[:, :-8]))

    def test_rejects_geometry_and_budget_changes(self):
        with self.assertRaises(ValueError):
            projection(torch.ones(2, 2), np.ones(2), 2, 0.25)
        with self.assertRaises(ValueError):
            projection(torch.empty(SHAPE), np.ones(SHAPE[1]), 65, 0.25)
