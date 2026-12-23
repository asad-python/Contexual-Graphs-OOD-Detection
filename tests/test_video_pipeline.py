import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from graph_model import VGAE
from video_inference import (GraphScorer, annotate, extract_graph_features,
                             graph_edges_for_boxes, proposal_keep_mask, score_color)


class TinyBackbone(torch.nn.Module):
    num_features = 3

    def forward(self, image):
        return image.mean(dim=(2, 3))


class VideoPipelineTests(unittest.TestCase):
    def test_filter_preserves_large_upper_objects_and_vehicles(self):
        boxes = np.array([[0, 40, 1280, 400], [200, 350, 400, 600],
                          [0, 300, 1280, 650], [366, 119, 532, 280]], dtype=np.float32)
        keep = proposal_keep_mask(boxes, (1280, 720), True)
        self.assertEqual(keep.tolist(), [True, True, False, True])
        np.testing.assert_array_equal(boxes[keep], boxes[[0, 1, 3]])

    def test_filter_is_optional_and_accepts_empty_input(self):
        boxes = np.array([[0, 300, 1280, 650]], dtype=np.float32)
        self.assertEqual(proposal_keep_mask(boxes, (1280, 720), False).tolist(), [True])
        self.assertEqual(proposal_keep_mask(np.empty((0, 4)), (1280, 720), True).size, 0)

    def test_invalid_crop_keeps_zero_embedding_and_original_geometry(self):
        image = Image.new("RGB", (80, 60), (255, 0, 0))
        boxes = np.array([[0, 0, 20, 20], [-100, -100, -90, -90], [0, 0, 80, 60]])
        sizes = []

        def preproc(crop):
            sizes.append(crop.size)
            return transforms.functional.to_tensor(crop.resize((16, 16)))

        x, pos = extract_graph_features(image, boxes, TinyBackbone(), preproc, torch.device("cpu"))
        self.assertEqual(sizes, [(20, 20), (78, 58)])
        self.assertEqual(tuple(x.shape), (3, 9))
        torch.testing.assert_close(x[0, :3], torch.tensor([1., 0., 0.]))
        torch.testing.assert_close(x[1, :3], torch.zeros(3))
        self.assertLess(float(pos[1, 0]), 0)

    def test_estimated_scaler_is_marked_exploratory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weights = root / "weights.pt"
            scaler = root / "scaler.npz"
            torch.save(VGAE(9, hid=8, z=4).state_dict(), weights)
            np.savez(scaler, mu=np.zeros(9), sd=np.ones(9), metadata_json=json.dumps({
                "exact_training_statistics": False, "backbone_name": "tiny_test_backbone"}))
            with patch("timm.create_model", return_value=TinyBackbone()):
                scorer = GraphScorer(weights, torch.device("cpu"), "tiny_test_backbone",
                                     feature_stats=scaler)
            self.assertTrue(scorer.exploratory)
            scores = scorer(Image.new("RGB", (80, 60), "red"),
                            np.array([[0, 0, 20, 20], [40, 30, 60, 50]], dtype=np.float32))
            self.assertEqual(scores.shape, (2,))
            self.assertTrue(np.isfinite(scores).all())
            graph_scores, edges = scorer.score_graph(Image.new("RGB", (80, 60), "red"),
                                                     np.array([[0, 0, 20, 20], [40, 30, 60, 50]], dtype=np.float32))
            self.assertEqual(graph_scores.shape, (2,))
            self.assertEqual(set(map(tuple, edges.T.tolist())), {(0, 1), (1, 0)})
            self.assertIsNone(scorer(Image.new("RGB", (80, 60)), np.array([[0, 0, 20, 20]])))

    def test_graph_edges_use_normalized_centers_and_source_to_target_direction(self):
        boxes = np.array([[0, 0, 20, 20], [20, 0, 40, 20], [65, 0, 85, 20]])
        edges = graph_edges_for_boxes(boxes, (100, 50), k=1)
        self.assertEqual(set(map(tuple, edges.T.tolist())), {(1, 0), (0, 1), (1, 2)})

    def test_score_colours_and_edges_do_not_change_input_scores(self):
        boxes = np.array([[20, 100, 40, 120], [200, 100, 220, 120]])
        scores = np.array([0., 100.])
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        result = annotate(frame, boxes, scores, None, 0, edge_index=np.array([[0], [1]]),
                          score_limits=(0., 100.), label_style="none", exploratory=True)
        self.assertTrue((result[110, 100] > 0).any())  # Edge between the boxes.
        self.assertEqual(tuple(result[100, 200]), score_color(100., (0., 100.)))
        self.assertGreater(score_color(0., (0., 100.))[0], score_color(0., (0., 100.))[2])
        self.assertGreater(score_color(100., (0., 100.))[2], score_color(100., (0., 100.))[0])
        np.testing.assert_array_equal(scores, [0., 100.])
        self.assertFalse(frame.any())

    def test_missing_scaler_fails_before_backbone_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            weights = Path(directory) / "weights.pt"
            torch.save(VGAE(9, hid=8, z=4).state_dict(), weights)
            with patch("timm.create_model") as create, self.assertRaisesRegex(ValueError, "feature-stats"):
                GraphScorer(weights, torch.device("cpu"), "tiny_test_backbone")
            create.assert_not_called()


if __name__ == "__main__":
    unittest.main()
