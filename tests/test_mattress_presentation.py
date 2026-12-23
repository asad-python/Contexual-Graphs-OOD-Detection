import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

from tools.render_mattress_presentation import (EDGE, EGO, GREEN, RED, draw_presentation,
                                               filter_traffic, presentation_graph_boxes)


class MattressPresentationTests(unittest.TestCase):
    def test_filters_background_duplicates_low_confidence_and_target(self):
        boxes = torch.tensor([[20., 50., 100., 100.], [23., 50., 101., 101.],
                              [150., 80., 160., 140.], [250., 20., 300., 80.],
                              [0., 300., 1280., 650.], [500., 400., 600., 450.]])
        scores = torch.tensor([.95, .9, .99, .96, .99, .4])
        labels = torch.tensor([3, 3, 1, 3, 3, 3])
        selected = filter_traffic(boxes, scores, labels, (1280, 720), .7, [250, 20, 300, 80])
        self.assertEqual(selected.tolist(), [0])

    def test_only_annotated_target_uses_red(self):
        frame = np.zeros((240, 1280, 3), dtype=np.uint8)
        traffic = [{"bbox_2d": [20, 100, 40, 120]}]
        image, edges = draw_presentation(frame, traffic, [200, 100, 220, 120], 0)
        self.assertEqual(tuple(image[100, 20]), GREEN)
        self.assertEqual(tuple(image[100, 200]), RED)
        self.assertEqual(set(map(tuple, edges.T.tolist())), {(0, 1), (1, 0)})
        no_target, _ = draw_presentation(frame, traffic, None, 0)
        self.assertFalse(np.all(no_target == RED, axis=2).any())
        self.assertFalse(frame.any())

    def test_notebook_palette_and_no_object_text(self):
        self.assertEqual(GREEN, (0, 200, 0))
        self.assertEqual(RED, (0, 0, 200))
        self.assertEqual(EDGE, (255, 255, 255))
        with patch("tools.render_mattress_presentation.cv2.putText", wraps=cv2.putText) as text:
            draw_presentation(np.zeros((240, 1280, 3), dtype=np.uint8), [], [200, 100, 220, 120], 0)
        strings = [str(call.args[1]).lower() for call in text.call_args_list]
        self.assertTrue(strings)
        self.assertTrue(all("mattress" not in value for value in strings))

    def test_unboxed_context_gives_six_distinct_incoming_neighbors(self):
        traffic = [{"bbox_2d": [50, 350, 120, 400]}, {"bbox_2d": [350, 350, 420, 400]}]
        target = [500, 100, 600, 200]
        context = [[x, 200, x + 20, 220] for x in range(20, 1000, 120)]
        boxes = presentation_graph_boxes(traffic, target, context)
        self.assertGreaterEqual(len(boxes), 7)
        np.testing.assert_array_equal(boxes[:3], [traffic[0]["bbox_2d"], traffic[1]["bbox_2d"], target])
        _, edges = draw_presentation(np.zeros((720, 1280, 3), dtype=np.uint8), traffic, target, 0,
                                      graph_boxes=boxes, neighbors=6)
        self.assertEqual(edges.shape, (2, 6 * len(boxes)))
        for node in range(len(boxes)):
            sources = edges[0, edges[1] == node]
            self.assertEqual(len(set(sources.tolist())), 6)
            self.assertNotIn(node, sources.tolist())

    def test_symbolic_ego_gets_six_neighbors_without_an_extra_detection_box(self):
        traffic = [{"bbox_2d": [50, 350, 120, 400]}, {"bbox_2d": [350, 350, 420, 400]}]
        target = [500, 100, 600, 200]
        context = [[x, 200, x + 20, 220] for x in range(20, 1000, 120)]
        ego = [640, 605]
        boxes = presentation_graph_boxes(traffic, target, context, ego_position=ego)
        ego_index = 3
        np.testing.assert_array_equal((boxes[ego_index, :2] + boxes[ego_index, 2:]) / 2, ego)
        with patch("tools.render_mattress_presentation.cv2.rectangle", wraps=cv2.rectangle) as rectangle:
            image, edges = draw_presentation(np.zeros((720, 1280, 3), dtype=np.uint8),
                                               traffic, target, 0, graph_boxes=boxes,
                                               ego_position=ego)
        self.assertEqual(len(set(edges[0, edges[1] == ego_index].tolist())), 6)
        self.assertEqual(tuple(image[605, 640]), EGO)
        object_rectangles = [c for c in rectangle.call_args_list if c.args[3] in [RED, GREEN]]
        self.assertEqual(len(object_rectangles), 3)


if __name__ == "__main__":
    unittest.main()
