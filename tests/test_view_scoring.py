import copy
import math
import unittest

import torch

from utils.view_scoring import (aggregate_maps, camera_geometry, directional_novelty,
                                in_frustum, rank_candidates, recommend_views,
                                validate_camera_entries, validate_splits)


def entry(name="front"):
    return {"img_name": name, "width": 64, "height": 64, "fx": 32., "fy": 32.,
            "position": [0., 0., -2.], "rotation": torch.eye(3).tolist()}


def config():
    return {"observed_ids": ["front"], "candidate_ids": ["back"], "evaluation_ids": ["eval"],
            "provenance": {"mode": "sanity_only", "checkpoint_training_ids": None,
                           "pose_estimation_images": "unknown", "initial_point_cloud_images": "unknown"}}


class DirectionTests(unittest.TestCase):
    def test_same_orthogonal_opposite(self):
        xyz = torch.zeros((1, 3))
        camera = camera_geometry(entry())
        for center, expected in (([0., 0., -2.], 0), ([2., 0., 0.], .5), ([0., 0., 2.], 1)):
            score, counts = directional_novelty(xyz, torch.tensor(center), [camera])
            self.assertAlmostEqual(score.item(), expected)
            self.assertEqual(counts["with_history"], 1)

    def test_nearest_observed_direction_wins(self):
        first = camera_geometry(entry())
        other = copy.deepcopy(first)
        other["center"] = torch.tensor([2., 0., 0.])
        # Rotate the camera so the Gaussian is also in its frustum.
        c = entry("side")
        c.update(position=[2., 0., 0.], rotation=[[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]])
        side = camera_geometry(c)
        score, _ = directional_novelty(torch.zeros((1, 3)), side["center"], [first, side])
        self.assertEqual(score.item(), 0)

    def test_frustum_and_coordinates(self):
        camera = camera_geometry(entry())
        points = torch.tensor([[0., 0., 0.], [0., 0., -3.], [4., 0., 0.], [0., 0., 101.], [0., 0., -1.9]])
        self.assertEqual(in_frustum(points, camera).tolist(), [True, False, False, False, False])
        torch.testing.assert_close(camera["w2c"] @ torch.tensor([0., 0., -2., 1.]), torch.tensor([0., 0., 0., 1.]))
        # A rotated camera looks toward -X; column/row transpose mistakes fail this.
        side = entry("side")
        side.update(position=[2., 0., 0.], rotation=[[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]])
        g = camera_geometry(side)
        self.assertTrue(in_frustum(torch.zeros((1, 3)), g).item())
        torch.testing.assert_close(g["w2c"] @ torch.tensor([0., 0., 0., 1.]), torch.tensor([0., 0., 2., 1.]))

    def test_no_valid_history_and_zero_vectors(self):
        xyz = torch.zeros((1, 3))
        score, count = directional_novelty(xyz, torch.tensor([1., 0., 0.]), [])
        self.assertEqual(score.item(), 1)
        self.assertEqual(count["without_history"], 1)
        c = camera_geometry(entry())
        c["w2c"][2, 3] = -2  # point is behind camera
        score, _ = directional_novelty(xyz, torch.tensor([1., 0., 0.]), [c])
        self.assertEqual(score.item(), 1)
        score, count = directional_novelty(xyz, torch.zeros(3), [])
        self.assertEqual(score.item(), 0)
        self.assertEqual(count["undefined_candidate_direction"], 1)
        c = camera_geometry(entry())
        c["center"] = torch.zeros(3)
        score, _ = directional_novelty(xyz, torch.ones(3), [c])
        self.assertEqual(score.item(), 1)

    def test_chunking_finite_and_no_grad(self):
        torch.manual_seed(10)
        points = torch.randn(23, 3, requires_grad=True)
        center = torch.tensor([0., 0., -3.])
        a, _ = directional_novelty(points, center, [camera_geometry(entry())], 1)
        b, _ = directional_novelty(points, center, [camera_geometry(entry())], 100)
        torch.testing.assert_close(a, b)
        self.assertFalse(a.requires_grad)
        self.assertTrue(torch.isfinite(a).all())
        self.assertTrue(((a >= 0) & (a <= 1)).all())
        for p, c in ((torch.tensor([[float("nan"), 0, 0]]), center), (points, torch.full((3,), float("inf")))):
            with self.assertRaises(ValueError):
                directional_novelty(p, c, [])
        empty, _ = directional_novelty(torch.empty((0, 3)), center, [])
        self.assertEqual(tuple(empty.shape), (0,))


class ContractTests(unittest.TestCase):
    def test_camera_contract(self):
        self.assertEqual(list(validate_camera_entries([entry()])), ["front"])
        for bad in (dict(entry(), rotation=[[-1., 0, 0], [0, 1., 0], [0, 0, 1.]]),
                    dict(entry(), position=[0, float("nan"), 0]), dict(entry(), cx=12)):
            with self.assertRaises(ValueError):
                validate_camera_entries([bad])
        with self.assertRaises(ValueError):
            validate_camera_entries([entry(), entry()])

    def test_splits(self):
        names = ["front", "back", "eval"]
        validate_splits(names, config())
        for changes in ({"observed_ids": ["front", "front"]}, {"candidate_ids": ["missing"]},
                        {"candidate_ids": ["front"]}, {"evaluation_ids": ["back"]}):
            c = dict(config(), **changes)
            with self.assertRaises(ValueError):
                validate_splits(names, c)
        c = config()
        c["provenance"].update(mode="observed_only", checkpoint_training_ids=["front", "back"], training_evidence="declared log")
        with self.assertRaises(ValueError):
            validate_splits(names, c)
        c["provenance"]["checkpoint_training_ids"] = ["front"]
        validate_splits(names, c)
        c.update(candidate_ids=[], observed_ids=[])
        c["provenance"].update(mode="sanity_only")
        validate_splits(names, c)

    def test_weighted_mean_and_contribution_thresholds(self):
        n = torch.tensor([[.1, .3]])
        a = torch.tensor([[.2, .4]])
        result = aggregate_maps(n, a)
        self.assertAlmostEqual(result["score"], 2 / 3, places=6)
        self.assertAlmostEqual(result["target_fraction"], .3, places=6)
        self.assertEqual(aggregate_maps(n, a, min_fraction=.5)["reason"], "insufficient_target_fraction")
        self.assertEqual(aggregate_maps(n * 0, a * 0)["reason"], "insufficient_target_mass")
        self.assertEqual(aggregate_maps(n * float("nan"), a)["reason"], "nonfinite_map")
        with self.assertRaises(ValueError):
            aggregate_maps(a, n)

    def test_rank_and_empty(self):
        rows = [{"camera_id": name, "score": score, "valid": score is not None}
                for name, score in (("b", .5), ("a", .5), ("c", None))]
        ranked, selected = rank_candidates(rows)
        self.assertEqual(selected, "a")
        self.assertEqual([r["rank"] for r in ranked], [1, 2, None])
        self.assertIsNone(rank_candidates([rows[-1]])[1])
        self.assertEqual(rank_candidates([]), ([], None))


class RecommendationTests(unittest.TestCase):
    def test_previously_selected_direction_reduces_duplicate_priority(self):
        rows = [
            dict(camera_id="first", valid=True, score=.9, uncertainty_score=3., uncertainty_rank=1),
            dict(camera_id="near", valid=True, score=.9, uncertainty_score=2., uncertainty_rank=2),
            dict(camera_id="opposite", valid=True, score=.6, uncertainty_score=1., uncertainty_rank=3),
            dict(camera_id="invalid", valid=False, score=None, uncertainty_score=None, uncertainty_rank=None),
        ]
        cameras = {"first": {"position": [1., 0., 0.]}, "near": {"position": [2., 0., 0.]},
                   "opposite": {"position": [-1., 0., 0.]}}
        picks = recommend_views(rows, cameras, torch.zeros(3), 4)
        self.assertEqual([pick["camera_id"] for pick in picks], ["first", "opposite", "near"])
        self.assertAlmostEqual(picks[1]["combined_score"], .3)
        self.assertEqual(picks[2]["direction_score"], 0.)
        self.assertEqual(rows[1]["score"], .9)

    def test_equal_uncertainty_is_neutral_and_camera_id_breaks_ties(self):
        rows = [dict(camera_id=name, valid=True, score=.5, uncertainty_score=.1, uncertainty_rank=rank)
                for rank, name in enumerate(("b", "a"), 1)]
        cameras = {"a": {"position": [0., 0., 0.]}, "b": {"position": [0., 0., 0.]}}
        picks = recommend_views(rows, cameras, torch.zeros(3), 1)
        self.assertEqual(picks[0]["camera_id"], "a")
        self.assertEqual(picks[0]["uncertainty_percentile"], .5)


if __name__ == "__main__":
    unittest.main()
