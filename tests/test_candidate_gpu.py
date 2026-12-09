"""Tiny real CUDA rasterizer integration, NOT real trained-scene validation."""
import json
import math
from pathlib import Path
import tempfile
import unittest

import torch

from evaluate_candidates import evaluate, sha256
from make_candidate_fixture import make_fixture


@unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
class RendererIntegrationTests(unittest.TestCase):
    def test_dc_backward_and_separate_rank(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config_path = make_fixture(root / "fixture")
            config = json.loads(config_path.read_text())
            config["uncertainty"] = {"probes": 3, "max_image_size": 32}
            config_path.write_text(json.dumps(config))
            ply = root / "fixture/model/point_cloud/iteration_1/point_cloud.ply"
            before = sha256(ply)
            output = root / "uncertainty"
            result = evaluate(config_path, output, num_select=4)
            self.assertEqual(sha256(ply), before)
            self.assertEqual(result["selected_camera_id"], "opposite")
            uncertainty = result["uncertainty"]
            self.assertEqual(uncertainty["valid_candidate_count"], 3)
            self.assertIsNone(uncertainty["selected_artifact"])
            rows = [row for row in result["ranking"] if row["valid"]]
            self.assertEqual(sorted(row["uncertainty_rank"] for row in rows), [1, 2, 3])
            for row in rows:
                self.assertTrue(math.isfinite(row["uncertainty_score"]))
                self.assertGreater(row["uncertainty_score"], 0)
            invalid = next(row for row in result["ranking"] if row["camera_id"] == "away")
            self.assertIsNone(invalid["uncertainty_score"])
            batch = result["batch_selection"]
            self.assertEqual((batch["requested_count"], batch["selected_count"]), (4, 3))
            self.assertEqual({pick["camera_id"] for pick in batch["recommendations"]}, {"opposite", "same", "side"})
            self.assertIn("--num-select 4", (output / "README.md").read_text())
            self.assertEqual({path.name for path in output.iterdir()},
                             {"results.json", "recommended_poses.json", "run_config.json", "README.md"})
            pose_export = json.loads((output / batch["pose_artifact"]).read_text())
            self.assertEqual(pose_export["coordinate_frame"], "model_world")
            self.assertEqual(pose_export["position_units"], "scene_units")
            exported_poses = pose_export["poses"]
            self.assertEqual(len(exported_poses), 3)
            for pick, exported in zip(batch["recommendations"], exported_poses):
                pose = pick["pose"]
                self.assertEqual(pose["camera_id"], pick["camera_id"])
                torch.testing.assert_close(torch.tensor(pose["world_to_camera"]) @ torch.tensor(pose["camera_to_world"]), torch.eye(4))
                self.assertEqual(exported, {
                    "order": pick["order"],
                    "position_world": pose["position_world"],
                    "camera_to_world_rotation": [axis[:3] for axis in pose["camera_to_world"][:3]],
                })
            preview_output = root / "preview"
            preview = evaluate(config_path, preview_output)
            self.assertTrue((preview_output / preview["uncertainty"]["selected_artifact"]).is_file())

    def test_whole_model_center_ranking_and_readonly_repeat(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config_path = make_fixture(root / "fixture")
            ply = root / "fixture/model/point_cloud/iteration_1/point_cloud.ply"
            before = sha256(ply)
            first = evaluate(config_path, root / "first")
            second = evaluate(config_path, root / "second")
            self.assertEqual(sha256(ply), before)
            self.assertEqual(first["ranking"], second["ranking"])
            self.assertNotIn("batch_selection", first)
            self.assertEqual(first["selected_camera_id"], "opposite")
            self.assertEqual(first["target_gaussian_count"], 2)
            torch.testing.assert_close(torch.tensor(first["model_center_world"]), torch.tensor([0., 0., -.35]))
            scores = {r["camera_id"]: r for r in first["ranking"]}
            expected_side = (1 + .35 / math.hypot(2, .35)) / 2
            for name, score in (("same", 0), ("side", expected_side), ("opposite", 1)):
                self.assertAlmostEqual(scores[name]["score"], score, places=6)
            self.assertFalse(scores["away"]["valid"])
            self.assertEqual(scores["away"]["reason"], "insufficient_target_mass")
            maps = torch.load(str(root / "first/selected_maps.pt"))
            self.assertEqual(tuple(maps["A"].shape), (64, 64))
            self.assertTrue(torch.isfinite(maps["N"]).all())
            torch.testing.assert_close(maps["N"], maps["A"])
            for name in first["selected_artifacts"]:
                self.assertTrue((root / "first" / name).is_file())
            pose = first["selected_pose"]
            torch.testing.assert_close(torch.tensor(pose["world_to_camera"]) @ torch.tensor(pose["camera_to_world"]), torch.eye(4))
            with self.assertRaises(ValueError):
                evaluate(config_path, root / "first")
            with open(str(config_path)) as stream:
                config = json.load(stream)
            cases = [(dict(config, candidate_ids=[]), "no_candidates"),
                     (dict(config, candidate_ids=["away"]), "all_invalid")]
            for data, name in cases:
                path = config_path.parent / (name + ".json")
                path.write_text(json.dumps(data))
                result = evaluate(path, root / name)
                self.assertIsNone(result["selected_camera_id"])
                self.assertEqual(result["selection_reason"], "no_valid_candidates")
                self.assertIsNone(result["selected_artifacts"])

if __name__ == "__main__":
    unittest.main()
