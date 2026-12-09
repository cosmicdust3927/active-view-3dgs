"""Create a tiny UNTRAINED Gaussian checkpoint and known-pose cameras; no images."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch


def make_fixture(output):
    from scene.gaussian_model import GaussianModel
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    model = GaussianModel(0)
    device = "cuda"
    # Centers differ so the shared model-center score also differs from the score at the origin.
    model._xyz = torch.tensor([[0., 0., 0.], [0., 0., -.35]], device=device)
    model._features_dc = torch.ones((2, 1, 3), device=device) * .5
    model._features_rest = torch.empty((2, 0, 3), device=device)
    model._opacity = torch.tensor([[2.2], [4.6]], device=device)
    model._scaling = torch.log(torch.tensor([[.12]*3, [.24]*3], device=device))
    model._rotation = torch.tensor([[1., 0., 0., 0.]]*2, device=device)
    model.active_sh_degree = 0
    model.save_ply(str(output / "model" / "point_cloud" / "iteration_1" / "point_cloud.ply"))
    def camera(name, position, rotation):
        return {"id": name, "img_name": name, "width": 64, "height": 64,
                "fx": 48., "fy": 48., "position": position, "rotation": rotation}
    identity = torch.eye(3).tolist()
    cameras = [camera("observed_front", [0., 0., -2.], identity),
               camera("same", [0., 0., -2.], identity),
               camera("side", [2., 0., 0.], [[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]]),
               camera("opposite", [0., 0., 2.], [[-1., 0., 0.], [0., 1., 0.], [0., 0., -1.]]),
               camera("away", [0., 0., -2.], [[-1., 0., 0.], [0., 1., 0.], [0., 0., -1.]])]
    config = {"model_path": "model", "cameras_path": "cameras.json", "iteration": 1, "sh_degree": 0,
              "observed_ids": ["observed_front"], "candidate_ids": ["same", "side", "opposite", "away"],
              "evaluation_ids": [],
              "max_image_size": 64, "chunk_size": 1, "min_target_mass": 1e-6,
              "min_target_fraction": 0.0,
              "provenance": {"mode": "sanity_only", "checkpoint_training_ids": None,
                             "training_evidence": "Synthetic untrained two-Gaussian fixture; front is simulated history",
                             "pose_estimation_images": "unknown", "initial_point_cloud_images": "unknown"}}
    for name, data in (("cameras.json", cameras), ("config.json", config)):
        with open(str(output / name), "w") as stream:
            json.dump(data, stream, indent=2)
    return output / "config.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(make_fixture(args.output))
