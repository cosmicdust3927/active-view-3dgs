"""Rank cameras by directional novelty and optionally report predictive uncertainty.

Input camera JSON is the existing camera_to_JSON export; no source images open.
This is an intentional COVER-inspired approximation, not COVER/OUGS reproduction.
"""
import argparse
import hashlib
import json
import math
import platform
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import torch

from utils.view_scoring import (aggregate_maps, camera_geometry, directional_novelty,
                                rank_candidates, recommend_views, validate_camera_entries, validate_splits)
from utils.view_uncertainty import estimate_dc_variance, predictive_score, uncertainty_options


def sha256(path):
    digest = hashlib.sha256()
    with open(str(path), "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    with open(str(path), encoding="utf-8-sig") as stream:
        return json.load(stream)


def git_output(*args):
    try:
        return subprocess.check_output(["git"] + list(args), cwd=str(Path(__file__).parent),
                                       stderr=subprocess.DEVNULL).decode().strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def load_inputs(config_path):
    config_path = Path(config_path).resolve()
    config = read_json(config_path)
    def resolve(value):
        path = Path(value).expanduser()
        return (config_path.parent / path).resolve() if not path.is_absolute() else path.resolve()
    model_path = resolve(config["model_path"])
    camera_path = resolve(config["cameras_path"])
    cameras = validate_camera_entries(read_json(camera_path))
    validate_splits(cameras, config)
    iteration = config.get("iteration", -1)
    if type(iteration) is not int or iteration == 0 or iteration < -1:
        raise ValueError("iteration must be -1 (latest) or a positive integer")
    if iteration == -1:
        iterations = [int(p.name.split("_")[-1]) for p in (model_path / "point_cloud").glob("iteration_*")
                      if p.name.split("_")[-1].isdigit() and (p / "point_cloud.ply").is_file()]
        if not iterations:
            raise ValueError("No point_cloud/iteration_*/point_cloud.ply found")
        iteration = max(iterations)
    ply_path = model_path / "point_cloud" / ("iteration_" + str(iteration)) / "point_cloud.ply"
    if not ply_path.is_file():
        raise ValueError("Checkpoint not found: " + str(ply_path))
    for key, default in (("chunk_size", 65536), ("max_image_size", 800)):
        value = config.get(key, default)
        if type(value) is not int or value < 1:
            raise ValueError(key + " must be a positive integer")
    near, far = config.get("history_near", 0.2), config.get("history_far", 100.0)
    if not math.isfinite(near) or not math.isfinite(far) or not 0 < near < far:
        raise ValueError("Require 0 < history_near < history_far")
    mass = config.get("min_target_mass", 1e-6)
    fraction = config.get("min_target_fraction", 0.0)
    if not math.isfinite(mass) or mass < 0 or not 0 <= fraction <= 1:
        raise ValueError("Invalid target contribution thresholds")
    degree = config.get("sh_degree", 3)
    if type(degree) is not int or not 0 <= degree <= 3:
        raise ValueError("sh_degree must match checkpoint and be 0..3")
    for key in ("antialiasing", "compute_cov3D_python", "white_background"):
        if type(config.get(key, False)) is not bool:
            raise ValueError(key + " must be boolean")
    uncertainty_options(config)
    return config, cameras, model_path, camera_path, ply_path, iteration


def renderer_camera(entry, max_size, device):
    from scene.cameras import MiniCam
    from utils.graphics_utils import getProjectionMatrix
    geometry = camera_geometry(entry, device)
    scale = min(1.0, max_size / max(entry["width"], entry["height"]))
    width = max(1, round(entry["width"] * scale))
    height = max(1, round(entry["height"] * scale))
    fovx, fovy = 2 * math.atan(geometry["tanx"]), 2 * math.atan(geometry["tany"])
    world_view = geometry["w2c"].t().contiguous()
    projection = getProjectionMatrix(0.01, 100.0, fovx, fovy).to(device).t().contiguous()
    # Existing 3DGS Camera stores transposed matrices and multiplies row vectors.
    return MiniCam(width, height, fovy, fovx, 0.01, 100.0, world_view, world_view @ projection)


def camera_pose(name, entry, camera):
    w2c = camera.world_view_transform.t()
    return {"camera_id": name, "camera_to_world": w2c.inverse().cpu().tolist(),
            "world_to_camera": w2c.cpu().tolist(),
            "position_world": camera.camera_center.cpu().tolist(),
            "convention": "column vectors; COLMAP +X right, +Y down, +Z forward",
            "input_camera": entry,
            "render_size": [camera.image_width, camera.image_height],
            "render_fov_radians": [camera.FoVx, camera.FoVy]}


@torch.no_grad()
def evaluate(config_path, output_path, *, num_select=None):
    if num_select is not None and (type(num_select) is not int or num_select < 1):
        raise ValueError("num_select must be a positive integer")
    config, entries, model_path, camera_path, ply_path, iteration = load_inputs(config_path)
    uncertainty = uncertainty_options(config)
    if num_select is not None and uncertainty is None:
        uncertainty = uncertainty_options(dict(config, uncertainty={}))
    output = Path(output_path).resolve()
    if output.exists():
        raise ValueError("Use a new output directory to avoid overwriting/stale artifacts: " + str(output))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the existing 3DGS renderer")
    from gaussian_renderer import render
    from scene.gaussian_model import GaussianModel
    from torchvision.utils import save_image

    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    model = GaussianModel(config.get("sh_degree", 3))
    model.load_ply(str(ply_path), use_train_test_exp=False)
    # No Scene creation: it opens candidate RGB and can write dataset-side point clouds.
    points = model.get_xyz.detach()
    if points.ndim != 2 or points.shape[1] != 3 or not torch.isfinite(points).all():
        raise ValueError("Invalid Gaussian positions")
    for attr in (model.get_opacity, model.get_scaling, model.get_rotation,
                 model.get_features_dc, model.get_features_rest):
        if not torch.isfinite(attr).all():
            raise ValueError("Nonfinite Gaussian attributes")
    if points.shape[0] == 0:
        raise ValueError("Cannot compute the center of an empty Gaussian model")
    # Each axis uses the median so distant floaters have limited influence.
    model_center = points.median(dim=0).values
    reference = model_center[None]
    white = torch.ones_like(points)
    geometry = {name: camera_geometry(entry, points.device,
                                     config.get("history_near", 0.2), config.get("history_far", 100.0))
                for name, entry in entries.items() if name in config["observed_ids"]}
    observed = [geometry[name] for name in sorted(geometry)]
    pipeline = SimpleNamespace(convert_SHs_python=False,
                               compute_cov3D_python=config.get("compute_cov3D_python", False),
                               debug=False, antialiasing=config.get("antialiasing", False))
    black = torch.zeros(3, dtype=points.dtype, device=points.device)
    rgb_background = torch.ones_like(black) if config.get("white_background", False) else black
    min_mass = config.get("min_target_mass", 1e-6)
    min_fraction = config.get("min_target_fraction", 0.0)
    max_size = config.get("max_image_size", 800)
    chunk_size = config.get("chunk_size", 65536)
    def render_rgb(camera):
        return render(camera, model, pipeline, rgb_background, separate_sh=False,
                      use_trained_exp=False)["render"]

    def uncertainty_camera(name):
        return renderer_camera(entries[name], uncertainty["max_image_size"], points.device)

    if uncertainty is not None:
        dc = model.get_features_dc
        calibration_views = [uncertainty_camera(name) for name in sorted(config["observed_ids"])]
        print("Estimating DC Fisher information from {} observed views".format(len(calibration_views)), flush=True)
        dc_variance = estimate_dc_variance(render_rgb, calibration_views, dc,
                                           uncertainty["probes"], uncertainty["damping"], uncertainty["seed"])

    def scalar_maps(camera, novelty):
        a_map = render(camera, model, pipeline, black, separate_sh=False,
                       override_color=white, use_trained_exp=False)["render"][0]
        # All Gaussians share one novelty value, so compositing it is alpha times that value.
        return a_map * novelty[0], a_map

    rows = []
    for name in sorted(config["candidate_ids"]):
        camera = renderer_camera(entries[name], max_size, points.device)
        novelty, history = directional_novelty(reference, camera.camera_center, observed, chunk_size)
        n_map, a_map = scalar_maps(camera, novelty)
        row = aggregate_maps(n_map, a_map, min_mass, min_fraction)
        row.update(camera_id=name, model_center_history=history,
                   render_width=camera.image_width, render_height=camera.image_height)
        if row["valid"]:
            # Use the original value for ranking, so rounding in the maps cannot break ties.
            row["score"] = novelty[0].item()
        rows.append(row)
        if uncertainty is None:
            print("{}: {} ({})".format(name, row["score"], row["reason"] or "valid"), flush=True)
        else:
            row.update(uncertainty_score=None, uncertainty_rank=None, uncertainty_reason=row["reason"])
            if row["valid"]:
                score = predictive_score(render_rgb, uncertainty_camera(name), dc, dc_variance,
                                         uncertainty["probes"], (uncertainty["seed"] + 1) % 2**63)
                if math.isfinite(score):
                    row["uncertainty_score"] = score
                else:
                    row["uncertainty_reason"] = "nonfinite_predictive_variance"
            if num_select is None:
                print("{}: direction={} uncertainty={} ({})".format(
                    name, row["score"], row["uncertainty_score"], row["uncertainty_reason"] or "valid"), flush=True)
    rows, selected = rank_candidates(rows)
    uncertainty_summary = None
    batch_selection = None
    if uncertainty is not None:
        ranked = sorted((row for row in rows if row["uncertainty_score"] is not None),
                        key=lambda row: (-row["uncertainty_score"], row["camera_id"]))
        for rank, row in enumerate(ranked, start=1):
            row["uncertainty_rank"] = rank
        uncertainty_summary = dict(uncertainty,
            method="Fixed checkpoint diagonal Fisher; mean RGB predictive variance; unit noise variance",
            parameter_group="SH DC only", scope="whole scene, including background",
            observed_view_count=len(calibration_views), valid_candidate_count=len(ranked),
            selected_camera_id=ranked[0]["camera_id"] if ranked else None,
            selected_artifact=None,
            observed_probe_seed=uncertainty["seed"], candidate_probe_seed=(uncertainty["seed"] + 1) % 2**63)
    if num_select is not None:
        recommendations = recommend_views(rows, entries, model_center, num_select)
        for recommendation in recommendations:
            name = recommendation["camera_id"]
            entry = entries[name]
            recommendation["pose"] = camera_pose(name, entry, renderer_camera(entry, max_size, points.device))
        batch_selection = {"requested_count": num_select, "selected_count": len(recommendations),
                           "eligible_count": uncertainty_summary["valid_candidate_count"],
                           "score": "0.5 * direction_score + 0.5 * uncertainty_percentile",
                           "pose_artifact": "recommended_poses.json",
                           "recommendations": recommendations}
    selected_pose = None
    selected_images = None
    # Output is new; checkpoint, input config and camera files remain read-only.
    output.mkdir(parents=True, exist_ok=False)
    if selected is not None:
        camera = renderer_camera(entries[selected], max_size, points.device)
        selected_pose = camera_pose(selected, entries[selected], camera)
        if batch_selection is None:
            novelty, _ = directional_novelty(reference, camera.camera_center, observed, chunk_size)
            n_map, a_map = scalar_maps(camera, novelty)
            rgb = render_rgb(camera)
            if not torch.isfinite(rgb).all():
                raise RuntimeError("Selected RGB contains nonfinite values")
            save_image(rgb, str(output / "selected_rgb.png"))
            save_image(n_map[None], str(output / "selected_novelty.png"))
            save_image(a_map[None], str(output / "selected_target.png"))
            torch.save({"N": n_map.cpu(), "A": a_map.cpu()}, str(output / "selected_maps.pt"))
            selected_images = ["selected_rgb.png", "selected_novelty.png", "selected_target.png", "selected_maps.pt"]
    if batch_selection is None and uncertainty_summary and uncertainty_summary["selected_camera_id"] is not None:
        name = uncertainty_summary["selected_camera_id"]
        rgb = render_rgb(renderer_camera(entries[name], max_size, points.device))
        if not torch.isfinite(rgb).all():
            raise RuntimeError("Uncertainty choice RGB contains nonfinite values")
        filename = "uncertainty_choice_rgb.png"
        save_image(rgb, str(output / filename))
        uncertainty_summary["selected_artifact"] = filename
    warnings = ["Frustum-center history is approximate: no past occlusion or training-time Gaussian tracking.",
                "Training provenance is user-declared; no independent training-log audit was performed.",
                "No image-quality improvement or reduction in capture count established.",
                "Full-model novelty uses one shared direction score. Background Gaussians are included; model alpha only determines eligibility."]
    if rows and not rows[0]["model_center_history"]["with_history"]:
        warnings.append("No observed camera has valid history at the model center; defined candidate directions receive the no-history score.")
    if config["provenance"]["mode"] == "sanity_only":
        warnings.append("SANITY ONLY: do not describe candidates as unseen by checkpoint training.")
    if config["provenance"]["pose_estimation_images"] != "observed_only" or config["provenance"]["initial_point_cloud_images"] != "observed_only":
        warnings.append("Pose/initial point cloud provenance differs from strict observed-only online acquisition.")
    source_files = [Path(__file__), Path(__file__).parent / "utils" / "view_scoring.py",
                    Path(__file__).parent / "utils" / "view_uncertainty.py",
                    Path(__file__).parent / "gaussian_renderer" / "__init__.py",
                    Path(__file__).parent / "scene" / "gaussian_model.py",
                    Path(__file__).parent / "scene" / "cameras.py",
                    Path(__file__).parent / "utils" / "graphics_utils.py"]
    result = {"selected_camera_id": selected, "selection_reason": "highest_valid_score" if selected else "no_valid_candidates",
              "selected_pose": selected_pose, "selected_artifacts": selected_images, "ranking": rows,
              "gaussian_count": points.shape[0], "target_gaussian_count": points.shape[0],
              "model_center_world": model_center.cpu().tolist(),
              "input_config": config, "resolved_model_path": str(model_path),
              "resolved_cameras_path": str(camera_path), "checkpoint_path": str(ply_path),
              "iteration": iteration, "warnings": warnings,
              "settings": {"score": "Model-center directional novelty; A=render(1) gates eligibility, N=A*n",
                           "direction": "Model center to camera",
                           "model_center_method": "coordinate-wise median of Gaussian centers",
                           "no_history_novelty": 1,
                           "undefined_candidate_direction_novelty": 0,
                           "history_near": config.get("history_near", 0.2),
                           "history_far": config.get("history_far", 100.0),
                           "history_visibility": "center in rectangular pinhole frustum; strict near/far",
                           "min_target_mass": min_mass, "min_target_fraction": min_fraction,
                           "max_image_size": max_size, "chunk_size": chunk_size,
                           "sh_degree": config.get("sh_degree", 3),
                           "rgb_background": [1, 1, 1] if config.get("white_background", False) else [0, 0, 0],
                           "render_projection_near": 0.01, "render_projection_far": 100.0,
                           "separate_sh": False, "use_trained_exp": False, "scalar_background": [0, 0, 0],
                           "pipeline": vars(pipeline), "tie_break": "lexicographic img_name", "seed": 0},
              "run": {"utc": datetime.now(timezone.utc).isoformat(), "command": " ".join(shlex.quote(v) for v in [sys.executable] + sys.argv),
                      "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
                      "gpu": torch.cuda.get_device_name(), "git_commit": git_output("rev-parse", "HEAD"),
                      "git_status": git_output("status", "--short"),
                      "sha256": {"checkpoint": sha256(ply_path), "cameras": sha256(camera_path),
                                 "config": sha256(config_path),
                                 "source": {str(p.relative_to(Path(__file__).parent)): sha256(p) for p in source_files}}}}
    if uncertainty_summary is not None:
        result["uncertainty"] = uncertainty_summary
        warnings.append("Uncertainty is a scene-level approximation with fixed geometry and DC color only. It is not a calibrated image error or OUGS's training-time object-aware result.")
    if batch_selection is not None:
        result["batch_selection"] = batch_selection
        if batch_selection["selected_count"] < num_select:
            warnings.append("Only {} candidates had valid scores for {} requested recommendations.".format(
                batch_selection["selected_count"], num_select))
        poses = [{
            "order": row["order"],
            "position_world": row["pose"]["position_world"],
            "camera_to_world_rotation": [axis[:3] for axis in row["pose"]["camera_to_world"][:3]],
        } for row in recommendations]
        pose_path = output / batch_selection["pose_artifact"]
        with pose_path.open("w", encoding="utf-8") as stream:
            json.dump({"coordinate_frame": "model_world", "position_units": "scene_units",
                       "camera_axes": "+X right, +Y down, +Z forward", "poses": poses},
                      stream, indent=2, allow_nan=False)
    with open(str(output / "results.json"), "w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
    with open(str(output / "run_config.json"), "w", encoding="utf-8") as stream:
        resolved_config = dict(config, model_path=str(model_path), cameras_path=str(camera_path), iteration=iteration)
        json.dump(resolved_config, stream, indent=2, ensure_ascii=False, allow_nan=False)
    with open(str(output / "README.md"), "w", encoding="utf-8") as stream:
        stream.write("# Candidate evaluation run\n\n")
        if batch_selection is not None:
            stream.write("Recommended camera poses ({} of {}): `{}`.\n\n".format(
                len(recommendations), num_select, batch_selection["pose_artifact"]))
        else:
            stream.write("Selected camera: `{}`\n\n".format(selected))
            if uncertainty_summary is not None:
                stream.write("Separate uncertainty choice: `{}`. Directional `score` and `rank` retain their prior meaning.\n\n".format(
                    uncertainty_summary["selected_camera_id"]))
        batch_arg = " --num-select {}".format(num_select) if num_select is not None else ""
        stream.write("Re-run from repository root with a NEW output directory:\n\n```bash\n{} evaluate_candidates.py --config {} --output <new-output>{}\n```\n\n".format(
            shlex.quote(sys.executable), shlex.quote(str(output / "run_config.json")), batch_arg))
        stream.write("Iteration: {}\n\nCommit: `{}`\n\n".format(iteration, result["run"]["git_commit"]))
        stream.write("Full options, input IDs, pose convention, source hashes and ranking: `results.json`.\n\n")
        if selected_images is not None:
            stream.write("N and A PNGs share a fixed [0,1] grayscale scale; selected_maps.pt holds raw scalar tensors.\n\n")
        stream.write("\n".join("- " + warning for warning in warnings) + "\n")
    if batch_selection is not None:
        print("Recommended camera positions ({}/{}), model world coordinates:".format(len(poses), num_select))
        for pose in poses:
            print("{order}. ({0:.6f}, {1:.6f}, {2:.6f})".format(*pose["position_world"], order=pose["order"]))
        print("Poses: {}. Scores: {}".format(pose_path, output / "results.json"))
    else:
        print("Selected: {}. Results: {}".format(selected, output / "results.json"))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="JSON config; relative input paths resolve beside config")
    parser.add_argument("--output", required=True, help="New output directory (never overwrite)")
    parser.add_argument("--num-select", type=int, help="Number of views to recommend using uncertainty and direction")
    args = parser.parse_args()
    if args.num_select is not None and args.num_select < 1:
        parser.error("--num-select must be a positive integer")
    evaluate(args.config, args.output, num_select=args.num_select)


if __name__ == "__main__":
    main()
