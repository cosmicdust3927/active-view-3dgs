"""Read-only directional novelty; independent of the CUDA renderer (CPU testable).

Points: [G,3] world positions. Matrices: column-vector world-to-camera [4,4].
Directions always point FROM a Gaussian TO a camera, never the optical axis.
"""
import math
from itertools import groupby

import torch


def validate_splits(camera_ids, config):
    known = set(camera_ids)
    groups = {}
    for key in ("observed_ids", "candidate_ids", "evaluation_ids"):
        values = config.get(key, [] if key == "evaluation_ids" else None)
        if not isinstance(values, list) or any(not isinstance(v, str) for v in values):
            raise ValueError(key + " must be a list of string image names")
        if len(values) != len(set(values)):
            raise ValueError("Duplicate IDs in " + key)
        unknown = set(values) - known
        if unknown:
            raise ValueError("Unknown IDs in {}: {}".format(key, sorted(unknown)))
        groups[key] = set(values)
    for a, b in (("observed_ids", "candidate_ids"),
                 ("observed_ids", "evaluation_ids"), ("candidate_ids", "evaluation_ids")):
        if groups[a] & groups[b]:
            raise ValueError("Overlapping {} / {}".format(a, b))
    provenance = config.get("provenance", {})
    mode = provenance.get("mode")
    if mode not in ("sanity_only", "observed_only"):
        raise ValueError("provenance.mode must be sanity_only or observed_only")
    training = provenance.get("checkpoint_training_ids")
    if training is not None:
        if (not isinstance(training, list) or any(not isinstance(v, str) for v in training)
                or len(training) != len(set(training)) or set(training) - known):
            raise ValueError("Invalid checkpoint_training_ids")
    if mode == "observed_only":
        if training is None or set(training) != groups["observed_ids"]:
            raise ValueError("observed_only requires training IDs equal to observed_ids")
        if not provenance.get("training_evidence"):
            raise ValueError("observed_only requires a training_evidence description/path")
    for key in ("pose_estimation_images", "initial_point_cloud_images"):
        if provenance.get(key) not in ("observed_only", "all_images", "unknown"):
            raise ValueError("provenance.{} must declare observed_only/all_images/unknown".format(key))


def validate_camera_entries(entries):
    """Validate the existing utils.camera_utils.camera_to_JSON export format.

    Its position and rotation form C2W with COLMAP axes: +x right,+y down,+z forward.
    IDs are img_name, because uid/colmap_id may be shared intrinsics or reindexed.
    Only centered, undistorted pinhole cameras are supported by the renderer.
    """
    if not isinstance(entries, list):
        raise ValueError("Camera JSON must be a list")
    result = {}
    for entry in entries:
        name = entry.get("img_name")
        if not isinstance(name, str) or not name or name in result:
            raise ValueError("Empty, non-string or duplicate camera img_name")
        for key in ("width", "height"):
            if type(entry.get(key)) is not int or entry[key] < 1:
                raise ValueError("Invalid camera " + key)
        for key in ("fx", "fy"):
            if not math.isfinite(float(entry[key])) or entry[key] <= 0:
                raise ValueError("Invalid camera " + key)
        for key, size in (("cx", entry["width"]), ("cy", entry["height"])):
            if key in entry and not math.isclose(float(entry[key]), size / 2, abs_tol=1e-5):
                raise ValueError("Off-center principal points are unsupported")
        rotation = torch.as_tensor(entry["rotation"], dtype=torch.float64)
        position = torch.as_tensor(entry["position"], dtype=torch.float64)
        if (rotation.shape != (3, 3) or position.shape != (3,)
                or not torch.isfinite(rotation).all() or not torch.isfinite(position).all()):
            raise ValueError("Invalid camera rotation/position")
        if (not torch.allclose(rotation.t() @ rotation, torch.eye(3, dtype=rotation.dtype), atol=1e-4)
                or abs(torch.det(rotation).item() - 1) > 1e-4):
            raise ValueError("Camera rotation must be a proper orthonormal C2W rotation")
        result[name] = entry
    return result


def camera_geometry(entry, device="cpu", near=0.2, far=100.0):
    """Convert existing cameras.json C2W into explicit column-vector W2C."""
    c2w = torch.eye(4, dtype=torch.float32, device=device)
    c2w[:3, :3] = torch.tensor(entry["rotation"], dtype=torch.float32, device=device)
    c2w[:3, 3] = torch.tensor(entry["position"], dtype=torch.float32, device=device)
    return {"w2c": c2w.inverse(), "center": c2w[:3, 3].clone(),
            "tanx": entry["width"] / (2 * entry["fx"]),
            "tany": entry["height"] / (2 * entry["fy"]),
            "near": near, "far": far}


def in_frustum(points, camera):
    """Gaussian CENTER only, no occlusion test or Gaussian-extent test."""
    w2c = camera["w2c"]
    view = points @ w2c[:3, :3].t() + w2c[:3, 3]
    z = view[:, 2]
    return ((z > camera["near"]) & (z < camera["far"])
            & (view[:, 0].abs() <= z * camera["tanx"])
            & (view[:, 1].abs() <= z * camera["tany"]))


@torch.no_grad()
def directional_novelty(points, candidate_center, observed, chunk_size=65536, eps=1e-8):
    """[G] novelty=(1-max valid observed cosine)/2, no history -> 1.

    Streams over observed cameras and Gaussian chunks: no G x O x 3 allocation.
    A point coincident with the candidate has no direction: assign novelty 0.
    Coincident observed cameras provide no history. Nonfinite inputs are errors.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if points.ndim != 2 or points.shape[1] != 3 or not torch.isfinite(points).all():
        raise ValueError("points must be finite [G,3]")
    if candidate_center.shape != (3,) or not torch.isfinite(candidate_center).all():
        raise ValueError("candidate center must be finite [3]")
    novelty = torch.empty(points.shape[0], dtype=points.dtype, device=points.device)
    history_count = 0
    undefined_candidate_count = 0
    for start in range(0, points.shape[0], chunk_size):
        xyz = points[start:start + chunk_size]
        delta = candidate_center - xyz
        length = delta.norm(dim=1)
        direction = delta / length.clamp_min(eps)[:, None]
        best = torch.full_like(length, -1)
        has_history = torch.zeros_like(length, dtype=torch.bool)
        for camera in observed:
            old_delta = camera["center"] - xyz
            old_length = old_delta.norm(dim=1)
            valid = in_frustum(xyz, camera) & (old_length > eps)
            cosine = ((old_delta / old_length.clamp_min(eps)[:, None]) * direction).sum(dim=1)
            best = torch.maximum(best, torch.where(valid, cosine.clamp(-1, 1), best))
            has_history |= valid
        values = (1 - best.clamp(-1, 1)) / 2
        values[length <= eps] = 0
        novelty[start:start + chunk_size] = values
        history_count += int(has_history.sum().item())
        undefined_candidate_count += int((length <= eps).sum().item())
    return novelty, {"with_history": history_count,
                     "without_history": points.shape[0] - history_count,
                     "undefined_candidate_direction": undefined_candidate_count}


def aggregate_maps(novelty_map, target_map, min_mass=1e-6, min_fraction=0.0):
    """One channel [H,W]; sums use float64, no per-camera exposure correction."""
    if novelty_map.shape != target_map.shape or target_map.ndim != 2 or target_map.numel() == 0:
        raise ValueError("Expected equally shaped nonempty [H,W] scalar maps")
    if not math.isfinite(min_mass) or min_mass < 0 or not 0 <= min_fraction <= 1:
        raise ValueError("Invalid contribution thresholds")
    if not torch.isfinite(novelty_map).all() or not torch.isfinite(target_map).all():
        return {"score": None, "valid": False, "reason": "nonfinite_map",
                "target_mass": None, "target_fraction": None}
    # N and A share alpha weights, so 0 <= N <= A <= 1 (float rounding excepted).
    if ((novelty_map < -1e-5).any() or (target_map < -1e-5).any()
            or (target_map > 1 + 1e-5).any() or (novelty_map > target_map + 1e-5).any()):
        raise ValueError("Scalar maps violate 0 <= N <= A <= 1")
    mass = target_map.double().sum().item()
    fraction = mass / target_map.numel()
    result = {"score": None, "valid": False, "reason": None,
              "target_mass": mass, "target_fraction": fraction}
    if mass <= min_mass:
        result["reason"] = "insufficient_target_mass"
    elif fraction < min_fraction:
        result["reason"] = "insufficient_target_fraction"
    else:
        result.update(score=max(0.0, min(1.0, novelty_map.double().sum().item() / mass)), valid=True)
    return result


def rank_candidates(rows):
    """Descending score, exact ties -> lexicographic image name. Invalid rows last."""
    ordered = sorted(rows, key=lambda r: (not r["valid"],
                                         -r["score"] if r["valid"] else 0, r["camera_id"]))
    rank = 0
    for row in ordered:
        if row["valid"]:
            rank += 1
            row["rank"] = rank
        else:
            row["rank"] = None
    selected = next((row["camera_id"] for row in ordered if row["valid"]), None)
    return ordered, selected


def recommend_views(rows, cameras, model_center, count):
    """Greedy equal-weight selection with fixed uncertainty and angular novelty."""
    eligible = sorted((row for row in rows if row["valid"] and row.get("uncertainty_rank") is not None),
                      key=lambda row: row["camera_id"])
    if not eligible:
        return []

    # Give equal uncertainty scores the same percentile, including an all-tie pool.
    by_score = sorted(eligible, key=lambda row: row["uncertainty_score"])
    percentile = {}
    start = 0
    for _, group in groupby(by_score, key=lambda row: row["uncertainty_score"]):
        tied = list(group)
        midpoint = start + (len(tied) - 1) / 2
        normalized = midpoint / (len(eligible) - 1) if len(eligible) > 1 else 0.5
        percentile.update((row["camera_id"], normalized) for row in tied)
        start += len(tied)

    ids = [row["camera_id"] for row in eligible]
    offsets = torch.tensor([cameras[name]["position"] for name in ids], dtype=torch.float64) - model_center.cpu()
    lengths = offsets.norm(dim=1)
    directions = offsets / lengths.clamp_min(1e-8)[:, None]
    novelty = torch.tensor([row["score"] for row in eligible], dtype=torch.float64)
    uncertainty = torch.tensor([percentile[name] for name in ids], dtype=torch.float64)
    available = torch.ones(len(eligible), dtype=torch.bool)
    recommendations = []
    for order in range(1, min(count, len(eligible)) + 1):
        combined = (novelty + uncertainty) / 2
        index = combined.masked_fill(~available, -torch.inf).argmax().item()
        recommendations.append({
            "order": order, "camera_id": ids[index],
            "direction_score": novelty[index].item(),
            "uncertainty_score": eligible[index]["uncertainty_score"],
            "uncertainty_percentile": uncertainty[index].item(),
            "combined_score": combined[index].item(),
        })
        available[index] = False
        if lengths[index] > 1e-8:
            cosine = (directions * directions[index]).sum(dim=1).clamp(-1, 1)
            # The closest direction can come from a training image or a prior recommendation.
            novelty = torch.minimum(novelty, (1 - cosine) / 2)
    return recommendations
