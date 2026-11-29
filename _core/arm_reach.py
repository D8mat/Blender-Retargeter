"""FK-guided and rest-calibrated wrist placement."""

import numpy as np

from .pose import UP, bone_frame, smoothstep, swing, unit
from .limb_reach import relax_limb


def softened_goal(origin, goal, bounds):
    vector = goal - origin
    distance = np.linalg.norm(vector)
    low, high = bounds
    margin = .012 * high
    if low + margin <= distance <= high - margin:
        return goal

    def positive(value):
        if value <= -margin:
            return 0.
        if value >= margin:
            return value
        return (value + margin)**2 / (4. * margin)

    bounded = low + positive(distance - low) - positive(distance - high)
    return origin + bounded * unit(vector, -UP)


def reachable_distance(distance, fk_distance, first, second):
    low = abs(first - second) + 1e-7
    high = first + second - 1e-7
    # Preserve FK throughout the interior. Ease into the physical limit only
    # when the goal moves away from the FK distance toward that limit.
    width = .025 * high
    lower = min(width, max(0., fk_distance - low) * .9)
    upper = min(width, max(0., high - fk_distance) * .9)
    if lower > 1e-8 and distance < low + lower:
        fraction = np.clip((distance - low + lower) / (2 * lower), 0., 1.)
        return low + lower * fraction**2
    if upper > 1e-8 and distance > high - upper:
        fraction = np.clip((high + upper - distance) / (2 * upper), 0., 1.)
        return high - upper * fraction**2
    return float(np.clip(distance, low, high))


def place_fk_wrist(pose, limb, offset):
    shoulder, elbow, wrist = limb.joints
    origin = pose.positions[shoulder]
    before = pose.positions[wrist] - origin
    old_first = pose.positions[elbow] - origin
    old_second = pose.positions[wrist] - pose.positions[elbow]
    axis = unit(before, unit(old_first, -UP))
    bend = old_first - axis * (old_first @ axis)
    bend_height = np.linalg.norm(bend)
    first, second = limb.lengths
    influence = smoothstep(bend_height / (.12 * min(first, second)))
    offset = offset * influence
    if bend_height < 1e-9 or np.linalg.norm(offset) < 1e-8:
        return

    requested = before + offset
    direction = unit(requested, axis)
    distance = reachable_distance(np.linalg.norm(requested), np.linalg.norm(before), first, second)
    pole = swing(axis, direction) @ (bend / bend_height)
    along = (first**2 - second**2 + distance**2) / (2 * distance)
    new_first = along * direction + np.sqrt(max(0., first**2 - along**2)) * pole
    new_second = distance * direction - new_first
    endpoint = origin + distance * direction
    end_shift = endpoint - pose.positions[wrist]
    pose.positions[elbow] = origin + new_first
    pose.positions[wrist] = endpoint
    pose.rotations[shoulder] = swing(old_first, new_first) @ pose.rotations[shoulder]
    pose.rotations[elbow] = swing(old_second, new_second) @ pose.rotations[elbow]
    for child in limb.children:
        pose.positions[child] += end_shift


def place_calibrated_wrist(pose, limb, goal, weight, rest_pole, rest_axis):
    if weight <= 0.:
        return False
    shoulder, elbow, wrist = limb.joints
    if np.linalg.norm(goal - pose.positions[wrist]) <= 1e-8:
        return False
    previous = pose.positions[wrist].copy()
    hinge = unit(np.cross(unit(rest_axis, -UP), rest_pole), bone_frame(rest_axis)[:, 0])
    requested = previous + weight*(goal-previous)
    # A single regularized step has a bounded response to rapid changes in
    # unreachable wrist goals. Repeated endpoint fitting can change branches.
    relax_limb(pose, limb.joints, limb.lengths, hinge, requested, preserve_pose=True, iterations=1)
    shift = pose.positions[wrist] - previous
    for child in limb.children:
        pose.positions[child] += shift
    return True
