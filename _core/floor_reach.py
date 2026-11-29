"""Fit ankle clearance using a calibrated flexion direction."""

import math
import numpy as np

from .limb_reach import relax_limb
from .pose import UP, rotation_fraction, smoothstep, swing, unit
from .reach_geometry import projected


def place_floor(pose, skeleton, side, rest_hinge, goal):
    """Separate ankle aim and flexion while keeping both segment lengths."""
    hip, knee, ankle = skeleton.legs[side][:3]
    positions, rotations = pose.positions, pose.rotations
    adjustment = goal - positions[ankle]
    lift = float(np.linalg.norm(adjustment))
    if lift <= 1e-9:
        return
    origin = positions[hip]
    upper = positions[knee]-origin
    lower = positions[ankle]-positions[knee]
    first, second = skeleton.lengths[side]
    span = first+second
    vector = goal-origin
    radius = float(np.linalg.norm(vector))
    direction = unit(vector, unit(upper+lower, unit(upper, -UP)))
    width_squared = (.01*span)**2
    confidence = smoothstep(radius*radius/width_squared)
    old_direction = unit(upper+lower, direction)
    inner_limit = abs(first-second)
    distance = float(np.clip(radius, inner_limit, span))
    # A small radial change can rotate a deeply folded knee by a large angle.
    confidence *= smoothstep((distance-inner_limit)/(.35*min(first, second)))
    along, height_squared = 0., 0.
    if distance > 1e-10*span:
        along = (first*first-second*second+distance*distance)/(2.*distance)
        height_squared = max(0., first*first-along*along)
    confidence *= smoothstep(height_squared/(4.*width_squared))

    analytic = None
    if confidence > 0.:
        height = math.sqrt(height_squared)
        reference = unit(np.cross(rotations[hip]@rest_hinge, old_direction), np.zeros(3))
        observed = projected(upper, old_direction)
        observed_height = float(np.linalg.norm(observed))
        # At extension the measured pole carries little useful information.
        # Assign new flexion to the posed hinge and fade in geometric steering
        # as the incoming hip-knee and hip-ankle directions separate.
        # Ramp between approximately 2 and 20 degrees of thigh/chain alignment.
        geometry = smoothstep((observed_height/first-.035)/.307)
        pole = height * observed / max(observed_height, .01*span)
        flexion = max(0., height-observed_height)
        if flexion > 0. and along > 0. and distance > along:
            forward = float(observed@reference)
            perpendicular = observed-forward*reference
            required = math.sqrt(max(0., height_squared-float(perpendicular@perpendicular)))
            # Increase signed flexion through the calibrated plane. Passing
            # through an authored reverse bend has a finite angular cost;
            # bound the extra motion by the amount of flexion requested.
            advance = min(required-forward, 2.*flexion)
            steered = observed+advance*reference
            closure = smoothstep(min(along, distance-along)/(.1*min(first, second)))
            steer = (1.-geometry)*closure
            pole += steer*(steered-pole)
        pole_length = float(np.linalg.norm(pole))
        if pole_length > 1e-9:
            # Recover exact contact for small pole residuals. Approach a
            # cancelling pole continuously instead of normalizing it to full bend.
            match = smoothstep((pole_length/height-.50)/.40)
            pole *= 1.+match*(height/pole_length-1.)
        confidence *= smoothstep((old_direction@direction+.8)/.3)
        if pole_length > 1e-9:
            pole = swing(old_direction, direction)@pole
        sq = min(float(pole@pole), height_squared)
        upper_aim = math.copysign(math.sqrt(max(0., first*first-sq)), along)
        lower_aim = math.copysign(math.sqrt(max(0., second*second-sq)), distance-along)
        new_upper = upper_aim*direction+pole
        new_lower = lower_aim*direction-pole
        alignment = min(float(upper@new_upper)/(first*first), float(lower@new_lower)/(second*second))
        confidence *= smoothstep((alignment-.45)/.35)
        analytic = (swing(upper, new_upper)@rotations[hip],
                    swing(lower, new_lower)@rotations[knee])
        if confidence >= 1.:
            rotations[hip], rotations[knee] = analytic
            positions[knee] = origin+new_upper
            positions[ankle] = origin+new_upper+new_lower
            return

    # A degenerate or unreachable circle cannot supply a stable knee pole.
    # Retain the existing bounded fallback there, with a smooth workspace prior.
    excess = max(0., radius-span, inner_limit-radius)
    prior = .15*smoothstep(excess/(.1*span))
    relax_limb(pose, (hip, knee, ankle), (first, second), rest_hinge, goal,
               limit_posture=prior)
    if analytic is not None:
        for joint, target_rotation in zip((hip, knee), analytic):
            rotations[joint] = (rotation_fraction(target_rotation@rotations[joint].T, confidence)
                                @rotations[joint])
        positions[knee] = origin+rotations[hip]@skeleton.offsets[knee]
        positions[ankle] = positions[knee]+rotations[knee]@skeleton.offsets[ankle]
