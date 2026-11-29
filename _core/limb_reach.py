"""Frame-local bounded joint corrections for wrist and ankle Reach."""

import math
import numpy as np
from .pose import unit

REACH_DAMPING = .15


def hinge_rotation(axis, angle):
    x, y, z = axis
    cross = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3) + math.sin(angle)*cross + (1.-math.cos(angle))*(cross @ cross)


def relax_limb(pose, joints, lengths, rest_hinge, goal, *, preserve_pose=False, posture_weight=.35, iterations=8,
               limit_posture=0.):
    """Bounded damped-Jacobian correction without selecting a new bend branch.

    An FK prior can retain the original pose during Reach, or soften impossible
    floor targets. Each local update stays inside a smooth angular trust region.
    """
    hip, knee, ankle = joints
    origin = pose.positions[hip]
    damping = ((posture_weight if preserve_pose else REACH_DAMPING)*sum(lengths))**2
    prior = (limit_posture*sum(lengths))**2
    total = np.zeros(4)

    def turn(vector):
        size = np.linalg.norm(vector)
        if size < 1e-12:
            return np.eye(3), vector
        # A trust region keeps the local Jacobian valid for large penetrations.
        angle = .35*math.tanh(size/.35)
        return hinge_rotation(vector/size, angle), vector*(angle/size)

    for _ in range(iterations):
        error = goal-pose.positions[ankle]
        if np.linalg.norm(error) <= 1e-9:
            break
        upper = pose.positions[knee]-origin
        lower = pose.positions[ankle]-pose.positions[knee]
        # Use the posed joint axis directly. Projecting a geometric plane at
        # every iteration can reverse it when the chain crosses a singularity.
        hinge = unit(pose.rotations[hip] @ rest_hinge, rest_hinge)
        x, y, z = upper+lower
        jacobian = np.column_stack((np.array([[0., z, -y], [-z, 0., x], [y, -x, 0.]]),
                                    np.cross(hinge, lower)))
        residual = error+jacobian@total if preserve_pose else error
        if np.any(prior > 0.):
            penalty = np.eye(4)*prior
            step = np.linalg.solve(jacobian.T@jacobian+damping*np.eye(4)+penalty,
                                   jacobian.T@error-prior*total)
        else:
            step = jacobian.T @ np.linalg.solve(jacobian@jacobian.T+damping*np.eye(3), residual)
            if preserve_pose:
                step -= total
        first, actual = turn(step[:3])
        second, knee_step = turn(hinge*step[3])
        total[:3] += actual
        total[3] += knee_step@hinge
        upper = first@upper
        lower = first@second@lower
        pose.positions[knee] = origin+upper
        pose.positions[ankle] = origin+upper+lower
        pose.rotations[hip] = first@pose.rotations[hip]
        pose.rotations[knee] = first@second@pose.rotations[knee]
