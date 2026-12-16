import numpy as np
from scipy.spatial.transform import Rotation

MIN_CUTOFF = 1.0
BETA = 2.0
D_CUTOFF = 1.0


def alpha(cutoff, fps):
    tau = 1.0 / (2 * np.pi * cutoff)
    return 1.0 / (1.0 + tau * fps)


def one_euro(x, fps, min_cutoff=MIN_CUTOFF, beta=BETA):
    out = np.empty_like(x)
    out[0], dx = x[0], np.zeros_like(x[0])
    a_d = alpha(D_CUTOFF, fps)
    for i in range(1, len(x)):
        dx = a_d * (x[i] - out[i - 1]) * fps + (1 - a_d) * dx
        a = alpha(min_cutoff + beta * np.abs(dx), fps)
        out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out


def zero_phase(x, fps, **kw):
    forward = one_euro(x, fps, **kw)
    return one_euro(forward[::-1], fps, **kw)[::-1].copy()


def align_signs(quat):
    q = quat.copy()
    for i in range(1, len(q)):
        flip = np.sum(q[i] * q[i - 1], axis=-1) < 0
        q[i][flip] *= -1
    return q


def smooth_rotvec(rotvec, fps):
    shape = rotvec.shape
    quat = Rotation.from_rotvec(rotvec.reshape(-1, 3)).as_quat().reshape(shape[0], -1, 4)
    quat = zero_phase(align_signs(quat), fps)
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    return Rotation.from_quat(quat.reshape(-1, 4)).as_rotvec().reshape(shape)


def smooth_params(params, fps):
    out = dict(params)
    out["global_orient"] = smooth_rotvec(params["global_orient"], fps)
    out["body_pose"] = smooth_rotvec(params["body_pose"], fps)
    out["transl"] = zero_phase(params["transl"], fps)
    return out
