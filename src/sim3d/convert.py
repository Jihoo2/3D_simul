import sys

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from sim3d import paths


def load_results(pt_path):
    return torch.load(pt_path, map_location="cpu")["smpl_params_global"]


def read_fps(video_path):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps


def split_body_pose(body_pose):
    return body_pose.reshape(-1, 21, 3)


def aa_to_quat(rotvec):
    shape = rotvec.shape[:-1]
    xyzw = Rotation.from_rotvec(rotvec.reshape(-1, 3)).as_quat()
    wxyz = xyzw[:, [3, 0, 1, 2]]
    return wxyz.reshape(*shape, 4)


def build_motion(params, fps):
    body = split_body_pose(params["body_pose"].numpy())
    return {
        "root_quat": aa_to_quat(params["global_orient"].numpy()),
        "joint_quat": aa_to_quat(body),
        "transl": params["transl"].numpy(),
        "fps": np.float32(fps),
    }


def save_npz(motion, out_path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **motion)


def convert(clip_id):
    params = load_results(paths.gvhmr_result_path(clip_id))
    fps = read_fps(paths.video_path(clip_id))
    out_path = paths.motion_path(clip_id)
    save_npz(build_motion(params, fps), out_path)
    return out_path


if __name__ == "__main__":
    print(convert(sys.argv[1]))
