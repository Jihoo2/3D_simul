import sys

import cv2
import numpy as np
import smplx
import torch
from scipy.spatial.transform import Rotation

from sim3d import paths
from sim3d.smooth import smooth_params


def load_results(pt_path):
    return torch.load(pt_path, map_location="cpu")["smpl_params_global"]


def read_fps(video_path):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps


def read_size(video_path):
    cap = cv2.VideoCapture(str(video_path))
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    return size


def split_body_pose(body_pose):
    return body_pose.reshape(-1, 21, 3)


def aa_to_quat(rotvec):
    shape = rotvec.shape[:-1]
    xyzw = Rotation.from_rotvec(rotvec.reshape(-1, 3)).as_quat()
    wxyz = xyzw[:, [3, 0, 1, 2]]
    return wxyz.reshape(*shape, 4)


def load_body_model(batch_size):
    model_dir = paths.GVHMR_DIR / "inputs" / "checkpoints" / "body_models"
    return smplx.create(str(model_dir), model_type="smplx", gender="neutral",
                        use_pca=False, num_betas=10, batch_size=batch_size)


@torch.no_grad()
def run_body_model(params):
    model = load_body_model(params["transl"].shape[0])
    return model(**{k: v.float() for k, v in params.items()})


@torch.no_grad()
def rest_joints(params):
    model = load_body_model(1)
    return model(betas=params["betas"][:1].float()).joints[0, :22].numpy()


def joints_above_floor(out):
    joints = out.joints[:, :22].numpy().copy()
    joints[..., 1] -= out.vertices[0, :, 1].min().item()
    return joints


def build_motion(params, fps, size):
    body = split_body_pose(params["body_pose"].numpy())
    joints = joints_above_floor(run_body_model(params))
    return {
        "root_quat": aa_to_quat(params["global_orient"].numpy()),
        "joint_quat": aa_to_quat(body),
        "transl": params["transl"].numpy(),
        "fps": np.float32(fps),
        "video_size": np.array(size, dtype=np.int32),
        "joints": joints,
        "rest_joints": rest_joints(params),
        "pelvis_height": np.float32(joints[0, 0, 1]),
    }


def smoothed(params, fps):
    keys = ("global_orient", "body_pose", "transl")
    out = smooth_params({k: params[k].numpy() for k in keys}, fps)
    return {**params, **{k: torch.from_numpy(out[k]).float() for k in keys}}


def save_npz(motion, out_path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **motion)


def convert(clip_id):
    params = load_results(paths.gvhmr_result_path(clip_id))
    video = paths.video_path(clip_id)
    out_path = paths.motion_path(clip_id)
    fps = read_fps(video)
    save_npz(build_motion(smoothed(params, fps), fps, read_size(video)), out_path)
    return out_path


if __name__ == "__main__":
    print(convert(sys.argv[1]))
