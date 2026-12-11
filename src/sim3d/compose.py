import subprocess
import sys

import cv2
import torch

from sim3d import paths

PANEL_HEIGHT = 960
KEYPOINT_CONF = 0.3
COCO_EDGES = [
    (0, 5), (0, 6), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
]
LINE_COLOR = (0, 220, 255)
POINT_COLOR = (0, 80, 255)


def read_video(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    ok, frame = cap.read()
    while ok:
        frames.append(frame)
        ok, frame = cap.read()
    cap.release()
    return frames


def read_image_dir(folder):
    return [cv2.imread(str(p)) for p in sorted(folder.glob("*.png"))]


def load_keypoints(clip_id):
    return torch.load(paths.vitpose_path(clip_id), map_location="cpu").numpy()


def to_point(kp):
    return int(kp[0]), int(kp[1])


def draw_skeleton(frame, kps):
    out = frame.copy()
    for a, b in COCO_EDGES:
        if kps[a, 2] > KEYPOINT_CONF and kps[b, 2] > KEYPOINT_CONF:
            cv2.line(out, to_point(kps[a]), to_point(kps[b]), LINE_COLOR, 6, cv2.LINE_AA)
    for kp in kps:
        if kp[2] > KEYPOINT_CONF:
            cv2.circle(out, to_point(kp), 9, POINT_COLOR, -1, cv2.LINE_AA)
    return out


def fit_height(img, height):
    width = round(img.shape[1] * height / img.shape[0])
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)


def add_label(img, text):
    cv2.putText(img, text, (24, 56), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 4, cv2.LINE_AA)
    return img


def make_panel(frame, text):
    return add_label(fit_height(frame, PANEL_HEIGHT), text)


def compose_frame(original, kps, character):
    return cv2.hconcat([
        make_panel(original, "Input"),
        make_panel(draw_skeleton(original, kps), "2D Pose"),
        make_panel(character, "Retarget"),
    ])


def write_raw(frames, path, fps):
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for frame in frames:
        writer.write(frame)
    writer.release()


def to_h264(src, dst):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", str(dst)], check=True)
    src.unlink()


def compose(clip_id):
    originals = read_video(paths.video_path(clip_id))
    characters = read_image_dir(paths.character_frames_dir(clip_id))
    keypoints = load_keypoints(clip_id)
    count = min(len(originals), len(characters), len(keypoints))
    frames = [compose_frame(originals[i], keypoints[i], characters[i]) for i in range(count)]
    out = paths.compare_video_path(clip_id)
    raw = out.with_suffix(".raw.mp4")
    fps = cv2.VideoCapture(str(paths.video_path(clip_id))).get(cv2.CAP_PROP_FPS)
    write_raw(frames, raw, fps)
    to_h264(raw, out)
    return out


if __name__ == "__main__":
    print(compose(sys.argv[1]))
