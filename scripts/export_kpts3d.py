import time

import pandas as pd

from sim3d import blender_runner, paths


def usable_clips():
    df = pd.read_csv(paths.QUALITY_TABLE)
    key = "clip" if "clip" in df.columns else df.columns[0]
    return sorted(df.loc[df["usable"].astype(str).str.lower() == "true", key])


def done(clip_id):
    return (paths.clip_dir(clip_id) / "kpts3d.npz").exists()


def export(clip_id):
    try:
        blender_runner.run_blender(["retarget.py", "synth_render.py"], clip_id, "kpts3d")
        return True
    except Exception as e:
        print(f"[export] 실패 {clip_id}: {e}")
        return False


def main():
    jobs = [c for c in usable_clips() if not done(c)]
    start, ok = time.time(), 0
    for n, clip_id in enumerate(jobs, 1):
        ok += export(clip_id)
        print(f"[export] {n}/{len(jobs)} {clip_id} ({time.time() - start:.0f}초)")
    print(f"[export] 완료 {ok}/{len(jobs)}")


if __name__ == "__main__":
    main()
