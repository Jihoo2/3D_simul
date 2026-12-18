import argparse
import time

import pandas as pd

from sim3d import blender_runner, paths

N_VIEWS = 5


def usable_clips():
    df = pd.read_csv(paths.QUALITY_TABLE)
    key = "clip" if "clip" in df.columns else df.columns[0]
    usable = df["usable"].astype(str).str.lower() == "true"
    return sorted(df.loc[usable, key])


def seeds_for(index):
    return [index * 10 + k for k in range(1, N_VIEWS + 1)]


def done(clip_id, seed):
    return (paths.clip_dir(clip_id) / "synth" / f"view_{seed:03d}" / "labels.json").exists()


def render_view(clip_id, seed):
    try:
        blender_runner.run_blender(["retarget.py", "synth_render.py"], clip_id, str(seed))
        return True
    except Exception as e:
        print(f"[run_synth] 실패 {clip_id} view {seed}: {e}")
        return False


def main(limit):
    clips = usable_clips()[:limit]
    jobs = [(c, s) for i, c in enumerate(clips) for s in seeds_for(i) if not done(c, s)]
    print(f"[run_synth] 클립 {len(clips)}개, 남은 시점 {len(jobs)}개")
    start, ok = time.time(), 0
    for n, (clip_id, seed) in enumerate(jobs, 1):
        ok += render_view(clip_id, seed)
        eta = (time.time() - start) / n * (len(jobs) - n) / 60
        print(f"[run_synth] {n}/{len(jobs)} {clip_id} view {seed} (남은 시간 약 {eta:.0f}분)")
    print(f"[run_synth] 완료 {ok}/{len(jobs)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    main(parser.parse_args().limit)
