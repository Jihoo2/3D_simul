import argparse
import csv
import json
import time

from sim3d import blender_runner, camera_fit, compose, convert, extract, paths, quality

MANIFEST = paths.META_DIR / "gmdcsa24_manifest.json"


def selected_clips():
    items = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return [(e["clip_id"], e["kind"]) for e in items if not e["skip"] and not e["prop"]]


def is_done(clip_id):
    return paths.quality_path(clip_id).exists()


def run_clip(clip_id, kind, render):
    extract.extract(clip_id)
    convert.convert(clip_id)
    blender_runner.retarget_and_export(clip_id)
    camera_fit.run(clip_id)
    if render:
        blender_runner.render_with_camera(clip_id)
        compose.compose(clip_id)
    return quality.save_quality(quality.clip_quality(clip_id, kind))


def collect_rows():
    return [json.loads(p.read_text()) for p in sorted(paths.OUTPUT_DIR.glob("*/quality.json"))]


def write_table(rows):
    if not rows:
        return None
    with open(paths.QUALITY_TABLE, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return paths.QUALITY_TABLE


def summarize(rows, failed):
    flagged = [r for r in rows if r["flags"]]
    print(f"\n[batch] 완료 {len(rows)}개 / 실패 {len(failed)}개 / 표시된 클립 {len(flagged)}개")
    for r in flagged:
        print(f"[batch]   {r['clip_id']}: {r['flags']} (발 {r['foot_fix_cm']}cm, 카메라 {r['cam_inlier']:.0%})")
    for clip_id, err in failed:
        print(f"[batch]   실패 {clip_id}: {err}")


def main(render, limit):
    todo = [c for c in selected_clips() if not is_done(c[0])][:limit]
    failed, start = [], time.time()
    print(f"[batch] 대상 {len(todo)}개 (렌더 {'함' if render else '안 함'})")
    for i, (clip_id, kind) in enumerate(todo, start=1):
        t0 = time.time()
        try:
            run_clip(clip_id, kind, render)
        except Exception as e:
            failed.append((clip_id, str(e).splitlines()[0][:120]))
        left = (time.time() - start) / i * (len(todo) - i) / 60
        print(f"[batch] {i}/{len(todo)} {clip_id} {time.time() - t0:.0f}초, 남은 시간 약 {left:.0f}분")
    rows = collect_rows()
    print(f"[batch] 품질표: {write_table(rows)}")
    summarize(rows, failed)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", action="store_true", help="비교 영상까지 만들기 (클립당 약 1.5분 추가)")
    ap.add_argument("--limit", type=int, default=None, help="앞에서부터 N개만 실행")
    args = ap.parse_args()
    main(args.render, args.limit)
