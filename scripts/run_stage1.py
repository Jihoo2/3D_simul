import sys

from sim3d import blender_runner, compose, convert, extract


def run(clip_id):
    print(f"[1/4] GVHMR 추론: {extract.extract(clip_id)}")
    print(f"[2/4] 변환: {convert.convert(clip_id)}")
    print(f"[3/4] 리타게팅 + 렌더: {blender_runner.retarget_and_render(clip_id)}")
    print(f"[4/4] 비교 영상: {compose.compose(clip_id)}")


if __name__ == "__main__":
    run(sys.argv[1])
