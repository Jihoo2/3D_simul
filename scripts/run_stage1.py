import sys

from sim3d import blender_runner, camera_fit, compose, convert, extract


def run(clip_id):
    print(f"[1/6] GVHMR 추론: {extract.extract(clip_id)}")
    print(f"[2/6] 변환(+떨림 제거): {convert.convert(clip_id)}")
    print(f"[3/6] 리타게팅 + 관절 내보내기: {blender_runner.retarget_and_export(clip_id)}")
    print(f"[4/6] 카메라 맞추기: {camera_fit.run(clip_id)}")
    print(f"[5/6] 원본 시점 렌더: {blender_runner.render_with_camera(clip_id)}")
    print(f"[6/6] 비교 영상: {compose.compose(clip_id)}")


if __name__ == "__main__":
    run(sys.argv[1])
