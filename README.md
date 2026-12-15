# 3D_simul

**영상 한 편으로 사람 동작을 3D 캐릭터에 옮기고, 산업안전(쓰러짐 탐지)용 합성데이터를 만드는 파이프라인**

- 1단계: 촬영 영상 → 3D 자세추정(GVHMR) → MPFB 캐릭터 리타게팅 → 비교 영상 ✅
- 2단계: 동작 × 캐릭터 × CCTV 카메라 × 환경 무작위 조합 렌더 → 자동 라벨(박스·17점·상태) 🔜
- 3단계: 실데이터 / 합성 / 혼합 학습 후 같은 실데이터 테스트셋으로 비교 🔜

결과 영상: [docs/media/stage1_test_01_compare.mp4](docs/media/stage1_test_01_compare.mp4) (원본 · 2D 스켈레톤 · 캐릭터)

---

## 1. 폴더 구조

```
3D_simul/
├── src/sim3d/
│   ├── paths.py            경로 관리 (모든 경로는 여기서만)
│   ├── extract.py          GVHMR 실행 (원본 코드는 호출만)
│   ├── convert.py          .pt → 쿼터니언 npz (+골반 높이, 관절 위치, 해상도)
│   ├── compose.py          3분할 비교 영상 합성
│   ├── blender_runner.py   WSL에서 Windows Blender를 화면 없이 실행
│   └── blender/            Blender 안에서 실행되는 스크립트
│       ├── make_tpose.py           MPFB 리그를 T포즈로 맞춰 tpose_ref 저장 (캐릭터마다 1회)
│       ├── retarget.py             SMPL 회전 → MPFB 리그 (핵심)
│       ├── render.py               캐릭터 애니메이션 PNG 렌더
│       ├── show_smpl_skeleton.py   (검증) GVHMR 관절을 구로 표시
│       └── diagnose.py             (검증) 부위별 뼈 방향 오차 측정
├── scripts/run_stage1.py   1단계 전체 실행 진입점
├── docs/                   매핑 표(bone_map.md), 결과 영상
├── data/ outputs/ blender/ third_party/   ← git 제외
```

단계 사이 파일 규칙 (클립 이름 `clip_id` 하나로 모든 위치가 정해짐)

```
data/videos/{clip_id}.mp4                    입력
third_party/GVHMR/outputs/demo/{clip_id}/    GVHMR 결과 (hmr4d_results.pt, preprocess/vitpose.pt)
outputs/{clip_id}/smpl_rot.npz               변환 결과
outputs/{clip_id}/character_frames/*.png     렌더 결과
outputs/{clip_id}/compare.mp4                비교 영상
```

## 2. 환경 준비 (컴퓨터마다 1회)

```bash
# conda 환경 (Miniforge)
cd ~/3D_simul/third_party && git clone https://github.com/zju3dv/GVHMR && cd GVHMR
conda create -y -n gvhmr python=3.10 && conda activate gvhmr
pip install chumpy --no-build-isolation      # chumpy 빌드 오류 회피
pip install -r requirements.txt && pip install -e .
conda install -y -c conda-forge ffmpeg
```

- 모델 파일은 `third_party/GVHMR/inputs/checkpoints/`에 둔다 (SMPL·SMPL-X는 공식 사이트 가입 후 다운로드, 재배포 금지라 git 제외).
- Blender 5.2 + MPFB 확장 + makehuman system assets. 캐릭터 파일은 `blender/character_mpfb.blend`
  (카메라·조명·바닥, `tpose_ref` 액션 포함).
- Blender 위치가 다르면 `export BLENDER_EXE="/mnt/c/.../blender.exe"`.

## 3. 실행

```bash
cd ~/3D_simul && conda activate gvhmr
PYTHONPATH=src python scripts/run_stage1.py test_01
```

단계별로 따로 실행할 때

```bash
PYTHONPATH=src python -m sim3d.extract test_01
PYTHONPATH=src python -m sim3d.convert test_01
PYTHONPATH=src python -m sim3d.blender_runner test_01
PYTHONPATH=src python -m sim3d.compose test_01
```

## 4. 단계별 의사코드

### convert.py
```
params = GVHMR 결과의 smpl_params_global (세계 좌표 기준)
root_quat  = 축-각도 → 쿼터니언(w,x,y,z)        # 골반 회전
joint_quat = body_pose(63)을 (21,3)로 나눠 쿼터니언  # 관절 21개, 부모 기준 회전
joints     = SMPL-X 모델로 프레임별 관절 22개 위치 계산 (바닥 = 첫 프레임 최저점)
rest_joints = 촬영자 체형으로 기준 자세 관절 위치 계산
pelvis_height = 첫 프레임 골반 높이
npz로 저장 (+ fps, 영상 해상도)
```

### retarget.py (핵심)
```
ref  = tpose_ref 액션에서 MPFB 본별 T포즈 방향
corr = 팔다리 본만: MPFB T포즈 방향 → SMPL 기준 자세 방향 보정 회전
for 프레임:
    W[i] = 부모 회전들을 차례로 곱한 SMPL 관절 i의 월드 회전 (FK), Y-up → Z-up 변환
    for MPFB 본 b (부모부터):
        목표 월드 회전 = W[매핑된 관절] × corr[b] × ref[b]    # 척추는 위아래 관절 회전을 slerp로 섞음
        로컬 회전 = 부모 기준으로 되돌린 값 → 키프레임
    루트 이동 = SMPL 이동량 × (캐릭터 골반 높이 / 촬영자 골반 높이)
접지:
    무릎 위 몸과 무릎 아래의 최저점 차이로 접촉 부위 판단 (15cm↓ 엉덩이, 25cm↑ 발, 사이는 보간)
    접촉 부위를 바닥(Z=0)에 맞추고, 바닥 아래로 파묻힌 발은 두 관절 IK로 무릎을 굽혀 올림
    보정값은 앞뒤 5프레임 평균으로 떨림 제거
```

### compose.py
```
for 프레임:
    패널1 = 원본
    패널2 = 원본 + GVHMR 전처리의 ViTPose 17점 스켈레톤
    패널3 = 캐릭터 렌더
    높이 960으로 맞춰 가로로 이어 붙임
mp4(H.264)로 저장
```

## 5. 문제 해결 기록 (test_01, 앉기 동작)

| 문제 | 측정 | 원인 | 해결 |
|---|---|---|---|
| 앉으면 몸이 뜸 | 최대 13cm | 촬영자와 캐릭터의 체형 차이 | 골반 높이 비율로 이동량 보정 |
| 팔다리가 틀어짐 | 4~18도 (항상 일정) | SMPL 기준 자세가 완벽한 T포즈가 아님 | 팔다리에 기준 자세 보정 회전 |
| 앉을수록 몸통이 숙여짐 | 11.9 → 26.8도 | 척추 매핑 위치 | 척추 높이 비율로 재분배 |
| 엉덩이가 뜸 | 10.8cm | **GVHMR 추정 자체의 오차** (발이 엉덩이보다 낮음) | 접촉 판단 + 두 관절 IK |
| 허리 꺾임 | 한 관절에 회전 집중 | 골반과 허리 회전 차이 | slerp로 척추 분산 |
| 가슴·목 접힘 | spine01 60.8도, neck03 63.3도 | 척추에도 기준 자세 보정을 넣음 | 보정을 팔다리에만 적용 |

검증 도구: `show_smpl_skeleton.py`(정답 관절 표시), `diagnose.py`(부위별 각도 오차), 프레임별 최저점 측정.

## 6. 한계

- 접지 보정은 몸 어딘가가 항상 바닥에 닿아 있다고 가정한다 (점프 같은 동작은 바닥에 눌림).
- 손 위치는 맞추지 않는다 (팔 길이가 달라 손이 무릎을 약간 뚫거나 뜰 수 있음).
- 척추·팔의 01/02 분할 본에 비틀림을 나눠 넣지 않는다.
