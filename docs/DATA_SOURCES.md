# 데이터 출처

| 데이터셋 | 용도 | 라이선스 | 출처 |
|---|---|---|---|
| 직접 촬영 | 1단계 시연 | 본인 촬영 | - |
| GMDCSA-24 | 합성데이터 동작 소스 | CC BY 4.0 | Ekram Alam 외, DOI: 10.5281/zenodo.13354453 |
| CAUCAFall | 3단계 실데이터 테스트셋 | CC BY 4.0 | Jose Camilo Eraso 외, DOI: 10.17632/7w7fccy7ky.5 |

라이선스 원문: https://creativecommons.org/licenses/by/4.0/

## 변형 여부
- **GMDCSA-24**: 원본 영상에서 GVHMR로 3D 동작을 추출하고 MPFB 캐릭터로 리타게팅해 합성 이미지를 생성함 (변형).
- **CAUCAFall**: 변형 없이 평가용 테스트셋으로만 사용함. 학습에 사용하지 않음.

## 원칙
- 원본 영상은 저장소에 올리지 않는다 (`data/`는 git 제외).
- 동작 소스(GMDCSA-24)와 테스트셋(CAUCAFall)은 사람·장소·카메라가 다른 별개 데이터셋으로 유지해 평가 점수가 부풀려지지 않게 한다.

## 부품별 라이선스와 상업화 대비

이 프로젝트는 **비상업 포트폴리오**다. 연구용 라이선스 부품을 쓰지만, 상업화할 때 바꿔 끼울 수 있게 단계별로 나눠 설계했다.

| 부품 | 현재 사용 | 라이선스 | 상업 사용 | 상업화 시 교체 후보 |
|---|---|---|---|---|
| 몸 모델 | SMPL-X | 비상업 연구용 (상업 학습도 금지) | ❌ | Anny (Apache 2.0, MakeHuman 기반) |
| 영상 → 3D | GVHMR | 비상업 연구용 | ❌ | 합성데이터로 직접 학습한 모델 |
| 2D 키포인트 | ViTPose (GVHMR 내장) | Apache 2.0 | ✅ | 그대로 또는 RTMPose |
| 탐지 모델 (예정) | YOLO-Pose (Ultralytics) | AGPL-3.0 | ⚠️ 소스 공개 또는 유료 | RTMPose / 자체 모델 |
| 캐릭터 | MPFB2 (MakeHuman 에셋) | CC0 | ✅ | 그대로 |
| 동작 데이터 | GMDCSA-24 | CC BY 4.0 | ✅ 출처 표기 | 직접 촬영 모캡 |
| 테스트 데이터 | CAUCAFall | CC BY 4.0 | ✅ 출처 표기 | 그대로 |

- SMPL로 만든 데이터로 학습한 모델도 상업적으로 쓸 수 없다 → 상업화는 데이터 생성 단계부터 교체해야 한다.
- 현재 동작 데이터는 GVHMR 결과에서 나왔으므로 상업용으로 쓸 수 없다.

- **Poly Haven** (https://polyhaven.com): 실내 HDRI 15종, 바닥 텍스처 10종, CC0 (출처 표기 불필요, 상업 사용 가능). `scripts/fetch_assets.py`로 받으며 저장소에는 올리지 않는다.

## 최종 시험 데이터 (개발 중 사용 금지, 저장소에 올리지 않음)
| 데이터셋 | 라이선스 | 출처·인용 | 받는 곳 |
|---|---|---|---|
| **Le2i Fall Detection** | CC BY-NC-SA (비상업, 동일 조건) | Charfi et al., "Optimised spatio-temporal descriptors for real-time fall detection", JEI 2013 / DOI 10.25666/DATAUBFC-2024-04-09 | https://search-data.ubfc.fr/imvia/FR-13002091000019-2024-04-09_Fall-Detection-Dataset.html |
| **UR Fall Detection (URFD)** | 명시 없음, 인용 요구 → 비상업 연구용으로 사용 | Kwolek & Kepski, "Human fall detection on embedded platform using depth maps and wireless accelerometer", CMPB 2014 | https://fenix.ur.edu.pl/~mkepski/ds/uf.html |

- 두 데이터셋 모두 비상업 조건이다. 상업화할 때는 직접 촬영한 영상으로 최종 시험을 대체한다.
- 상업 사용 가능 데이터: GMDCSA-24(학습 원본, CC BY 4.0 / 저장소는 MIT), CAUCAFall(개발 평가, CC BY 4.0), Poly Haven(CC0).

## 고해상도 변환 (Super-Resolution)
- Real-ESRGAN `realesr-general-x4v3.pth` — https://github.com/xinntao/Real-ESRGAN (BSD-3-Clause). 가중치는 `models/sr/`에 로컬 보관, 저장소에 올리지 않음
- spandrel (MIT) — https://github.com/chaiNNer-org/spandrel : 가중치 로더
- 용도: 저해상도 입력을 키워서 검출기에 넘기는 선택 부품 (`src/sim3d/enhance.py`)

## COCO 2017 사람 관절 (검출기 재학습, 망각 방지용)
- 이미지: https://cocodataset.org (train2017, val2017) — Flickr 이용 조건, 재배포하지 않음
- 라벨: COCO annotations CC BY 4.0 / YOLO 형식 변환본 `coco2017labels-pose.zip` (Ultralytics assets)
- 위치: `data/datasets/coco-pose/` (로컬 전용, 저장소에 올리지 않음)
- 회선 속도 문제로 zip 전체 대신 무작위 일부만 개별 다운로드: train 20,000 / val 1,000 (`scripts/fetch_coco_subset.py`, 시드 0)

## 3D 캐릭터 (apps/safety/web/models/human.glb)
- 제작: Blender MPFB 2 (MakeHuman) 기본 사람 + 기본 리그(Human.rig), A포즈 휴지 자세, 애니메이션 없음
- 라이선스: MakeHuman/MPFB 기본 에셋(메시·리그)은 CC0 — 출력 모델 자유 사용 가능 (MPFB 프로그램 자체는 GPL)
- 내보내기: glTF Binary, 메시 + 아마추어만, 스킨 뼈 137개, 약 0.9MB
