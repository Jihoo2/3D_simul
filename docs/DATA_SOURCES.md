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

## CMU Graphics Lab Motion Capture Database (GRU 학습 보강: 낮은 일상 자세)
- 출처: http://mocap.cs.cmu.edu — "The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217."
- BVH 변환본: Bruce Hahne(cgspeed) 변환, GitHub 사본 https://github.com/sfd158/cmu-mocap (sparse checkout으로 48개만 받음)
- 사용 조건: CMU는 원본 사용에 제한을 두지 않음, 변환자도 추가 제한 없음(READMEFIRST). 상업 제품 포함 가능, 데이터 자체 재판매 금지
- 위치: data/datasets/cmu_mocap/ (로컬 전용, 저장소에 올리지 않음) → scripts/import_bvh.py → outputs/cmu_adl_<번호>/kpts3d.npz
- 사용 동작 48개: 줍기(02_06, 26_09~11, 64_26~30, 69_68~75, 115_06~09), 쪼그리기·무릎(13_29·30, 14_06·14, 22_14, 23_14, 23_03, 86_02·08, 136_09·10),
  뛰기(49_02·03, 75_13·14, 13_39~42, 16_01·02), 바닥에서 일어나기(111_06~08, 139_16~18)
- 변환: 첫 프레임 T포즈 제거(cgspeed 규칙), 서 있을 때 골반 0.88m로 크기 맞춤, y-up → z-up, 120 → 30fps, 코·눈·귀는 머리 뼈 방향으로 생성
- 라벨: 골반 0.30m 미만 프레임은 바닥(floor), 나머지 정상. CAUCAFall·최종 시험셋과 사람·장소가 다른 별개 데이터

## Le2i 라벨 없는 강의실 영상 (데모 전용)
- 파일: data/demo_src/lecture_4.mp4, lecture_10.mp4, lecture_11.mp4 (320×240, 25fps) — 저장소에 올리지 않음
- 출처: Le2i Fall Detection Dataset의 Lecture room 장면 중 낙상 라벨이 없는 영상
- 용도: 앱 데모, 여러 사람 추적·화면(3D) 확인, 화면 움직임 측정(RESULTS 23~25)
- 최종 시험 데이터(data/datasets/final_test/, 라벨 있는 Le2i·URFD)와 겹치지 않음. 판정 성능 수치는 CAUCAFall(개발)과 최종 시험으로만 보고함

## AI 허브 낙상 데이터 (최종 시험 2 → 이후 버전 2 학습·개발용, RESULTS 43·45)
- 낙상사고 위험동작 영상-센서 쌍 데이터, AI 허브(aihub.or.kr), 데이터셋 번호 71641
- 출처 표기: 이 데이터는 과학기술정보통신부·한국지능정보사회진흥원의 인공지능 학습용 데이터 구축 사업 결과임
- 이용 조건: 활용한 모델·서비스·연구 결과물은 영리·비영리로 쓸 수 있음(출처 표기 필요). 원본과 단순 가공본은 공개·공유·재배포할 수 없고, 국외 반출은 별도 합의가 필요함
- 위치: 로컬 전용. 영상·화면 캡처·정답 파일은 저장소, 시연 영상, 외부 서비스에 올리지 않음
- 용도: 버전 1의 최종 시험에 한 번 사용(2026-12-28). 시험이 끝난 뒤 버전 2의 학습·개발용으로 바꿈(2026-12-29)

## 실제 일상 동작 데이터 (학습용, RESULTS 47)
| 데이터셋 | 라이선스 | 출처·인용 |
|---|---|---|
| Video-Based Fall Detection Dataset (2,017 영상, 29명) | CC BY 4.0 | Ivan Ursul, figshare, DOI 10.6084/m9.figshare.28596332 (v2) |
| Indoor Action Dataset (1,228 클립, 5명) | BSD 3-Clause (소개 페이지에는 CC BY 4.0) | Deniz, Ros, Ortigosa, Barranco, "Optimized Edge-Cloud System for Activity Monitoring Using Knowledge Distillation", Electronics 13(23), 4786, 2024 / DOI 10.5281/zenodo.14551902 |
| GMDCSA-24 일상 영상 81개 | CC BY 4.0 | 위 표와 같음. 합성 검증에 쓰는 클립은 학습에서 뺌 |

- 변형: 영상에서 2D 관절만 뽑아 1초 단위로 잘라 학습에 씀. 영상과 관절은 저장소에 올리지 않음

## HARE (최종 시험 3 전용, RESULTS 48)
- Rabbi, Siraj, Chaman, Noor, Ahmed, Zereen, "HARE: An Indoor CCTV Video Dataset for Fall Detection under Bright and Dark Lighting Sessions", 2026 / DOI 10.5281/zenodo.24432867
- 라이선스: CC BY 4.0. 단, README에서 연구 목적으로만 쓰고 참가자를 식별하지 말 것을 요청함 → 성능 시험에만 쓰고 학습에는 쓰지 않음
- 영상·화면 캡처·영상별 결과는 저장소에 올리지 않음
