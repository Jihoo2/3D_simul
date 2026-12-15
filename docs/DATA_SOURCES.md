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
