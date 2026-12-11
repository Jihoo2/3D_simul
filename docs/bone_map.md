# SMPL → MPFB 본 매핑 (v2)

SMPL 관절 회전은 **그 관절 아래 뼈를 돌리는 값**이다. 한 SMPL 관절을 여러 MPFB 본에 넣을 수 있고, 표에 없는 본은 T포즈(tpose_ref) 상태로 부모를 따라간다.

| MPFB 본 | SMPL 관절 | 비고 |
|---|---|---|
| root | 0 pelvis | 위치 이동(transl)도 여기에 적용 |
| spine05 | 0 pelvis | 허리 아랫부분은 골반과 함께 기운다 |
| spine04 | 3 spine1 | |
| spine03 | 6 spine2 | |
| spine02, spine01 | 9 spine3 | |
| neck01, neck02, neck03 | 12 neck | |
| head | 15 head | |
| upperleg01.L / .R | 1 / 2 hip | pelvis.L/.R, upperleg02는 비움 |
| lowerleg01.L / .R | 4 / 5 knee | lowerleg02 비움 |
| foot.L / .R | 7 / 8 ankle | 발가락(10/11)은 매핑하지 않음 |
| clavicle.L / .R | 13 / 14 collar | shoulder01 비움 |
| upperarm01.L / .R | 16 / 17 shoulder | upperarm02 비움 |
| lowerarm01.L / .R | 18 / 19 elbow | lowerarm02 비움 |
| wrist.L / .R | 20 / 21 wrist | |

## 기준 자세 보정
SMPL의 기준 자세는 완벽한 T포즈가 아니다(팔이 약간 처지고 다리가 약간 벌어짐). 리타게팅할 때 각 MPFB 본의 방향을 촬영자 체형으로 계산한 SMPL 기준 자세의 뼈 방향에 맞추는 보정 회전을 곱한다. root는 뼈 방향이 몸통과 무관해서 보정하지 않는다.

## 변경 이력
- v1: SMPL 22관절을 MPFB 본에 1:1 매핑. 진단 결과 몸통 최대 26.8도, 위팔 18.4도, 허벅지 8.3도 오차.
- v2: 척추를 높이 비율대로 분배, 목 3개 본에 분배, SMPL 기준 자세 보정 추가.
