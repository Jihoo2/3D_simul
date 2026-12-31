# 라즈베리 파이 낙상 경보

```
[Jetson] 카메라 분석 · 경보 저장 ── /api/alert ◀── 1초마다 ── [라즈베리 파이] 큰 색 화면 · 소리
```
파이는 묻기만 하므로 파이가 꺼져도 Jetson의 분석과 기록에는 영향이 없다. 파이썬 기본 라이브러리만 쓴다.

| 화면 | 뜻 |
|---|---|
| 빨강 깜빡임 | 긴급 (낙상 / 못 일어남). 누가 확인을 누르거나 일어날 때까지 계속 |
| 주황 | 확인 필요. 10분 뒤 내려감 |
| 초록 | 이상 없음, 또는 일어남 (30초) |
| **회색** | **확인 불가**: 연결 끊김 · 카메라 문제 · 분석이 꺼짐. 안전하다는 뜻이 아님 |

## 설치 (학원 PC에서)
```bash
PI="사용자@파이주소"
scp -r deploy/pi "$PI":~/fallalert
ssh "$PI"
```
파이에서:
```bash
cd ~/fallalert && python3 -u fallalert.py          # 먼저 손으로 켜서 확인 → http://파이주소:8090
sed "s/__USER__/$USER/" fallalert.service | sudo tee /etc/systemd/system/fallalert.service
sudo systemctl enable --now fallalert              # 전원만 켜면 자동 시작
```
Jetson 주소가 바뀌면 `fallalert.service`의 `JETSON`을 고친다.
