# Jetson 배포

장비: Jetson Orin Nano Developer Kit Super 8GB, JetPack 6.2.1 (CUDA 12.6, TensorRT 10.3). 속도·경보 비교는 RESULTS 54.

## 1. 설치 (처음 한 번)
```bash
sudo apt-get install -y python3-venv python3-pip git ffmpeg fonts-nanum
mkdir -p ~/fall && cd ~/fall
git clone --depth 1 https://github.com/Jihoo2/3D_simul.git
python3 -m venv --system-site-packages venv && source venv/bin/activate
pip install "numpy==1.26.4"
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://pypi.jetson-ai-lab.io/jp6/cu126
pip install "numpy==1.26.4" "opencv-python==4.11.0.86" "scipy==1.15.3" "ultralytics==8.4.246" lap onnx onnxslim spandrel fastapi uvicorn websockets python-multipart prometheus_client pillow
```

## 2. 모델 옮기기 (저장소에 없는 파일)
학원 PC의 저장소 폴더에서:
```bash
tar czf - yolo11s-pose.pt runs/seq/daily_s{1,2,3}/best.pt runs/lift/lift_walk/best.pt outputs/*fall*/kpts3d.npz | ssh 사용자@JETSON주소 'tar xzf - -C ~/fall/3D_simul'
```

## 3. TensorRT 변환 (약 12분)
```bash
cd ~/fall/3D_simul && PYTHONPATH=src YOLO_AUTOINSTALL=false python scripts/export_trt.py   # → yolo11s-pose.engine
```

## 4. 최고 성능 모드 + 자동 시작
```bash
sudo nvpmodel -m 2        # MAXN_SUPER (재부팅해도 유지). 번호는 /etc/nvpmodel.conf에서 확인
sudo cp deploy/jetson/fallguard.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now fallguard
```

화면: `http://JETSON주소:8100/app/`

## 자주 쓰는 명령
| 할 일 | 명령 |
|---|---|
| 상태 보기 | `systemctl status fallguard` |
| 기록 보기 | `journalctl -u fallguard -n 50` |
| 다시 시작 (코드를 새로 받은 뒤) | `sudo systemctl restart fallguard` |
| 끄기 | `sudo systemctl stop fallguard` |
| 자동 시작 해제 | `sudo systemctl disable --now fallguard` |

## 카메라 놓기
- 서 있을 때 **머리부터 발까지** 화면에 들어오게 둔다. 다리가 잘리면 낮은 자세로 잘못 셀 수 있다
- 유리창·거울이 보이면 모니터링 화면의 **제외 구역** 버튼을 눌러 그 위에 사각형을 그린다. 사람이 들어갈 수 있는 바닥은 넣지 않는다 (그 안에서만 쓰러지면 놓침)

## 주의
- 앱에 로그인이 없어서 **같은 네트워크의 누구나** 화면을 볼 수 있다. 믿을 수 있는 네트워크에서만 켠다
- 속도 여유가 적다 (한 사람 위주 영상에서 31.5 FPS). 여러 명이면 30보다 느려질 수 있다
