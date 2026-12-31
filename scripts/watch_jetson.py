"""앱을 오래 켜 두고 속도·지연·온도를 본다 (Jetson 발열 시험). 앱이 카메라를 분석하는 동안 다른 창에서 실행.
사용: python scripts/watch_jetson.py [분, 기본 10]"""
import sys
import time
import urllib.request
from pathlib import Path

URL, EVERY = "http://localhost:8100/metrics", 30


def metrics():
    lines = urllib.request.urlopen(URL, timeout=5).read().decode().splitlines()
    return {k: float(v) for k, v in (x.rsplit(" ", 1) for x in lines if x and x[0] != "#")}


def hottest():
    """가장 뜨거운 부품의 온도(°C)와 이름."""
    temps = []
    for zone in Path("/sys/class/thermal").glob("thermal_zone*"):
        try:
            temps.append((int((zone / "temp").read_text()) / 1000, (zone / "type").read_text().strip()))
        except (OSError, ValueError, TypeError):          # 꺼진 부품은 읽을 수 없음
            continue
    return max(temps, default=(0.0, "-"))


def main():
    rounds = round(float(sys.argv[1]) * 60 / EVERY) if len(sys.argv) > 1 else 20
    before, t0, rates, temps = metrics(), time.time(), [], []
    for _ in range(rounds):
        time.sleep(EVERY)
        now, t1, (temp, part) = metrics(), time.time(), hottest()
        rate = (now["safety_frames_total"] - before["safety_frames_total"]) / (t1 - t0)
        print(f"{time.strftime('%H:%M:%S')}  처리한 속도 {rate:4.1f}fps  낼 수 있는 속도 {now['safety_fps']:4.1f}fps  화면 지연 {now['safety_display_delay_seconds']:.2f}초"
              f"  사람 {now['safety_people']:.0f}명  최고 온도 {temp:.0f}°C ({part})", flush=True)
        before, t0 = now, t1
        rates.append(rate)
        temps.append(temp)
    print(f"[watch] 처리한 속도 최저 {min(rates):.1f} / 평균 {sum(rates) / len(rates):.1f}fps, 최고 온도 {max(temps):.0f}°C,"
          f" 재연결 {now['safety_reconnects_total']:.0f}번, 오류 {now['safety_worker_errors_total']:.0f}번 (앱을 켠 뒤 누적)")


if __name__ == "__main__":
    main()
