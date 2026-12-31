"""라즈베리 파이 낙상 경보: Jetson 앱에 1초마다 묻고, 큰 색 화면(웹)과 터미널에 알린다. 파이썬 기본 라이브러리만 쓴다.
연결이 끊기면 초록(정상)이 아니라 '확인 불가'로 바꾼다. 조용한 것과 안전한 것을 헷갈리지 않게.
실행: JETSON=http://192.168.40.217:8100 python3 -u fallalert.py   → 브라우저 http://파이주소:8090"""
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen

JETSON = os.environ.get("JETSON", "http://192.168.40.217:8100")
PORT, EVERY, LOST_SEC = 8090, 1.0, 5.0
HTML = Path(__file__).with_name("index.html")
VIEW = {  # 단계: (제목, 터미널 색)
    "urgent": ("긴급 · 못 일어남", "41"), "fall": ("긴급 · 낙상", "41"), "floor": ("확인 필요", "43"),
    "recovered": ("일어남", "42"), "ok": ("감시 중 · 이상 없음", "42"),
    "trouble": ("확인 불가 · 카메라 문제", "45"), "off": ("확인 불가 · 분석이 꺼져 있음", "45"), "lost": ("확인 불가 · Jetson 연결 끊김", "45")}
state = {"level": "lost", "title": VIEW["lost"][0], "detail": JETSON}


def ask():
    with urlopen(f"{JETSON}/api/alert", timeout=3) as r:
        return json.load(r)


def detail(answer):
    """제목 아래에 보여 줄 한 줄."""
    a = answer["alarm"]
    return f"{a['time'][11:19]} · {a['source']} · ID {a['person']}" if a else answer["error"] or ""


def show(level, text):
    """바뀌었을 때만 터미널에 한 줄. 긴급이면 벨 소리도 낸다."""
    new = {"level": level, "title": VIEW[level][0], "detail": text}
    if new != state:
        state.update(new)
        bell = "\a" if level in ("urgent", "fall") else ""
        print(f"{bell}\033[{VIEW[level][1]};97m {time.strftime('%H:%M:%S')}  {new['title']} \033[0m {text}", flush=True)


def watch():
    seen = time.monotonic()
    while True:
        try:
            answer = ask()
            seen = time.monotonic()
            show(answer["level"], detail(answer))
        except (OSError, ValueError, KeyError):
            if time.monotonic() - seen > LOST_SEC:      # 잠깐 끊긴 것은 넘어간다
                show("lost", JETSON)
        time.sleep(EVERY)


class Page(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/state":
            body, kind = json.dumps(state, ensure_ascii=False).encode(), "application/json"
        elif self.path == "/":
            body, kind = HTML.read_bytes(), "text/html"
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        """접속 기록은 숨긴다 (경보 줄만 보이게)."""


if __name__ == "__main__":
    print(f"낙상 경보 화면 :{PORT}  Jetson {JETSON}", flush=True)
    threading.Thread(target=watch, daemon=True).start()
    ThreadingHTTPServer(("0.0.0.0", PORT), Page).serve_forever()
