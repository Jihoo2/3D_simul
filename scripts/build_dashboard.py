"""Grafana 대시보드(monitoring/grafana/dashboards/safety.json)를 코드로 만든다. 패널을 바꾸면 이 파일을 고치고 다시 실행.
실행: python scripts/build_dashboard.py   → Grafana가 10초 안에 자동으로 다시 읽음"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "monitoring" / "grafana" / "dashboards" / "safety.json"
DS = {"type": "prometheus", "uid": "prom-safety"}
STAGE_AVG = ('sum by (stage) (rate(safety_stage_seconds_sum{stage!="total"}[1m]))'
             ' / sum by (stage) (rate(safety_stage_seconds_count{stage!="total"}[1m]))')


def target(expr, legend, ref):
    return {"datasource": DS, "expr": expr, "legendFormat": legend, "refId": ref}


def panel(pid, title, exprs, unit, x, y, w=8, h=7, kind="timeseries", desc="", red_above=None):
    """exprs: [(PromQL, 범례)]. red_above: 이 값을 넘으면 빨간색 (기준선)."""
    steps = [{"color": "green", "value": None}]
    if red_above is not None:
        steps.append({"color": "red", "value": red_above})
    return {"id": pid, "type": kind, "title": title, "description": desc, "datasource": DS,
            "gridPos": {"x": x, "y": y, "w": w, "h": h},
            "targets": [target(e, l, chr(65 + i)) for i, (e, l) in enumerate(exprs)],
            "fieldConfig": {"defaults": {"unit": unit, "thresholds": {"mode": "absolute", "steps": steps},
                                         "custom": {"thresholdsStyle": {"mode": "line"}} if red_above else {}},
                            "overrides": []},
            "options": {"reduceOptions": {"calcs": ["lastNotNull"]}, "legend": {"displayMode": "list", "placement": "bottom"}}}


def status_panel(pid, x, y):
    """M01: 1 = 정상(초록), 0 = 멈춤(빨강)."""
    p = panel(pid, "서비스 상태", [('up{job="safety"}', "앱 서버"), ("safety_running", "분석 중"),
                                ("safety_source_up", "입력 연결")], "none", x, y, kind="stat",
              desc="1 = 정상, 0 = 멈춤. 분석을 안 하는 동안은 분석 중·입력 연결이 0인 게 정상")
    p["fieldConfig"]["defaults"]["thresholds"]["steps"] = [{"color": "red", "value": None}, {"color": "green", "value": 1}]
    return p


def panels():
    return [
        status_panel(1, 0, 0),
        panel(2, "처리 FPS", [("safety_fps", "처리 FPS")], "none", 8, 0, desc="M02. 원본 fps보다 낮으면 화면 지연이 늘어남"),
        panel(3, "화면 지연", [("safety_display_delay_seconds", "화면 지연")], "s", 16, 0, red_above=0.7,
              desc="M04. 설계값 0.7초 (빨간 선). 처리가 원본보다 느리면 길어짐"),
        panel(4, "구간별 평균 처리시간", [(STAGE_AVG, "{{stage}}")], "s", 0, 7, w=12, h=8,
              desc="M03. sr = 고해상도 변환, pose = 검출·추적, judge = 판정·경보, view3d = 화면 3D·그리기 (최근 1분 평균)"),
        panel(5, "프레임 처리시간 p95", [('histogram_quantile(0.95, sum by (le) (rate(safety_stage_seconds_bucket{stage="total"}[1m])))',
                                      "p95")], "s", 12, 7, w=12, h=8, red_above=0.04,
              desc="M03. 빨간 선 0.04초 = 25fps 영상을 실시간으로 따라가는 한계"),
        panel(6, "추적 인원 · 고해상도 변환", [("safety_people", "추적 인원"), ("safety_sr_on", "변환 켜짐")], "none", 0, 15,
              desc="M05"),
        panel(7, "경보 (1분당)", [("sum by (level) (increase(safety_alarms_total[1m]))", "{{level}}")], "none", 8, 15,
              desc="M06. fall = 쓰러짐, floor = 바닥에 오래 있음"),
        panel(8, "재연결 · 오류 · 클립 실패 (누적)", [("safety_reconnects_total", "입력 재연결"),
                                                ("safety_worker_errors_total", "분석 오류 중단"),
                                                ('safety_clips_total{outcome="failure"}', "클립 저장 실패")],
              "none", 16, 15, kind="stat", red_above=1, desc="M01·M06. 0이 아니면 로그 확인"),
    ]


def dashboard():
    return {"uid": "safety", "title": "3D_simul 산업안전 모니터링", "timezone": "browser", "refresh": "5s",
            "time": {"from": "now-15m", "to": "now"}, "schemaVersion": 41, "tags": ["3d_simul"], "panels": panels()}


if __name__ == "__main__":
    OUT.write_text(json.dumps(dashboard(), ensure_ascii=False, indent=2), encoding="utf-8")
    print(OUT, len(panels()), "panels")
