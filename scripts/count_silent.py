"""앱 전체 기준으로 조용히 지나간 낙상 세기 (RESULTS 52): GRU 경보(🔴·🟠)와 못 일어남 경보(🚨·🟠)를 합쳐 본다. 모두 개발용.
사용: python scripts/count_silent.py"""
import contextlib
import io
from collections import Counter

import torch

import classify_misses as cm
import compare_cut as cc
import compare_real as cr
import diagnose_down as dd
import replay_down as rd
import replay_parts as rp


def rows(device):
    """(데이터, 영상, 관절 파일, GRU 결과)"""
    model, data = cc.load("daily", device), rp.datasets()
    out = [("HARE", *x) for x in cm.hare_falls()]
    for name, items in {"AI허브": cr.aihub_items(), "Le2i": data["Le2i"], "URFD": data["URFD"]}.items():
        out += [(name, *x) for x in cm.scored(items, model, device)]
    return out


def down_level(path):
    """못 일어남 경보 (끝을 15초 이어 붙임)"""
    log, fps, n = cm.track(path)
    if not n:
        return "없음"
    real, extra = rd.extended(log, n, fps)
    hit = dd.watch(real + extra, fps)
    return "없음" if hit is None else "🚨" if max(hit["tilt"], hit["flat"]) >= dd.SHARE else "🟠"


def main():
    with contextlib.redirect_stdout(io.StringIO()):
        items = rows("cuda" if torch.cuda.is_available() else "cpu")
    table = {}
    for name, item, path, result in items:
        end = cm.describe(item, path)["end"]
        gru, down = {"red": "🔴", "orange": "🟠"}.get(result, "없음"), down_level(path)
        best = "긴급(🔴·🚨)" if gru == "🔴" or down == "🚨" else "확인 필요(🟠)" if "🟠" in (gru, down) else "조용함"
        table.setdefault(end, []).append((name, gru, best))
    for end, r in table.items():
        silent = [x for x in r if x[2] == "조용함"]
        print(f"{end} {len(r)}개 | GRU만 {dict(Counter(x[1] for x in r))} | 합치면 {dict(Counter(x[2] for x in r))} | 조용함 {dict(Counter(x[0] for x in silent))}")


if __name__ == "__main__":
    main()
