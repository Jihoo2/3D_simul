"""잘린 몸·가려짐 학습(cut50)과 지금 모델(cmu) 비교 (RESULTS 42): 저장한 검출 결과로 판단만 다시 돌린다.
최소 관절 수(MIN_VISIBLE) 9와 6도 함께 비교한다. 데이터는 모두 개발용.
사용: python scripts/compare_cut.py"""
import torch

import cache_app as ca
import fallguard.classify as classify
import fallguard.person as person
import replay_parts as rp
import train_seq as ts
from sim3d import paths

RUNS = [("cmu", 9), ("cmu", 6), ("cut50", 9), ("cut50", 6)]          # 첫 줄 = 지금 앱
LIMIT = {"빠지면 안 되는 낙상": 1, "늘면 안 되는 일상 🔴": 1, "일상 🟠": 2}


def load(name, device):
    return ca.load_model(",".join(str(paths.ROOT / "runs" / "seq" / f"{name}_s{s}" / "best.pt") for s in (1, 2, 3)), device)


def synthetic(models, device):
    """합성 검증: 평소 카메라와 잘린 카메라에서 종류별 재현율. 학습에 쓰지 않은 클립, 같은 표본."""
    ts.USE_FLOOR = True
    clips = ts.drop_extra_cmu(ts.load_clips())
    val = {k: clips[k] for k in ts.split_clips(clips)}
    for label, ts.CUT_PROB in (("온몸", 0.0), ("잘림·가려짐", 1.0)):
        X, y = ts.make_set(val, ts.VAL_N, seed=998, augment=ts.CUT_PROB > 0)
        few = float((X[:, -1, 34:].sum(1) < 9).float().mean())
        for name, model in models.items():
            recall, _ = ts.scores(ts.predict(model, X, device), y)
            print(f"[합성] {label:7s} (관절 9개 미만 {100 * few:.0f}%) {name:6s} " + " ".join(f"{n} {r:.2f}" for n, r in zip(ts.FLOOR_CLASSES, recall)), flush=True)
    ts.CUT_PROB = 0.0


def verdict(now, new):
    """미리 정한 기준: 데이터마다 조금도 크게 나빠지지 않고, 모두 합쳐 분명히 좋아졌는지."""
    bad = []
    for d in now:
        if new[d][0] < now[d][0] - LIMIT["빠지면 안 되는 낙상"]:
            bad.append(f"{d} 낙상 감소")
        if new[d][1] > now[d][1] + LIMIT["늘면 안 되는 일상 🔴"]:
            bad.append(f"{d} 오경보 증가")
        if new[d][2] > now[d][2] + LIMIT["일상 🟠"]:
            bad.append(f"{d} 일상 🟠 증가")
    red, red0 = sum(v[0] for v in new.values()), sum(v[0] for v in now.values())
    fa, fa0 = sum(v[1] for v in new.values()), sum(v[1] for v in now.values())
    if red < red0 + 5:
        bad.append(f"낙상 합계 {red}(기준 {red0 + 5} 이상)")
    if fa > fa0:
        bad.append(f"일상 🔴 합계 {fa}(기준 {fa0} 이하)")
    return f"낙상 {red} / 일상 🔴 {fa} → " + ("기준 통과" if not bad else "미달: " + ", ".join(bad))


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = {n: load(n, device) for n in ("cmu", "cut50")}
    synthetic(models, device)
    person.class_probs = rp.memo_probs
    table, bases = {r: {} for r in RUNS}, {}
    for data, items in rp.datasets().items():
        for run in RUNS:
            rp.MEMO.clear()
            classify.MIN_VISIBLE = run[1]
            res = rp.score(items, models[run[0]], device)
            table[run][data] = rp.counts(res)[:3]
            bases.setdefault(data, res)
            note = "" if run != RUNS[0] else ("  (아는 결과와 일치)" if table[run][data] == rp.KNOWN[data] else f"  !! 아는 결과 {rp.KNOWN[data]}와 다름")
            print(f"[cut] {data:5s} {run[0]:6s} 관절 {run[1]}개↑  낙상 🔴 {table[run][data][0]} | 일상 🔴 {table[run][data][1]} 🟠 {table[run][data][2]}{note}", flush=True)
            if run != RUNS[0]:
                print("        ", rp.changes(bases[data], res))
    for run in RUNS[1:]:
        print(f"[판정] {run[0]} 관절 {run[1]}개↑: {verdict(table[RUNS[0]], table[run])}")


if __name__ == "__main__":
    main()
