import csv
import json
import re
import sys

from sim3d import paths
from sim3d.ingest import to_constant_30fps

ROOT = paths.DATASET_DIR / "gmdcsa24" / "GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-master"
KINDS = {"Fall": "fall", "ADL": "adl"}
FURNITURE = ("chair", "bed", "sofa", "couch", "table", "stool")
LANDS_ON_FLOOR = ("floor", "ground", "from the bed")
SEGMENT = re.compile(r"([^;\[]+)\[\s*([\d.]+)\s*to\s*([\d.]+)\s*\]")


def subjects():
    return sorted(ROOT.glob("Subject *"), key=lambda p: int(p.name.split()[-1]))


def read_rows(csv_path):
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        return [{k.strip(): (v or "").strip() for k, v in row.items()} for row in csv.DictReader(f, skipinitialspace=True)]


def parse_segments(text):
    return [{"label": m[0].strip(), "start": float(m[1]), "end": float(m[2])} for m in SEGMENT.findall(text)]


def furniture(description):
    text = description.lower()
    return next((w for w in FURNITURE if w in text), "")


def falls_to_floor(description, kind):
    text = description.lower()
    return kind == "fall" and any(w in text for w in LANDS_ON_FLOOR)


def skip_reason(description, kind):
    if "not visible" in description.lower():
        return "몸 전체가 안 보임"
    hit = furniture(description)
    if hit and not falls_to_floor(description, kind):
        return f"가구 사용({hit})"
    return ""


def prop(description, kind):
    return furniture(description) if falls_to_floor(description, kind) else ""


def clip_id(subject_no, kind, file_name):
    return f"gmd_s{subject_no}_{kind}_{file_name.split('.')[0]}"


def entries():
    for subject in subjects():
        no = subject.name.split()[-1]
        for folder, kind in KINDS.items():
            for row in read_rows(subject / f"{folder}.csv"):
                yield {
                    "clip_id": clip_id(no, kind, row["File Name"]),
                    "source": str(subject / folder / row["File Name"]),
                    "subject": int(no),
                    "kind": kind,
                    "description": row["Description"],
                    "segments": parse_segments(row["Classes"]),
                    "skip": skip_reason(row["Description"], kind),
                    "prop": prop(row["Description"], kind),
                }


def save_manifest(items):
    paths.META_DIR.mkdir(parents=True, exist_ok=True)
    out = paths.META_DIR / "gmdcsa24_manifest.json"
    out.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def summarize(items):
    used = [e for e in items if not e["skip"]]
    print(f"전체 {len(items)}개 / 사용 {len(used)}개 (낙상 {sum(e['kind'] == 'fall' for e in used)}, 일상 {sum(e['kind'] == 'adl' for e in used)})")
    for e in used:
        if e["prop"]:
            print(f"  소품 필요({e['prop']}): {e['clip_id']} | {e['description']}")
    for reason in sorted({e["skip"] for e in items if e["skip"]}):
        print(f"  제외 - {reason}: {sum(e['skip'] == reason for e in items)}개")


def convert_used(items):
    for e in items:
        if not e["skip"]:
            to_constant_30fps(e["source"], paths.video_path(e["clip_id"]))
            print("가져옴:", e["clip_id"])


def main(dry_run):
    items = list(entries())
    print("목록 저장:", save_manifest(items))
    summarize(items)
    if not dry_run:
        convert_used(items)


if __name__ == "__main__":
    main("--dry-run" in sys.argv)
