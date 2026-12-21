"""COCO 사람 관절 이미지 일부만 받기: 회선이 연결당 느려서(약 0.06~0.2MB/s) zip 대신 개별 이미지를 동시에 받는다.
결과: coco-pose/train_sub.txt, val_sub.txt (받은 이미지 목록). 다시 실행하면 받은 파일은 건너뜀."""
import random
import socket
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

from sim3d import paths

COCO = paths.DATASET_DIR / "coco-pose"
URL = "http://images.cocodataset.org/{split}/{name}"
COUNTS = {"train2017": 20000, "val2017": 1000}
WORKERS = 16
SEED = 0
TIMEOUT = 30   # 초: 멈춘 연결이 스레드를 영원히 붙잡지 않게


def stem(line):
    return line.rsplit("/", 1)[1].rsplit(".", 1)[0]


def labeled(split):
    lines = (COCO / f"{split}.txt").read_text().split()
    return [ln for ln in lines if (COCO / "labels" / split / f"{stem(ln)}.txt").exists()]


def valid(path):
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


def fetch(split, line):
    name = line.rsplit("/", 1)[1]
    dst = COCO / "images" / split / name
    if dst.exists() and valid(dst):
        return line
    try:
        part = dst.with_suffix(".part")
        urllib.request.urlretrieve(URL.format(split=split, name=name), part)
        part.rename(dst)
        return line
    except Exception:
        dst.unlink(missing_ok=True)
        return None


def fetch_split(split, n):
    (COCO / "images" / split).mkdir(parents=True, exist_ok=True)
    lines = sorted(random.Random(SEED).sample(labeled(split), n))
    done = []
    with ThreadPoolExecutor(WORKERS) as pool:
        for i, got in enumerate(pool.map(lambda ln: fetch(split, ln), lines), 1):
            if got:
                done.append(got)
            if i % 1000 == 0:
                print(f"[coco] {split} {i}/{n} (성공 {len(done)})", flush=True)
    (COCO / f"{split.replace('2017', '')}_sub.txt").write_text("\n".join(done) + "\n")
    print(f"[coco] {split} 완료: {len(done)}/{n}", flush=True)


def main():
    socket.setdefaulttimeout(TIMEOUT)
    for split, n in COUNTS.items():
        fetch_split(split, n)
    print("COCO 일부 다운로드 완료", flush=True)


if __name__ == "__main__":
    main()
