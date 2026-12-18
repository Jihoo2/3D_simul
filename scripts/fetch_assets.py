import json
import shutil
import urllib.request

import numpy as np

from sim3d import paths

API = "https://api.polyhaven.com"
HEADERS = {"User-Agent": "3D_simul-portfolio (github.com/Jihoo2/3D_simul)"}
ASSET_DIR = paths.ROOT / "data" / "assets"
RES = "2k"
SEED = 0
N_HDRI = 15
N_FLOOR = 10
HDRI_REQUIRE = "indoor"
HDRI_WORDS = ("factory", "warehouse", "workshop", "garage", "industrial", "hangar", "storage",
              "parking", "plant", "mill", "machine", "construction", "loading", "depot")
FLOOR_REQUIRE = "floor"
FLOOR_WORDS = ("concrete", "asphalt", "tile", "metal", "plate", "epoxy", "garage", "industrial")
FLOOR_EXCLUDE = ("wall", "climbing", "cobble", "grass", "sand", "wood", "carpet", "rock", "brick")
FLOOR_MAPS = {"diffuse": "Diffuse", "rough": "Rough", "normal": "nor_gl"}


def fetch(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS)).read()


def get_json(url):
    return json.loads(fetch(url))


def download(url, path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(fetch(url))


def text_of(asset_id, info):
    return " ".join([asset_id, *info.get("tags", []), *info.get("categories", [])]).lower()


def matches(asset_id, info, require, words, exclude=()):
    text = text_of(asset_id, info)
    return (require in info.get("categories", []) and any(w in text for w in words)
            and not any(w in asset_id for w in exclude))


def sample(ids, n):
    rng = np.random.default_rng(SEED)
    return sorted(rng.choice(sorted(ids), size=min(n, len(ids)), replace=False).tolist())


def pick_hdris():
    assets = get_json(f"{API}/assets?t=hdris")
    return sample([k for k, v in assets.items() if matches(k, v, HDRI_REQUIRE, HDRI_WORDS)], N_HDRI)


def pick_floors():
    assets = get_json(f"{API}/assets?t=textures")
    return sample([k for k, v in assets.items() if matches(k, v, FLOOR_REQUIRE, FLOOR_WORDS, FLOOR_EXCLUDE)], N_FLOOR)


def fetch_hdri(asset_id):
    url = get_json(f"{API}/files/{asset_id}")["hdri"][RES]["hdr"]["url"]
    download(url, ASSET_DIR / "hdri" / f"{asset_id}.hdr")


def fetch_floor(asset_id):
    files = get_json(f"{API}/files/{asset_id}")
    for name, key in FLOOR_MAPS.items():
        if key in files:
            download(files[key][RES]["jpg"]["url"], ASSET_DIR / "floor" / asset_id / f"{name}.jpg")


def remove_unused(hdris, floors):
    for path in (ASSET_DIR / "hdri").glob("*.hdr"):
        if path.stem not in hdris:
            path.unlink()
    for path in (ASSET_DIR / "floor").iterdir():
        if path.name not in floors:
            shutil.rmtree(path)


def main():
    hdris, floors = pick_hdris(), pick_floors()
    for asset_id in hdris:
        fetch_hdri(asset_id)
        print(f"[assets] hdri: {asset_id}")
    for asset_id in floors:
        fetch_floor(asset_id)
        print(f"[assets] floor: {asset_id}")
    remove_unused(set(hdris), set(floors))
    print(f"[assets] HDRI {len(hdris)}개, 바닥 {len(floors)}개")


if __name__ == "__main__":
    main()
