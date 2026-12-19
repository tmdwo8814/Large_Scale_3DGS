"""Fetch only the pinned MatrixCity subsets and DA3 weights requested on the CLI."""

import argparse
import hashlib
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from urllib.request import Request, urlopen

from PIL import Image

from matrixcity import AERIAL, B5, B6, COUNTS, DATA, MODEL, ORIGINAL, T6, image_path, read_cameras

DATA_REV = "2d63652708475695e90cfda95e8de69d4ee57bea"
MODEL_REV = "72ee9f89ce4e50d704e9d55ee9c646ec8dc25a19"
URL = f"https://huggingface.co/datasets/BoDai/MatrixCity/resolve/{DATA_REV}/big_city/aerial"
JSON_SHA = {
    B5: "33b293474a76a4df0f15efcc6d775137251a4ec208c8389f45753d6c7394191f",
    B6: "cabed2bd90498198db45bb1eaa8376c806bae6b8e06b89861135685d594e220c",
    T6: "4ddfd229c0a6941512cfa872378ce86227a113708fffe2f430f13d055cf8b457",
}
TAR_SHA = {
    B5: "6d4c8a84d4341c244cc1c438fe29797881332d78e23b9e9e7a97aee5d9cfb904",
    B6: "62fb3b8cc884d543e8e5be96627c8c15a0825eb41855a78635c1e811b6670c41",
    T6: "9e3a95f0b4e9ce3237e0023f87ae7d5c42f3d2b8d23398ccd053f0d86ecbdda9",
}


def verify_sha(path, expected):
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"SHA256 mismatch: {path}. Check the revision or download again.")


def metadata():
    for block in COUNTS:
        path = AERIAL / block / "transforms.json"
        if not path.exists():
            path.parent.mkdir(exist_ok=True, parents=True)
            tmp = path.with_suffix(".json.part")
            with urlopen(f"{URL}/{block}/transforms.json", timeout=60) as response:
                tmp.write_bytes(response.read())
            verify_sha(tmp, JSON_SHA[block])
            tmp.replace(path)
        verify_sha(path, JSON_SHA[block])
        poses, _ = read_cameras(block)
        print(f"OK {block}  cameras={len(poses)}")


def verify_png(path, deep=False):
    with Image.open(path) as im:
        if im.format != "PNG" or im.size != ORIGINAL:
            raise ValueError(f"Unexpected image type or resolution: {path}")
        if deep:
            im.load()


def save_frame(stream, path, size):
    if path.exists() and path.stat().st_size == size:
        verify_png(path)
        return
    tmp = path.with_suffix(".png.part")
    with tmp.open("wb") as out:
        shutil.copyfileobj(stream, out)
    if tmp.stat().st_size != size:
        raise ValueError(f"Incomplete download: {tmp}")
    verify_png(tmp, deep=True)
    tmp.replace(path)


def preview():
    # (frame_index, tar header offset, PNG size), only for DATA_REV and val_0000.
    members = [(1, 4496896, 4503639), (2, 9001472, 4518131), (3, 13520384, 4557393),
               (4, 18078720, 4558116), (5, 22637568, 4580252),
               (39, 174842368, 4547070), (40, 179389952, 4585826)]
    for index, start, size in members:
        path = image_path(B5, index)
        if path.is_file() and path.stat().st_size == size:
            verify_png(path, deep=True)
        else:
            end = start + 512 + size - 1
            request = Request(f"{URL}/{B5}.tar", headers={"Range": f"bytes={start}-{end}"})
            with urlopen(request, timeout=90) as response:
                if (response.status != 206 or
                        not response.headers.get("Content-Range", "").startswith(f"bytes {start}-{end}/")):
                    raise RuntimeError("HTTP Range not supported. Use 'rgb --part block5'.")
                info = tarfile.TarInfo.frombuf(response.read(512), "utf-8", "strict")
                if (not info.isfile() or info.size != size or
                        PurePosixPath(info.name).as_posix() != f"{Path(B5).name}/{path.name}"):
                    raise ValueError("Unexpected tar index. Check MatrixCity revision.")
                save_frame(response, path, size)
        print("OK", path.name, flush=True)


def extract(block, archive):
    """Allow only the expected PNG members. Never extract links or arbitrary paths."""
    verify_sha(archive, TAR_SHA[block])
    expected = {f"{Path(block).name}/{i:04d}.png": i for i in range(COUNTS[block])}
    with tarfile.open(archive, "r:") as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = PurePosixPath(member.name).as_posix()
            if name not in expected:
                continue
            index = expected.pop(name)
            with tar.extractfile(member) as stream:
                save_frame(stream, image_path(block, index), member.size)
            if len(expected) % 250 == 0:
                print(f"{block}: {len(expected)} remaining", flush=True)
    if expected:
        raise ValueError(f"Missing {len(expected)} files, including {next(iter(expected))}")


def rgb(blocks):
    from huggingface_hub import hf_hub_download

    for block in blocks:
        archive = hf_hub_download("BoDai/MatrixCity", f"big_city/aerial/{block}.tar",
                                  repo_type="dataset", revision=DATA_REV, local_dir=DATA)
        extract(block, Path(archive))


def check(blocks, deep):
    for block in blocks:
        for i in range(COUNTS[block]):
            verify_png(image_path(block, i), deep)
        print(f"OK {block}  PNG={COUNTS[block]}")


def model():
    from huggingface_hub import hf_hub_download

    for name in ("config.json", "model.safetensors"):
        hf_hub_download("depth-anything/DA3-GIANT-1.1", name,
                        revision=MODEL_REV, local_dir=MODEL)
    if (MODEL / "model.safetensors").stat().st_size != 5422814644:
        raise ValueError("Unexpected model.safetensors file size")
    print("OK", MODEL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("meta", "preview", "rgb", "check", "model"))
    parser.add_argument("--part", choices=("all", "block5", "block6"), default="all")
    parser.add_argument("--deep", action="store_true", help="decode every PNG when checking")
    args = parser.parse_args()
    if args.action == "model":
        model()
        return
    metadata()
    blocks = {"all": list(COUNTS), "block5": [B5], "block6": [B6, T6]}[args.part]
    if args.action == "preview":
        preview()
    if args.action == "rgb":
        rgb(blocks)
    if args.action == "check":
        check(blocks, args.deep)


if __name__ == "__main__":
    main()
