"""Prepare MIT-Adobe FiveK for RefGrade (preprocessing step P1).

The dataset is one 50.8 GB tar of 5,000 RAW (DNG) photos. This script never
stores the tar: it reads the tar's table of contents with HTTP range requests,
then fetches one DNG at a time, demosaics it to linear RGB, shrinks it to
512 px with a Gaussian pyramid and keeps only that small copy (about 1 MB per
photo, 5 GB for the whole set). It can be stopped and restarted at any time.

    # 1. RAW photos -> data/fivek/raw_512/*.npy   (--limit 20 for a trial run)
    uv run python scripts/prepare_fivek.py raw

    # 2. Expert C edits for the test photos (T2) -> data/fivek/expert_c_512/*.png
    uv run python scripts/prepare_fivek.py expert

The table of contents and the train/val/test split ship with the project
(scripts/fivek_index.json, scripts/fivek_splits.json) and are copied into the
dataset folder on first use, so every machine and every team member works on
the same photos. `index` rebuilds the table of contents from the archive
(one small request per entry, about 40 minutes); it is only needed if the
archive ever changes.

Photos are fetched test split first, then val, then train. A download that is
still running is therefore already usable: evaluation needs the test photos,
early stopping the val photos, and training runs on any part of train.
`--dry-run` shows what a command would fetch without fetching it.

If you already have the extracted dataset, pass its folder instead:
    uv run python scripts/prepare_fivek.py raw --source /path/to/fivek_dataset

Dataset: Bychkovsky et al., "Learning Photographic Global Tonal Adjustment with
a Database of Input/Output Image Pairs", CVPR 2011.
https://data.csail.mit.edu/graphics/fivek/  (check its licence before use)
"""

from __future__ import annotations

import argparse
import http.client
import io
import json
import shutil
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote, urlsplit

import numpy as np
import torch
from tqdm import tqdm

from refgrade.color import linear_to_srgb, prophoto_to_linear_srgb
from refgrade.data import make_splits
from refgrade.io import decode_raw, save_srgb
from refgrade.preprocess import pyramid_downsample

TAR_URL = "https://data.csail.mit.edu/graphics/fivek/fivek_dataset.tar"
EXPERT_URL = "https://data.csail.mit.edu/graphics/fivek/img/tiff16_{expert}/{name}.tif"

# Built with the `index` command on 2026-12-01 and shipped with the project.
BUNDLED = {
    "index.json": Path(__file__).with_name("fivek_index.json"),
    "raw_512/splits.json": Path(__file__).with_name("fivek_splits.json"),
}
SPLIT_ORDER = ("test", "val", "train")  # download order
TIFF_MAGIC = (b"II*\x00", b"MM\x00*")  # a DNG is a TIFF container


# ---------------------------------------------------------------------------
# HTTP range access
# ---------------------------------------------------------------------------
def expert_url(expert: str, name: str) -> str:
    """Address of one expert edit. 29 photo names hold spaces or brackets, which
    a URL may only carry percent-encoded."""
    return EXPERT_URL.format(expert=expert, name=quote(name))


class RangeFetcher:
    """GET byte ranges of one URL over a kept-alive connection, with retries."""

    def __init__(self, url: str, retries: int = 7):
        parts = urlsplit(url)
        self.host, self.path, self.retries = parts.netloc, parts.path, retries
        self.conn: http.client.HTTPSConnection | None = None

    def _request(self, method: str, headers: dict) -> http.client.HTTPResponse:
        if self.conn is None:
            self.conn = http.client.HTTPSConnection(self.host, timeout=120)
        self.conn.request(method, self.path, headers={"User-Agent": "refgrade-prepare", **headers})
        return self.conn.getresponse()

    def _with_retries(self, action):
        for attempt in range(self.retries):
            try:
                return action()
            except (OSError, http.client.HTTPException) as exc:
                if self.conn is not None:
                    self.conn.close()
                self.conn = None
                if attempt == self.retries - 1:
                    raise
                time.sleep(min(30, 2**attempt))
                print(f"  retry {attempt + 1} after {type(exc).__name__}")

    def size(self) -> int:
        def action():
            response = self._request("HEAD", {})
            response.read()
            if response.status != 200:
                raise OSError(f"HEAD {self.path} -> HTTP {response.status}")
            return int(response.headers["Content-Length"])

        return self._with_retries(action)

    def get(self, start: int | None = None, end: int | None = None) -> bytes:
        """Bytes [start, end). With no range, the whole file."""

        def action():
            headers = {} if start is None else {"Range": f"bytes={start}-{end - 1}"}
            response = self._request("GET", headers)
            data = response.read()
            if response.status not in (200, 206):
                raise OSError(f"GET {self.path} -> HTTP {response.status}")
            if start is not None and (response.status != 206 or len(data) != end - start):
                raise OSError("server did not honour the byte range")
            return data

        return self._with_retries(action)

    def get_resumable(self, start: int = 0, end: int | None = None, chunk: int = 2 * 1024 * 1024) -> bytes:
        """Bytes [start, end) (default: the whole file) fetched chunk by chunk.
        The server drops connections now and then; this way a drop costs one
        chunk instead of restarting a 30 MB file from zero."""
        end = self.size() if end is None else end
        return b"".join(self.get(pos, min(end, pos + chunk)) for pos in range(start, end, chunk))


class RangeFile(io.RawIOBase):
    """A read-only, seekable file whose bytes come from ``fetch(start, end)``.
    Lets ``tarfile`` walk a remote tar and download only its 512-byte headers."""

    def __init__(self, fetch, size: int, block: int = 2048):
        self.fetch, self.size, self.block = fetch, size, block
        self.pos, self.buf_start, self.buf = 0, 0, b""

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self.pos = {io.SEEK_SET: offset, io.SEEK_CUR: self.pos + offset, io.SEEK_END: self.size + offset}[whence]
        return self.pos

    def read(self, n: int = -1) -> bytes:
        n = self.size - self.pos if n < 0 else min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if not (self.buf_start <= self.pos and self.pos + n <= self.buf_start + len(self.buf)):
            self.buf_start = self.pos
            self.buf = self.fetch(self.pos, min(self.size, self.pos + max(n, self.block)))
        offset = self.pos - self.buf_start
        self.pos += n
        return self.buf[offset : offset + n]


def build_index(fetch, size: int, progress: bool = True) -> dict[str, dict]:
    """Map photo name -> byte offset and size of its DNG inside the tar."""
    index: dict[str, dict] = {}
    with tarfile.open(fileobj=RangeFile(fetch, size), mode="r:") as tar:
        bar = tqdm(desc="reading tar headers", unit=" files", disable=not progress)
        for member in tar:
            bar.update(1)
            if member.isfile() and member.name.lower().endswith(".dng"):
                index[Path(member.name).stem] = {"offset": member.offset_data, "size": member.size, "path": member.name}
        bar.close()
    return index


# ---------------------------------------------------------------------------
# Conversions
# ---------------------------------------------------------------------------
def raw_to_cache(dng, out_path: Path, size: int) -> None:
    """DNG (path or bytes) -> linear RGB, Gaussian pyramid to ``size`` px, float16 .npy."""
    source = io.BytesIO(dng) if isinstance(dng, bytes) else str(dng)
    small = pyramid_downsample(decode_raw(source), size)
    tmp = out_path.with_suffix(".tmp.npy")
    np.save(tmp, small.permute(1, 2, 0).numpy().astype(np.float16))
    tmp.rename(out_path)  # atomic: an interrupted run never leaves a half-written file


def expert_to_cache(tiff: bytes, out_path: Path, size: int) -> None:
    """16-bit ProPhoto RGB TIFF -> sRGB, pyramid to ``size`` px, 8-bit PNG."""
    import tifffile

    with tifffile.TiffFile(io.BytesIO(tiff)) as tif:
        page = tif.pages[0]
        pixels = page.asarray()
        profile = page.tags.get("InterColorProfile")
        if profile is not None and b"ProPhoto" not in bytes(profile.value) and b"ROMM" not in bytes(profile.value):
            print(f"  warning: {out_path.stem} is not tagged ProPhoto RGB; colours may be off")
    if pixels.dtype != np.uint16 or pixels.ndim != 3:
        raise ValueError(f"unexpected TIFF layout {pixels.dtype} {pixels.shape}")
    encoded = torch.from_numpy(pixels[..., :3].astype(np.float32) / 65535.0).permute(2, 0, 1)
    linear = prophoto_to_linear_srgb(encoded).clamp_min(0.0)  # downsample in linear light
    save_srgb(linear_to_srgb(pyramid_downsample(linear, size)).clamp(0, 1), out_path)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
def seed(root: Path) -> None:
    """Copy the shipped table of contents and split into the dataset folder,
    unless it already has its own."""
    for relative, source in BUNDLED.items():
        target = root / relative
        if not target.exists() and source.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)


def load_index(root: Path) -> dict[str, dict]:
    path = root / "index.json"
    if not path.exists():
        raise SystemExit(f"{path} not found: run `prepare_fivek.py index` first")
    return json.loads(path.read_text())


def write_splits(root: Path, names: list[str]) -> None:
    """Splits are fixed from the full official photo list, so they do not
    change with how much of the dataset has been downloaded so far."""
    target = root / "raw_512" / "splits.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        target.write_text(json.dumps(make_splits(names), indent=1))


def load_splits(root: Path) -> dict[str, list[str]]:
    return json.loads((root / "raw_512" / "splits.json").read_text())


def by_split(root: Path, names: list[str]) -> list[str]:
    """Order photos test, val, train (alphabetical inside each split)."""
    splits = load_splits(root)
    rank = {name: i for i, split in enumerate(SPLIT_ORDER) for name in splits[split]}
    return sorted(names, key=lambda name: (rank.get(name, len(SPLIT_ORDER)), name))


def report_cached(root: Path) -> None:
    splits = load_splits(root)
    have = {p.stem for p in (root / "raw_512").glob("*.npy")}
    print("RAW photos cached: " + ", ".join(f"{s} {len(have & set(splits[s]))}/{len(splits[s])}" for s in SPLIT_ORDER))


def preview(todo: list[str]) -> None:
    print("dry run, nothing fetched. First in line: " + (", ".join(todo[:5]) or "(nothing)"))


def select(names: list[str], wanted: list[str] | None) -> list[str]:
    """Restrict to explicitly requested photos (``--names``), if any."""
    if not wanted:
        return names
    missing = sorted(set(wanted) - set(names))
    if missing:
        raise SystemExit(f"unknown photo names: {missing[:5]}")
    return sorted(wanted)


def run_pool(jobs: list, worker, workers: int, desc: str) -> None:
    failed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for name, error in tqdm(pool.map(worker, jobs), total=len(jobs), desc=desc):
            if error:
                failed.append((name, error))
    for name, error in failed:
        print(f"  failed {name}: {error}")
    print(f"done: {len(jobs) - len(failed)} converted, {len(failed)} failed")


def cmd_index(args) -> None:
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    fetcher = RangeFetcher(args.source)
    size = fetcher.size()
    print(f"{args.source}: {size / 1e9:.1f} GB")
    index = build_index(fetcher.get, size)
    (root / "index.json").write_text(json.dumps(index))
    write_splits(root, sorted(index))
    print(f"{len(index)} RAW photos indexed -> {root / 'index.json'}")


def cmd_raw(args) -> None:
    root = Path(args.out)
    out_dir = root / "raw_512"
    out_dir.mkdir(parents=True, exist_ok=True)
    local = Path(args.source) if not args.source.startswith("http") else None

    if local is not None:
        files = {p.stem: p for p in sorted(local.rglob("*.dng"))}
        names = sorted(files)
        write_splits(root, names)
    else:
        if args.source == TAR_URL:
            seed(root)
        index = load_index(root)
        names = sorted(index)
        write_splits(root, names)
    names = by_split(root, select(names, args.names))
    pending = [n for n in names if not (out_dir / f"{n}.npy").exists()]
    todo = pending[: args.limit] if args.limit else pending
    megabytes = 0.0 if local else sum(index[n]["size"] for n in todo) / 1e6
    download = "" if local else f" ({megabytes / 1e3:.1f} GB to download)"
    print(f"{len(names) - len(pending)} of {len(names)} already cached; converting {len(todo)} now{download}")
    if args.dry_run:
        return preview(todo)

    fetchers: dict[int, RangeFetcher] = {}

    def worker(name: str):
        try:
            if local is not None:
                raw_to_cache(files[name], out_dir / f"{name}.npy", args.size)
            else:
                fetcher = fetchers.setdefault(threading.get_ident(), RangeFetcher(args.source))
                entry = index[name]
                data = fetcher.get_resumable(entry["offset"], entry["offset"] + entry["size"])
                if data[:4] not in TIFF_MAGIC:
                    raise ValueError("no DNG at the indexed position: the archive has changed, rebuild with `prepare_fivek.py index`")
                raw_to_cache(data, out_dir / f"{name}.npy", args.size)
            return name, None
        except Exception as exc:  # keep going; report at the end
            return name, f"{type(exc).__name__}: {exc}"

    start = time.perf_counter()
    run_pool(todo, worker, args.workers, "RAW -> linear 512 px")
    seconds = time.perf_counter() - start
    if megabytes and seconds > 0:
        rate = megabytes / seconds
        left = sum(index[n]["size"] for n in pending[len(todo) :]) / 1e6
        rest = f"; the remaining {left / 1e3:.1f} GB would take about {left / rate / 3600:.1f} h at this rate" if left else ""
        print(f"{megabytes:.0f} MB in {seconds:.0f} s = {rate:.2f} MB/s with {args.workers} connections{rest}")
    report_cached(root)


def cmd_expert(args) -> None:
    root = Path(args.out)
    out_dir = root / f"expert_{args.expert}_512"
    out_dir.mkdir(parents=True, exist_ok=True)
    seed(root)
    splits_path = root / "raw_512" / "splits.json"
    if not splits_path.exists():
        raise SystemExit(f"{splits_path} not found: run the `index` or `raw` step first")
    splits = json.loads(splits_path.read_text())
    names = select(sorted(n for split in args.splits for n in splits[split]), args.names)
    pending = [n for n in names if not (out_dir / f"{n}.png").exists()]
    todo = pending[: args.limit] if args.limit else pending
    print(f"{len(names) - len(pending)} of {len(names)} already cached; converting {len(todo)} now (about {len(todo) * 0.032:.1f} GB to download)")
    if args.dry_run:
        return preview(todo)

    def worker(name: str):
        try:
            data = RangeFetcher(expert_url(args.expert, name)).get_resumable()
            expert_to_cache(data, out_dir / f"{name}.png", args.size)
            return name, None
        except Exception as exc:
            return name, f"{type(exc).__name__}: {exc}"

    run_pool(todo, worker, args.workers, f"Expert {args.expert.upper()} -> sRGB 512 px")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in (("index", cmd_index), ("raw", cmd_raw), ("expert", cmd_expert)):
        p = sub.add_parser(name)
        p.set_defaults(func=func)
        p.add_argument("--out", default="data/fivek", help="dataset folder")
        p.add_argument("--size", type=int, default=512, help="long side of the cached images")
        if name != "expert":
            p.add_argument("--source", default=TAR_URL, help="tar URL, or (raw only) a local folder of DNGs")
        if name != "index":
            p.add_argument("--limit", type=int, default=0, help="convert at most N photos this run")
            p.add_argument("--names", nargs="+", help="only these photos, e.g. a0001-jmac_DSC1459")
            p.add_argument("--workers", type=int, default=8, help="parallel connections; 8 measured best against the MIT server")
            p.add_argument("--dry-run", action="store_true", help="show what would be fetched, fetch nothing")
        if name == "expert":
            p.add_argument("--expert", default="c", choices=list("abcde"))
            p.add_argument("--splits", nargs="+", default=["test"], choices=["train", "val", "test"])
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
