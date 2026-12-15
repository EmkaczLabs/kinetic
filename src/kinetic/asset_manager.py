"""Local reaction assets with async decoding and explicit byte-bounded LRU caches."""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import queue
import shutil
import tempfile
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TypeVar

import cv2
import numpy as np
from PIL import Image, ImageSequence

from .profiles import data_directory

T = TypeVar("T")
MAX_ASSET_DECODE_BYTES = 64 * 1024 * 1024
MAX_ANIMATION_FRAMES = 300
MAX_FRAME_DIMENSION = 1920
MAX_SOURCE_PIXELS = 64 * 1024 * 1024
SUPPORTED_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".mp4", ".mkv", ".webm", ".mov", ".avi"}


@dataclass(frozen=True)
class AssetMetadata:
    id: str
    name: str
    path: str
    kind: str
    category: str = "Uncategorized"
    tags: tuple[str, ...] = ()
    favorite: bool = False
    collection_ids: tuple[str, ...] = ()

    @property
    def available(self) -> bool:
        return Path(self.path).is_file()


@dataclass(frozen=True)
class AssetCollection:
    id: str
    name: str
    asset_ids: tuple[str, ...] = ()
    random: bool = True


@dataclass(frozen=True)
class DecodedAsset:
    asset_id: str
    frames: tuple[np.ndarray, ...]
    durations_ms: tuple[int, ...]
    loop: bool
    width: int
    height: int

    @property
    def nbytes(self) -> int:
        return sum(frame.nbytes for frame in self.frames)

    def frame_at(self, elapsed_seconds: float, *, repeat: bool | None = None) -> np.ndarray:
        if len(self.frames) == 1:
            return self.frames[0]
        total = sum(self.durations_ms)
        if total <= 0:
            return self.frames[0]
        time_ms = max(0, int(elapsed_seconds * 1000))
        should_repeat = self.loop if repeat is None else repeat
        if should_repeat:
            time_ms %= total
        else:
            time_ms = min(time_ms, total - 1)
        for index, duration in enumerate(self.durations_ms):
            if time_ms < duration:
                return self.frames[index]
            time_ms -= duration
        return self.frames[-1]


class ByteLRUCache[T]:
    """An LRU that evicts by byte size and rejects a single oversized value."""

    def __init__(self, budget_bytes: int, size_of: Callable[[T], int] | None = None):
        if budget_bytes <= 0:
            raise ValueError("cache budget must be positive")
        self.budget_bytes = budget_bytes
        self._size_of = size_of or self._default_size
        self._items: OrderedDict[str, tuple[T, int, Callable[[T], None] | None]] = OrderedDict()
        self._size_bytes = 0
        self._evictions = 0
        self._lock = threading.RLock()

    @staticmethod
    def _default_size(value: Any) -> int:
        if isinstance(value, np.ndarray):
            return int(value.nbytes)
        return int(getattr(value, "nbytes", 0))

    @property
    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "budget_bytes": self.budget_bytes,
                "used_bytes": self._size_bytes,
                "items": len(self._items),
                "evictions": self._evictions,
            }

    def get(self, key: str) -> T | None:
        with self._lock:
            item = self._items.pop(key, None)
            if item is None:
                return None
            self._items[key] = item
            return item[0]

    def put(self, key: str, value: T, size_bytes: int | None = None, dispose: Callable[[T], None] | None = None) -> None:
        size = self._size_of(value) if size_bytes is None else size_bytes
        if size < 0 or size > self.budget_bytes:
            raise ValueError(f"cache item is {size} bytes; budget is {self.budget_bytes} bytes")
        with self._lock:
            previous = self._items.pop(key, None)
            if previous is not None:
                self._size_bytes -= previous[1]
                if previous[2]:
                    previous[2](previous[0])
            while self._items and self._size_bytes + size > self.budget_bytes:
                _old_key, (old_value, old_size, old_dispose) = self._items.popitem(last=False)
                self._size_bytes -= old_size
                self._evictions += 1
                if old_dispose:
                    old_dispose(old_value)
            self._items[key] = (value, size, dispose)
            self._size_bytes += size

    def remove(self, key: str) -> None:
        with self._lock:
            item = self._items.pop(key, None)
            if item is not None:
                self._size_bytes -= item[1]
                if item[2]:
                    item[2](item[0])

    def clear(self) -> None:
        with self._lock:
            for value, _size, dispose in self._items.values():
                if dispose:
                    dispose(value)
            self._items.clear()
            self._size_bytes = 0


class AssetCacheManager:
    """Independent RAM and VRAM budgets; GPU backends can register resource disposal."""

    DEFAULT_RAM_BUDGET = 256 * 1024 * 1024
    DEFAULT_VRAM_BUDGET = 128 * 1024 * 1024

    def __init__(self, ram_budget: int = DEFAULT_RAM_BUDGET, vram_budget: int = DEFAULT_VRAM_BUDGET):
        self.ram: ByteLRUCache[DecodedAsset] = ByteLRUCache(ram_budget, lambda asset: asset.nbytes)
        self.vram: ByteLRUCache[Any] = ByteLRUCache(vram_budget, lambda _handle: 0)

    @property
    def stats(self) -> dict[str, dict[str, int]]:
        return {"ram": self.ram.stats, "vram": self.vram.stats}


class _BoundedWorkers:
    def __init__(self, workers: int = 2, queue_size: int = 8):
        self._jobs: queue.Queue[tuple[concurrent.futures.Future[Any], Callable[..., Any], tuple[Any, ...]] | None] = queue.Queue(queue_size)
        self._threads = [threading.Thread(target=self._run, name=f"kinetic-assets-{i}", daemon=True) for i in range(workers)]
        for thread in self._threads:
            thread.start()

    def submit(self, fn: Callable[..., T], *args: Any) -> concurrent.futures.Future[T]:
        future: concurrent.futures.Future[T] = concurrent.futures.Future()
        try:
            self._jobs.put_nowait((future, fn, args))
        except queue.Full as exc:
            raise RuntimeError("Asset loading queue is full; wait for current imports to finish.") from exc
        return future

    def _run(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            future, fn, args = job
            if not future.set_running_or_notify_cancel():
                continue
            try:
                future.set_result(fn(*args))
            except Exception as exc:  # noqa: BLE001 - propagate job failures through the returned Future.
                future.set_exception(exc)

    def close(self) -> None:
        for _thread in self._threads:
            self._jobs.put(None)
        for thread in self._threads:
            thread.join(timeout=3.0)


class AssetManager:
    """Metadata stays small; only requested decoded assets occupy bounded caches."""

    def __init__(
        self,
        directory: Path | None = None,
        cache: AssetCacheManager | None = None,
        workers: int = 2,
    ) -> None:
        self.directory = directory or (data_directory() / "assets")
        self.directory.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.directory / "manifest.json"
        self.cache = cache or AssetCacheManager()
        self._lock = threading.RLock()
        self._workers = _BoundedWorkers(workers)
        self.assets: dict[str, AssetMetadata] = {}
        self.collections: dict[str, AssetCollection] = {}
        self._load_manifest()

    def _load_manifest(self) -> None:
        if not self.manifest_path.exists():
            return
        raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if raw.get("version") != 1:
            raise ValueError("Unsupported asset manifest version")
        self.assets = {item["id"]: self._asset_from_json(item) for item in raw.get("assets", [])}
        self.collections = {
            item["id"]: AssetCollection(**{**item, "asset_ids": tuple(item.get("asset_ids", []))})
            for item in raw.get("collections", [])
        }

    @staticmethod
    def _asset_from_json(item: dict[str, Any]) -> AssetMetadata:
        return AssetMetadata(
            id=item["id"], name=item["name"], path=item["path"], kind=item["kind"],
            category=item.get("category", "Uncategorized"), tags=tuple(item.get("tags", [])),
            favorite=bool(item.get("favorite", False)), collection_ids=tuple(item.get("collection_ids", [])),
        )

    def _save_manifest(self) -> None:
        content = json.dumps({
            "version": 1,
            "assets": [asdict(item) for item in self.assets.values()],
            "collections": [asdict(item) for item in self.collections.values()],
        }, indent=2) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix="kinetic-assets-", suffix=".json", dir=self.directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp:
                tmp.write(content)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_name, self.manifest_path)
        finally:
            Path(tmp_name).unlink(missing_ok=True)

    def import_paths_async(self, paths: Iterable[Path]) -> concurrent.futures.Future[list[AssetMetadata]]:
        return self._workers.submit(self._import_paths, tuple(paths))

    def import_folder_async(self, folder: Path) -> concurrent.futures.Future[list[AssetMetadata]]:
        return self._workers.submit(self._import_folder, folder)

    def replace_async(self, asset_id: str, source: Path) -> concurrent.futures.Future[AssetMetadata]:
        return self._workers.submit(self._replace, asset_id, source)

    def _replace(self, asset_id: str, source: Path) -> AssetMetadata:
        if not source.is_file() or source.suffix.casefold() not in SUPPORTED_SUFFIXES:
            raise ValueError(f"Unsupported replacement asset: {source}")
        with self._lock:
            item = self.assets[asset_id]
            old_path = Path(item.path)
            new_path = self.directory / f"{asset_id}{source.suffix.casefold()}"
            temp_path = new_path.with_suffix(new_path.suffix + ".replace")
            shutil.copy2(source, temp_path)
            os.replace(temp_path, new_path)
            if old_path != new_path:
                old_path.unlink(missing_ok=True)
            from dataclasses import replace

            item = replace(item, name=source.stem, path=str(new_path), kind=self._kind_for(source.suffix))
            self.assets[asset_id] = item
            self.cache.ram.remove(asset_id)
            self._save_manifest()
            return item

    def _import_folder(self, folder: Path) -> list[AssetMetadata]:
        if not folder.is_dir():
            raise ValueError(f"Not a folder: {folder}")
        return self._import_paths(path for path in folder.rglob("*") if path.suffix.casefold() in SUPPORTED_SUFFIXES)

    def _import_paths(self, paths: Iterable[Path]) -> list[AssetMetadata]:
        added = []
        with self._lock:
            for source in paths:
                if not source.is_file() or source.suffix.casefold() not in SUPPORTED_SUFFIXES:
                    continue
                asset_id = uuid.uuid4().hex
                destination = self.directory / f"{asset_id}{source.suffix.casefold()}"
                shutil.copy2(source, destination)
                item = AssetMetadata(asset_id, source.stem, str(destination), self._kind_for(source.suffix))
                self.assets[asset_id] = item
                added.append(item)
            self._save_manifest()
        return added

    @staticmethod
    def _kind_for(suffix: str) -> str:
        if suffix.casefold() in {".gif", ".webp"}:
            return "animation"
        if suffix.casefold() in {".mp4", ".mkv", ".webm", ".mov", ".avi"}:
            return "video"
        return "image"

    def load_async(self, asset_id: str) -> concurrent.futures.Future[DecodedAsset]:
        cached = self.cache.ram.get(asset_id)
        if cached is not None:
            future: concurrent.futures.Future[DecodedAsset] = concurrent.futures.Future()
            future.set_result(cached)
            return future
        with self._lock:
            item = self.assets.get(asset_id)
        if item is None:
            raise KeyError(f"Unknown asset: {asset_id}")
        return self._workers.submit(self._decode_and_cache, item)

    def _decode_and_cache(self, item: AssetMetadata) -> DecodedAsset:
        path = Path(item.path)
        if not path.is_file():
            raise FileNotFoundError(f"Asset is missing: {path}")
        decoded = decode_asset(item.id, path)
        self.cache.ram.put(item.id, decoded)
        return decoded

    def update_metadata(self, asset_id: str, *, category: str | None = None, tags: tuple[str, ...] | None = None, favorite: bool | None = None) -> AssetMetadata:
        from dataclasses import replace

        with self._lock:
            item = self.assets[asset_id]
            item = replace(
                item,
                category=item.category if category is None else category,
                tags=item.tags if tags is None else tuple(tags),
                favorite=item.favorite if favorite is None else favorite,
            )
            self.assets[asset_id] = item
            self._save_manifest()
            return item

    def create_collection(self, name: str, asset_ids: Iterable[str] = (), *, random: bool = True) -> AssetCollection:
        selected = tuple(asset_id for asset_id in asset_ids if asset_id in self.assets)
        item = AssetCollection(uuid.uuid4().hex, name, selected, random)
        with self._lock:
            self.collections[item.id] = item
            self._save_manifest()
        return item

    def collection_assets(self, collection_id: str) -> tuple[str, ...]:
        item = self.collections[collection_id]
        return item.asset_ids or tuple(self.assets)

    def delete(self, asset_id: str) -> None:
        with self._lock:
            item = self.assets.pop(asset_id)
            Path(item.path).unlink(missing_ok=True)
            self.cache.ram.remove(asset_id)
            for collection_id, collection in tuple(self.collections.items()):
                if asset_id in collection.asset_ids:
                    self.collections[collection_id] = AssetCollection(
                        collection.id, collection.name,
                        tuple(value for value in collection.asset_ids if value != asset_id), collection.random,
                    )
            self._save_manifest()

    def close(self) -> None:
        self._workers.close()
        self.cache.ram.clear()
        self.cache.vram.clear()


def _fit_size(width: int, height: int, frames: int) -> tuple[int, int]:
    dimension_scale = min(1.0, MAX_FRAME_DIMENSION / max(width, height, 1))
    width = max(1, int(width * dimension_scale))
    height = max(1, int(height * dimension_scale))
    total_bytes = width * height * 4 * frames
    scale = min(1.0, math.sqrt(MAX_ASSET_DECODE_BYTES / max(1, total_bytes)))
    return max(1, int(width * scale)), max(1, int(height * scale))


def decode_asset(asset_id: str, path: Path) -> DecodedAsset:
    """Decode an asset off-thread and bound its total memory before caching."""
    if path.suffix.casefold() in {".gif", ".webp"}:
        with Image.open(path) as source:
            count = int(getattr(source, "n_frames", 1))
            if source.width * source.height > MAX_SOURCE_PIXELS:
                raise ValueError("Source image dimensions exceed the decode safety limit")
            if count > MAX_ANIMATION_FRAMES:
                raise ValueError(f"Animation has {count} frames; limit is {MAX_ANIMATION_FRAMES}")
            width, height = _fit_size(source.width, source.height, count)
            frames: list[np.ndarray] = []
            durations: list[int] = []
            for frame in ImageSequence.Iterator(source):
                rgba = frame.convert("RGBA")
                if rgba.size != (width, height):
                    rgba = rgba.resize((width, height), Image.Resampling.LANCZOS)
                array = np.asarray(rgba, dtype=np.uint8).copy()
                array.setflags(write=False)
                frames.append(array)
                durations.append(max(10, int(frame.info.get("duration", source.info.get("duration", 100)))))
            decoded = DecodedAsset(asset_id, tuple(frames), tuple(durations), True, width, height)
    elif path.suffix.casefold() in {".mp4", ".mkv", ".webm", ".mov", ".avi"}:
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                raise ValueError(f"Could not open video asset: {path}")
            count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if count <= 0 or count > MAX_ANIMATION_FRAMES:
                raise ValueError(f"Video duration must be between 1 and {MAX_ANIMATION_FRAMES} frames")
            source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if source_width * source_height > MAX_SOURCE_PIXELS:
                raise ValueError("Source video dimensions exceed the decode safety limit")
            width, height = _fit_size(source_width, source_height, count)
            fps = capture.get(cv2.CAP_PROP_FPS)
            duration = max(10, int(1000 / fps)) if fps > 0 else 33
            frames = []
            while True:
                ok, bgr = capture.read()
                if not ok:
                    break
                if bgr.shape[1] != width or bgr.shape[0] != height:
                    bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
                rgba = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA)
                rgba.setflags(write=False)
                frames.append(rgba)
            if not frames:
                raise ValueError(f"Video asset contains no decodable frames: {path}")
            if sum(frame.nbytes for frame in frames) > MAX_ASSET_DECODE_BYTES:
                raise ValueError("Decoded video exceeds the per-asset memory limit")
            decoded = DecodedAsset(asset_id, tuple(frames), (duration,) * len(frames), True, width, height)
        finally:
            capture.release()
    else:
        with Image.open(path) as source:
            if source.width * source.height > MAX_SOURCE_PIXELS:
                raise ValueError("Source image dimensions exceed the decode safety limit")
            width, height = _fit_size(source.width, source.height, 1)
            rgba = source.convert("RGBA")
            if rgba.size != (width, height):
                rgba = rgba.resize((width, height), Image.Resampling.LANCZOS)
            array = np.asarray(rgba, dtype=np.uint8).copy()
            array.setflags(write=False)
            decoded = DecodedAsset(asset_id, (array,), (2**31 - 1,), False, width, height)
    if decoded.nbytes > MAX_ASSET_DECODE_BYTES:
        raise ValueError("Decoded asset exceeds the per-asset memory limit")
    return decoded
