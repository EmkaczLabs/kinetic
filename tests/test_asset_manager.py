from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from kinetic.asset_manager import AssetCacheManager, AssetManager, ByteLRUCache, DecodedAsset


def test_byte_lru_evicts_least_recently_used_and_rejects_oversize() -> None:
    cache: ByteLRUCache[bytes] = ByteLRUCache(8, lambda value: len(value))
    cache.put("a", b"aaaa")
    cache.put("b", b"bbbb")
    assert cache.get("a") == b"aaaa"
    cache.put("c", b"cccc")
    assert cache.get("a") == b"aaaa"
    assert cache.get("b") is None
    assert cache.stats["used_bytes"] == 8
    assert cache.stats["evictions"] == 1
    with pytest.raises(ValueError, match="budget"):
        cache.put("oversize", b"012345678")


def test_asset_import_async_decode_metadata_and_delete(tmp_path: Path) -> None:
    source = tmp_path / "smile.png"
    Image.new("RGBA", (20, 10), (200, 30, 40, 128)).save(source)
    cache = AssetCacheManager(ram_budget=2_000, vram_budget=1_000)
    manager = AssetManager(tmp_path / "library", cache=cache)
    try:
        item = manager.import_paths_async([source]).result(timeout=2)[0]
        assert item.available and item.kind == "image"
        favorite = manager.update_metadata(item.id, tags=("reaction",), favorite=True)
        assert favorite.favorite and favorite.tags == ("reaction",)
        decoded = manager.load_async(item.id).result(timeout=2)
        assert decoded.frames[0].shape == (10, 20, 4)
        assert cache.ram.stats["used_bytes"] == 800
        collection = manager.create_collection("Memes", [item.id])
        assert manager.collection_assets(collection.id) == (item.id,)
        manager.delete(item.id)
        assert source.exists()
        assert item.id not in manager.assets
        assert not Path(item.path).exists()
        assert cache.ram.stats["used_bytes"] == 0
    finally:
        manager.close()


def test_animation_decodes_once_and_selects_frame_by_time(tmp_path: Path) -> None:
    path = tmp_path / "blink.gif"
    frames = [Image.new("RGBA", (8, 8), color) for color in ((255, 0, 0, 255), (0, 255, 0, 255))]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=[100, 200], loop=0)
    manager = AssetManager(tmp_path / "library")
    try:
        item = manager.import_paths_async([path]).result(timeout=2)[0]
        decoded = manager.load_async(item.id).result(timeout=2)
        assert len(decoded.frames) == 2
        assert decoded.frame_at(0.05)[0, 0].tolist() == [255, 0, 0, 255]
        assert decoded.frame_at(0.15)[0, 0].tolist() == [0, 255, 0, 255]
        assert manager.load_async(item.id).result(timeout=2) is decoded
    finally:
        manager.close()


def test_ram_and_vram_budgets_are_separate_and_enforced() -> None:
    cache = AssetCacheManager(ram_budget=16, vram_budget=12)
    arr = np.zeros((2, 2, 4), dtype=np.uint8)
    frame = DecodedAsset("x", (arr,), (100,), False, 2, 2)
    cache.ram.put("x", frame)
    cache.vram.put("gpu-x", object(), size_bytes=8)
    cache.vram.put("gpu-y", object(), size_bytes=8)
    assert cache.ram.stats["used_bytes"] == 16
    assert cache.vram.stats["used_bytes"] == 8
    assert cache.vram.stats["items"] == 1


def test_large_library_import_does_not_decode_until_requested(tmp_path: Path) -> None:
    folder = tmp_path / "many"
    folder.mkdir()
    for index in range(20):
        Image.new("RGBA", (4, 4), (index, 0, 0, 255)).save(folder / f"{index}.png")
    manager = AssetManager(tmp_path / "library", AssetCacheManager(ram_budget=256, vram_budget=64))
    try:
        imported = manager.import_folder_async(folder).result(timeout=3)
        assert len(imported) == 20
        assert manager.cache.ram.stats["used_bytes"] == 0
        manager.load_async(imported[0].id).result(timeout=3)
        assert manager.cache.ram.stats["used_bytes"] == 64
        manager.load_async(imported[1].id).result(timeout=3)
        assert manager.cache.ram.stats["used_bytes"] <= 256
    finally:
        manager.close()
