from pathlib import Path

from docu_studio.assets.overlays import ensure_default_pack


def test_ensure_default_pack_creates_assets(tmp_path: Path):
    pack = ensure_default_pack(tmp_path / "pack", watermark_label="GGF")
    for key in ("vignette", "grain", "watermark", "sfx"):
        assert pack[key].is_file()
        assert pack[key].stat().st_size > 0
