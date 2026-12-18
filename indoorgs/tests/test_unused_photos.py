"""Photos that a photo folder holds but the pipeline will not read are named, not dropped silently."""
import numpy as np
import pytest

from indoorgs.stages import extract as ex


def _jpg(path, w=64, h=48, seed=0):
    import cv2
    im = np.random.default_rng(seed).integers(0, 255, (h, w, 3), np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", im)
    buf.tofile(str(path))


def test_mixed_heic_raw_and_subfolders_named(tmp_path):
    d = tmp_path / "iphone"
    for i in range(3):
        _jpg(d / f"IMG_{i}.JPG", seed=i)
    for n in ("IMG_10.HEIC", "IMG_11.heic", "IMG_12.DNG"):
        (d / n).write_bytes(b"x")
    _jpg(d / "day2" / "a.jpg")
    (d / "empty").mkdir()
    msgs = ex.unused_photos(d)
    assert any("2 HEIC" in m and "1 RAW" in m for m in msgs)
    assert any("day2" in m and "empty" not in m for m in msgs)
    log = []
    info = ex.pick_photos(d, tmp_path / "frames", 0, log=log.append)
    assert info["count"] == 3 and len(list((tmp_path / "frames").iterdir())) == 3
    assert sum("warning:" in m for m in log) == 2


def test_clean_folder_has_no_note(tmp_path):
    _jpg(tmp_path / "a.jpg")
    assert ex.unused_photos(tmp_path) == []


def test_only_heic_error_names_it(tmp_path):
    (tmp_path / "IMG_1.HEIC").write_bytes(b"x")
    with pytest.raises(ValueError, match="1 HEIC"):
        ex.pick_photos(tmp_path, tmp_path / "frames", 0, log=lambda m: None)


def test_init_and_check_warn(tmp_path, capsys):
    from indoorgs import cli
    d = tmp_path / "photos"
    for i in range(3):
        _jpg(d / f"{i}.jpg", seed=i)
    (d / "x.heic").write_bytes(b"x")
    assert cli.main(["init", str(tmp_path / "p"), "--images", str(d)]) == 0
    assert "1 HEIC" in capsys.readouterr().out
    cli.main(["check", str(tmp_path / "p")])
    assert "1 HEIC" in capsys.readouterr().out


# --- review 16 (12-18) ---

def test_raw_plus_jpg_pairs_and_hidden_files_not_counted(tmp_path):
    for i in range(2):
        _jpg(tmp_path / f"IMG_{i}.JPG", seed=i)
        (tmp_path / f"IMG_{i}.DNG").write_bytes(b"raw")
    (tmp_path / "._IMG_2.HEIC").write_bytes(b"mac")
    (tmp_path / "._IMG_3.JPG").write_bytes(b"mac")
    assert ex.unused_photos(tmp_path) == []
    assert [f.name for f in ex.list_photos(tmp_path)] == ["IMG_0.JPG", "IMG_1.JPG"]
    (tmp_path / "IMG_9.DNG").write_bytes(b"raw only")
    msg = ex.unused_photos(tmp_path)
    assert len(msg) == 1 and "1 RAW" in msg[0] and "iPhone" not in msg[0]


def test_subfolder_that_is_its_own_section_not_reported(tmp_path, capsys):
    from indoorgs import cli
    d = tmp_path / "photos"
    for i in range(3):
        _jpg(d / f"{i}.jpg", seed=i)
        _jpg(d / "day2" / f"{i}.jpg", seed=i + 5)
    assert ex.unused_photos(d, exclude=[d / "day2"]) == []
    assert cli.main(["init", str(tmp_path / "p"), "--images", str(d), "--images", str(d / "day2")]) == 0
    cli.main(["check", str(tmp_path / "p")])
    assert "sub-folders" not in capsys.readouterr().out


def test_check_names_heic_only_folder(tmp_path, capsys):
    from indoorgs import cli
    d = tmp_path / "photos"
    _jpg(d / "0.jpg")
    assert cli.main(["init", str(tmp_path / "p"), "--images", str(d)]) == 0
    (d / "0.jpg").unlink()
    (d / "a.heic").write_bytes(b"x")
    cli.main(["check", str(tmp_path / "p")])
    assert "1 HEIC" in capsys.readouterr().out
