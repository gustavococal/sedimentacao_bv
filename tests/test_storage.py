"""The tank list, the run folders and the move of results saved by older versions."""

import json
import os
import time
from datetime import datetime
from pathlib import Path

import cv2
import pytest

from tank_sediment import analyse_photo, build_model, storage
from tank_sediment.report import write_outputs
from tank_sediment.storage import (
    RunInfo,
    Tank,
    TankExists,
    TankNotFound,
    TankRegistry,
    list_runs,
    load_run,
    migrate_legacy,
    new_run_dir,
    normalize_name,
    run_file,
    run_path,
    same_size,
)
from tank_sediment.synthetic import colourise, render_tank


@pytest.fixture
def reg(tmp_path):
    return TankRegistry(tmp_path / "tanques.json")


def saved(reg):
    return json.loads(reg.path.read_text(encoding="utf-8"))


# ---- where the data lives ---------------------------------------------------

def test_data_folder_follows_the_environment_then_the_app_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("TANK_SEDIMENT_DATA", str(tmp_path))
    assert storage.data_dir() == tmp_path
    assert storage.results_dir() == tmp_path / "resultados"
    assert storage.tanks_path() == tmp_path / "tanques.json"
    monkeypatch.delenv("TANK_SEDIMENT_DATA")
    monkeypatch.chdir(tmp_path)  # the working folder no longer matters in a clone
    assert storage.data_dir() == storage.APP_DIR == Path(storage.__file__).resolve().parents[1]
    assert storage.results_dir(tmp_path / "x") == tmp_path / "x" / "resultados"
    assert storage.tanks_path(tmp_path / "x") == tmp_path / "x" / "tanques.json"


# ---- names ----------------------------------------------------------------------

@pytest.mark.parametrize("name", ["Tanque 1", "TANQUE  01", "tq-1", "Tanque-1", "TK 001", "tank1", "Tânque 1",
                                  "1", " tanque   1 ", "Tanque #1", "TQ.01"])
def test_ways_of_writing_tank_one(name):
    assert normalize_name(name) == "1"


@pytest.mark.parametrize("a, b", [("Tanque 1", "Tanque 10"), ("Tanque 1", "Tanque 1A"), ("Tanque 1", "Tanque 11"),
                                  ("Tanque 1", "Tanque 2"), ("Tanque 10", "Tanque 100"), ("Caldo 1", "Calda 1"),
                                  ("Tanque 1 Norte", "Tanque 1 Sul"), ("Tanque 1", "Tanque 0 1"),
                                  ("Tanque", "Tanque 1"), ("Tanque 1A", "Tanque 1B")])
def test_different_tanks_stay_different(a, b):
    assert normalize_name(a) != normalize_name(b)


@pytest.mark.parametrize("name, key", [("Tanque 1A", "1 a"), ("Tanque", "tanque"), ("Tanque Tanque", "tanque tanque"),
                                       ("Tanque 0", "0"), ("TQ 000", "0"), ("Tânque Água Clarificada", "agua clarificada"),
                                       ("Caldo clarificado", "caldo clarificado"), ("", "")])
def test_normalized_names(name, key):
    assert normalize_name(name) == key


def test_size_tolerance_is_one_centimetre():
    assert same_size(18, 9, 18.009, 9) and same_size(18, 9, 18, 8.991)
    assert same_size(18, 9, 18.01, 9.01)  # exactly 1 cm, despite floating point
    assert not same_size(18, 9, 18.011, 9)
    assert not same_size(18, 9, 18, 9.011)


# ---- the tank list ---------------------------------------------------------------

def test_add_list_get_and_find(reg):
    assert reg.list() == [] and not reg.path.exists()  # reading creates nothing
    two = reg.add("Tanque 2", 18, 9)
    ten = reg.add("Tanque 10", 20, 10)
    one = reg.add("Tanque Água 1", 12, 8)
    assert [t.name for t in reg.list()] == ["Tanque 2", "Tanque 10", "Tanque Água 1"]  # natural order
    assert reg.add("Tanque 1", 5, 5).id == "tanque-1"
    assert [t.name for t in reg.list()][:3] == ["Tanque 1", "Tanque 2", "Tanque 10"]
    assert (two.id, ten.id, one.id) == ("tanque-2", "tanque-10", "tanque-agua-1")
    assert reg.get("tanque-10") == ten and reg.get("nope") is None
    assert reg.find("TQ-02") == two and reg.find("tanque agua 001") == one and reg.find("Tanque 3") is None
    assert reg.find("") is None
    assert isinstance(two.created, str) and datetime.fromisoformat(two.created)

    data = saved(reg)
    assert data["version"] == 1 and len(data["tanks"]) == 4
    assert "Tanque Água 1" in reg.path.read_text(encoding="utf-8")  # UTF-8, not \u escapes
    assert Tank.from_dict(data["tanks"][0]) == two
    assert two.to_dict() == {"id": "tanque-2", "name": "Tanque 2", "diameter_m": 18.0, "height_m": 9.0,
                             "created": two.created}
    # another registry on the same file sees the same tanks
    assert [t.id for t in TankRegistry(reg.path).list()] == [t.id for t in reg.list()]


def test_ids_are_ascii_and_unique(reg):
    a = reg.add("Tanque Ж", 10, 5)
    b = reg.add("Tanque Я", 11, 5)
    c = reg.add("Tanque", 12, 5)
    assert (a.id, b.id, c.id) == ("tanque", "tanque-2", "tanque-3")
    long = reg.add("x" * 80, 13, 5)
    assert len(long.id) <= 60 and long.id.isascii()


def test_a_name_already_saved_is_refused(reg):
    one = reg.add("Tanque 1", 18, 9)
    for name in ("TANQUE 01", "tq-1", "Tanque-1"):
        with pytest.raises(TankExists) as info:
            reg.add(name, 30, 12, force=True)  # force does not allow a second tank of the same name
        assert info.value.conflict == "name" and info.value.tank == one
        assert "Já existe um tanque" in str(info.value) and "Tanque 1" in info.value.message
    assert len(reg.list()) == 1
    reg.add("Tanque 10", 30, 12)
    reg.add("Tanque 1A", 31, 12)
    assert len(reg.list()) == 3


def test_a_size_already_saved_asks_first(reg):
    a = reg.add("Tanque A", 18, 9)
    with pytest.raises(TankExists) as info:
        reg.add("Tanque B", 17.991, 8.991)
    assert info.value.conflict == "size" and info.value.tank == a
    assert "Tanque A" in str(info.value) and "18" in str(info.value) and "mesmo tanque" in str(info.value)
    assert isinstance(info.value, ValueError)
    b = reg.add("Tanque B", 17.991, 8.991, force=True)  # "Adicionar mesmo assim"
    assert reg.add("Tanque C", 18.011, 9).name == "Tanque C"  # more than 1 cm apart
    assert reg.add("Tanque D", 18, 9.011).name == "Tanque D"
    assert {t.id for t in reg.list()} == {a.id, b.id, "tanque-c", "tanque-d"}


def test_check_reports_clashes_while_typing(reg):
    a = reg.add("Tanque 1", 18, 9)
    b = reg.add("Tanque 2", 18, 9, force=True)
    assert reg.check("tq 01", "18", "9") == {"name": a, "size": [a, b]}
    assert reg.check("Tanque 3", "18,005", "9") == {"name": None, "size": [a, b]}
    # editing a: it already has this size, which the person accepted when b was saved
    assert reg.check("Tanque 1", 18, 9, ignore_id=a.id) == {"name": None, "size": []}
    c = reg.add("Tanque 3", 20, 10)
    assert reg.check("Tanque 3", 18, 9, ignore_id=c.id) == {"name": None, "size": [a, b]}  # c would take a new size
    for d, h in (("", ""), ("18", ""), ("abc", "9"), (None, None), ("0", "9"), ("18", "500")):
        assert reg.check("", d, h) == {"name": None, "size": []}
    assert reg.check(None, 1, 1) == {"name": None, "size": []}


def test_update_keeps_the_id_and_ignores_the_tank_itself(reg):
    a = reg.add("Tanque 1", 18, 9)
    b = reg.add("Tanque 2", 20, 10)
    renamed = reg.update(a.id, "TQ 01 ", "18,004", 9)  # same tank, written differently, size within 1 cm
    assert (renamed.id, renamed.name, renamed.diameter_m, renamed.created) == (a.id, "TQ 01", 18.004, a.created)
    with pytest.raises(TankExists) as info:
        reg.update(a.id, "tanque 2", 18, 9, force=True)
    assert (info.value.conflict, info.value.tank) == ("name", b)
    with pytest.raises(TankExists) as info:
        reg.update(a.id, "Tanque 1", 20, 10)
    assert (info.value.conflict, info.value.tank) == ("size", b)
    assert reg.update(a.id, "Tanque 1", 20, 10, force=True).diameter_m == 20
    with pytest.raises(TankNotFound):
        reg.update("gone", "Tanque 9", 1, 1)
    with pytest.raises(ValueError):
        reg.update(a.id, "", 1, 1)
    assert [t.name for t in reg.list()] == ["Tanque 1", "Tanque 2"]


def test_twin_tanks_are_not_asked_about_their_size_again(reg):
    a = reg.add("Tanque 1", 30, 12)
    b = reg.add("Tanque 2", 30, 12, force=True)  # "Adicionar mesmo assim": two tanks of one model
    assert reg.update(a.id, "Tanque 1", 30, 12) == a  # saved again with nothing changed
    renamed = reg.update(b.id, "Tanque 3", "30,004", 12)  # a rename, the size within 1 cm
    assert (renamed.id, renamed.name) == (b.id, "Tanque 3")
    c = reg.add("Tanque 4", 20, 10)
    with pytest.raises(TankExists) as info:  # taking another tank's size is still asked
        reg.update(c.id, "Tanque 4", 30, 12)
    assert (info.value.conflict, info.value.tank) == ("size", a)
    with pytest.raises(TankExists) as info:  # and a name already saved is still refused
        reg.update(b.id, "tq 1", 30, 12)
    assert (info.value.conflict, info.value.tank) == ("name", a)


@pytest.mark.parametrize("name", ["---", "#", "***", " . ", "§"])
def test_a_name_needs_a_letter_or_a_digit(reg, name):
    with pytest.raises(ValueError) as info:
        reg.add(name, 18, 9)
    assert not isinstance(info.value, TankExists) and "letra ou um número" in str(info.value)
    tank = reg.add("Tanque 1", 18, 9)
    with pytest.raises(ValueError) as info:
        reg.update(tank.id, name, 18, 9)
    assert "letra ou um número" in str(info.value)
    assert reg.add("Tanque", 20, 10).name == "Tanque"  # a generic word on its own still names a tank
    assert [t.name for t in reg.list()] == ["Tanque", "Tanque 1"]


def test_remove(reg):
    a = reg.add("Tanque 1", 18, 9)
    b = reg.add("Tanque 2", 20, 10)
    assert reg.remove(a.id) == a
    assert reg.list() == [b]
    assert reg.remove(a.id) is None
    assert reg.find("Tanque 1") is None
    assert reg.add("Tanque 1", 18, 9).id == "tanque-1"


def test_sizes_typed_with_a_decimal_comma(reg):
    t = reg.add("  Tanque   5  ", "9,5", " 12,25 ")
    assert (t.name, t.diameter_m, t.height_m) == ("Tanque 5", 9.5, 12.25)
    assert reg.add("Tanque 6", "200", "100").diameter_m == 200  # the limits themselves are allowed


@pytest.mark.parametrize("name, d, h, words", [
    ("", 18, 9, "nome"), ("   ", 18, 9, "nome"), (None, 18, 9, "nome"), ("x" * 81, 18, 9, "80"),
    ("T", 0, 9, "diâmetro"), ("T", -1, 9, "diâmetro"), ("T", 200.01, 9, "diâmetro"), ("T", "abc", 9, "diâmetro"),
    ("T", None, 9, "diâmetro"), ("T", True, 9, "diâmetro"), ("T", "nan", 9, "diâmetro"), ("T", "inf", 9, "diâmetro"),
    ("T", "1.234,5", 9, "diâmetro"), ("T", 18, 0, "altura"), ("T", 18, 100.5, "altura"), ("T", 18, "", "altura"),
])
def test_bad_input_is_refused_in_portuguese(reg, name, d, h, words):
    with pytest.raises(ValueError) as info:
        reg.add(name, d, h)
    assert not isinstance(info.value, TankExists)
    assert words in str(info.value).lower()
    assert reg.list() == []


def test_a_damaged_file_is_set_aside(reg):
    reg.path.write_text("{not json", encoding="utf-8")
    assert reg.list() == []
    backups = list(reg.path.parent.glob("tanques.corrompido-*.json"))
    assert len(backups) == 1 and backups[0].read_text(encoding="utf-8") == "{not json"
    assert not reg.path.exists()
    assert reg.warning and backups[0].name in reg.warning
    reg.add("Tanque 1", 18, 9)
    assert [t.name for t in TankRegistry(reg.path).list()] == ["Tanque 1"]

    for content in ('{"tanks": "x"}', "[1, 2]", "42", '{"version": 1}'):
        reg.path.write_text(content, encoding="utf-8")
        fresh = TankRegistry(reg.path)
        assert fresh.list() == [] and fresh.warning
    assert len(list(reg.path.parent.glob("tanques.corrompido-*.json"))) == 5  # same second: -2, -3 ...


def test_unreadable_entries_are_dropped_and_the_original_kept(reg):
    good = {"id": "tanque-1", "name": "Tanque 1", "diameter_m": 18, "height_m": 9, "created": "2026-12-01T10:00:00"}
    reg.path.write_text(json.dumps({"version": 1, "tanks": [good, {"name": "sem medidas"}, "lixo"]}), encoding="utf-8")
    assert [t.name for t in reg.list()] == ["Tanque 1"]
    assert "2 tanque(s)" in reg.warning
    backup = next(reg.path.parent.glob("tanques.corrompido-*.json"))
    assert "sem medidas" in backup.read_text(encoding="utf-8")
    assert saved(reg)["tanks"] == [good | {"diameter_m": 18.0, "height_m": 9.0}]


def test_missing_ids_are_filled_in(reg):
    reg.path.write_text(json.dumps({"version": 1, "tanks": [
        {"name": "Tanque 1", "diameter_m": 18, "height_m": 9},
        {"id": "tanque-1", "name": "Tanque 2", "diameter_m": 19, "height_m": 9},
        {"id": "../evil", "name": "Tanque 3", "diameter_m": 20, "height_m": 9}]}), encoding="utf-8")
    ids = [t.id for t in reg.list()]
    assert len(set(ids)) == 3 and all(storage._ID_RE.match(i) for i in ids)
    assert reg.warning is None


def test_an_empty_file_is_an_empty_list(reg):
    reg.path.write_text("  \n", encoding="utf-8")
    assert reg.list() == [] and reg.warning is None


def test_a_file_that_cannot_be_opened_blocks_changes(reg):
    reg.path.mkdir()  # a folder where the file should be: reading fails with an OS error
    assert reg.list() == [] and reg.warning
    with pytest.raises(ValueError) as info:
        reg.add("Tanque 1", 18, 9)
    assert "lista de tanques" in str(info.value)
    assert reg.path.is_dir()


def test_writes_are_atomic(reg, monkeypatch):
    for i in range(1, 6):
        reg.add(f"Tanque {i}", 10 + i, 9)
    assert len(saved(reg)["tanks"]) == 5
    assert sorted(p.name for p in reg.path.parent.iterdir()) == ["tanques.json"]  # no temporary files left
    before = reg.path.read_bytes()

    def broken_replace(src, dst):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(storage.os, "replace", broken_replace)
    with pytest.raises(OSError):
        reg.add("Tanque 6", 30, 9)
    monkeypatch.undo()
    assert reg.path.read_bytes() == before and len(saved(reg)["tanks"]) == 5
    assert sorted(p.name for p in reg.path.parent.iterdir()) == ["tanques.json"]


def test_a_file_briefly_locked_by_windows_is_retried(reg, monkeypatch):
    real, calls = os.replace, []

    def flaky_replace(src, dst):
        calls.append(dst)
        if len(calls) < 3:
            raise PermissionError(13, "Access is denied")
        real(src, dst)

    monkeypatch.setattr(storage.os, "replace", flaky_replace)
    reg.add("Tanque 1", 18, 9)
    monkeypatch.undo()
    assert len(calls) == 3 and [t.name for t in reg.list()] == ["Tanque 1"]


# ---- run folders ------------------------------------------------------------------

def test_two_runs_in_the_same_second_get_their_own_folders(tmp_path, monkeypatch):
    monkeypatch.setattr(storage.time, "strftime", lambda fmt, *a: "2026-12-07_101500")
    root = tmp_path / "resultados"
    made = [new_run_dir(root) for _ in range(3)]
    monkeypatch.undo()
    assert [p.name for p in made] == ["2026-12-07_101500", "2026-12-07_101500_2", "2026-12-07_101500_3"]
    assert all(p.is_dir() and not any(p.iterdir()) and storage.is_run_id(p.name) for p in made)
    real = new_run_dir(root)
    assert storage.is_run_id(real.name) and real.parent == root


def test_run_path_takes_only_run_ids(tmp_path):
    root = tmp_path / "resultados"
    (root / "2026-12-07_101500").mkdir(parents=True)
    (root / "notes").mkdir()
    assert run_path(root, "2026-12-07_101500") == root / "2026-12-07_101500"
    for bad in ("2026-12-07_101501", "notes", "..", ".", "", "2026-12-07_101500/..", "2026-12-07_101500\n",
                "../resultados/2026-12-07_101500", "2026-12-07_101500_x", None, 5):
        assert run_path(root, bad) is None


@pytest.fixture
def run_with_files(tmp_path):
    root = tmp_path / "resultados"
    run = root / "2026-12-07_101500"
    (run / "fotos").mkdir(parents=True)
    (run / "sub").mkdir()
    for rel in ("relatorio.html", "resultados.json", "fotos/01_Captura de tela 2026-11-12 101428.png",
                "fotos/02_á.png", ".hidden", "fotos/.hidden", "sub/x.png"):
        (run / rel).write_text("x", encoding="utf-8")
    (root / "secret.txt").write_text("secret", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("secret", encoding="utf-8")
    return root, run


def test_run_file_serves_run_files_and_photos(run_with_files):
    root, run = run_with_files
    rid = run.name
    assert run_file(root, rid, "relatorio.html") == (run / "relatorio.html").resolve()
    assert run_file(root, rid, "fotos/01_Captura de tela 2026-11-12 101428.png").is_file()
    assert run_file(root, rid, "fotos/02_á.png").name == "02_á.png"


@pytest.mark.parametrize("rel", [
    "../secret.txt", "../../secret.txt", "fotos/../../secret.txt", "fotos/../relatorio.html", "..", ".",
    "/etc/passwd", "C:/Windows/win.ini", "C:secret.txt", "..\\secret.txt", "fotos\\02_á.png", "\\secret.txt",
    ".hidden", "fotos/.hidden", "sub/x.png", "fotos/sub/x.png", "fotos", "fotos/", "", "missing.html",
    "relatorio.html:stream", "relatorio.html\x00.png", " relatorio.html", "relatorio.html.", "relatorio.html ",
    "//server/share/x", "NUL", "fotos/CON",
])
def test_run_file_refuses_anything_else(run_with_files, rel):
    root, run = run_with_files
    assert run_file(root, run.name, rel) is None


def test_run_file_refuses_absolute_paths_and_unknown_runs(run_with_files, tmp_path):
    root, run = run_with_files
    assert run_file(root, run.name, str(tmp_path / "secret.txt")) is None
    assert run_file(root, run.name, str(run / "relatorio.html")) is None
    assert run_file(root, "..", "secret.txt") is None
    assert run_file(root, "2026-12-07_999999", "relatorio.html") is None
    assert run_file(root, run.name, None) is None


TANK = {"diameter_m": 30.0, "shell_height_m": 11.0, "fill_height_m": 11.0, "capacity_m3": 7775.44,
        "sediment_volume_m3": 1675.17, "liquid_volume_m3": 6100.27, "sediment_pct_of_contents": 21.5,
        "liquid_pct_of_contents": 78.5, "sediment_pct_of_capacity": 21.5, "sediment_height_mean_m": 2.37,
        "sediment_height_min_m": 2.12, "sediment_height_max_m": 2.6, "wall_measured_deg": 122}


def make_run(root, rid, name="resultados.json", tank=None, run=None, photos=1, files=()):
    folder = root / rid
    folder.mkdir(parents=True)
    data = {"tank": dict(TANK, **(tank or {})), "photos": [{"file": f"p{i}.png"} for i in range(photos)],
            "wall_profile": {}}
    if run is not None:
        data = {"run": run, **data}
    if name:
        (folder / name).write_text(json.dumps(data), encoding="utf-8")
    for f in files:
        (folder / f).write_text("x", encoding="utf-8")
    return folder


def test_list_runs_newest_first(tmp_path):
    root = tmp_path / "resultados"
    make_run(root, "2026-11-13_155612", name="results.json", files=("tank_model.obj",))  # version 0.3
    make_run(root, "2026-12-01_090000", tank={"fill_pct_of_shell_height": 70.0}, photos=2,
             run={"created": "2026-12-05T08:30:00", "tank_id": "tanque-1", "tank_name": "Tanque 1", "app_version": "0.6.0"},
             files=("relatorio.html", "modelo_tanque.obj"))
    make_run(root, "2026-12-02_100000", files=("modelo_tanque.obj",))
    make_run(root, "2026-12-02_100000_2")
    make_run(root, "2026-12-02_100000_10")
    (make_run(root, "2026-12-03_100000") / "resultados.json").write_text("{broken", encoding="utf-8")
    make_run(root, "2026-12-03_110000", tank={"diameter_m": "abc"})
    make_run(root, "2026-12-04_100000", name=None)  # no results file
    make_run(root, "notes")  # not a run folder
    odd = make_run(root, "2026-13-45_999999")  # looks like a run, but is no date
    os.utime(odd / "resultados.json", (time.mktime((2026, 1, 1, 0, 0, 0, 0, 0, -1)),) * 2)
    (root / "2026-12-06_100000").write_text("a file, not a folder", encoding="utf-8")

    runs = list_runs(root)
    assert [r.id for r in runs] == ["2026-12-01_090000", "2026-12-02_100000_10", "2026-12-02_100000_2",
                                    "2026-12-02_100000", "2026-11-13_155612", "2026-13-45_999999"]
    meta, plain, legacy, odd_run = runs[0], runs[3], runs[4], runs[5]
    assert isinstance(meta, RunInfo)
    assert (meta.created, meta.tank_id, meta.tank_name) == (datetime(2026, 12, 5, 8, 30), "tanque-1", "Tanque 1")
    assert (meta.fill_pct, meta.n_photos, meta.has_report, meta.model_file) == (70.0, 2, True, "modelo_tanque.obj")
    assert (meta.diameter_m, meta.height_m, meta.sediment_pct, meta.liquid_pct, meta.sediment_volume_m3) == (
        30.0, 11.0, 21.5, 78.5, 1675.17)
    assert plain.created == datetime(2026, 12, 2, 10, 0) and plain.tank_name is None and plain.tank_id is None
    assert legacy.created == datetime(2026, 11, 13, 15, 56, 12) and legacy.model_file == "tank_model.obj"
    assert legacy.fill_pct == 100.0 and not legacy.has_report  # old runs: level taken from fill_height_m
    assert runs[2].model_file is None and runs[2].path == root / "2026-12-02_100000_2"
    assert odd_run.created == datetime(2026, 1, 1)
    assert list_runs(tmp_path / "missing") == []


def test_load_run(tmp_path):
    root = tmp_path / "resultados"
    make_run(root, "2026-12-02_100000", run={"tank_name": "Tanque 7", "created": "bad date"})
    info, data = load_run(root, "2026-12-02_100000")
    assert info.tank_name == "Tanque 7" and info.created == datetime(2026, 12, 2, 10, 0)
    assert data["tank"]["diameter_m"] == 30.0
    (make_run(root, "2026-12-03_100000") / "resultados.json").write_text("[]", encoding="utf-8")
    assert load_run(root, "2026-12-03_100000") is None
    assert load_run(root, "2026-12-09_100000") is None
    assert load_run(root, "../resultados/2026-12-02_100000") is None


def test_run_metadata_and_dates():
    tank = Tank("tanque-1", "Tanque 1", 18, 9, "2026-12-01T10:00:00")
    meta = storage.run_metadata(tank, created="2026-12-07T10:15:00")
    from tank_sediment import __version__

    assert meta == {"created": "2026-12-07T10:15:00", "tank_id": "tanque-1", "tank_name": "Tanque 1",
                    "app_version": __version__}
    assert storage.run_metadata()["tank_id"] is None
    assert datetime.fromisoformat(storage.run_metadata()["created"])
    assert storage.fmt_datetime("2026-12-07T10:15:00") == "07/12/2026 10:15"
    assert storage.fmt_datetime(datetime(2026, 1, 2, 3, 4)) == "02/01/2026 03:04"
    assert storage.fmt_datetime("ontem") == storage.fmt_datetime(None) == ""


# ---- results saved by older versions ---------------------------------------------

def old_run(folder, mtime=None, photo="01_a.png"):
    """A run folder the way versions before 0.4 wrote it."""
    (folder / "photos").mkdir(parents=True)
    (folder / "photos" / photo).write_bytes(b"png")
    (folder / "results.json").write_text(json.dumps({"tank": TANK, "photos": [{"file": photo}]}), encoding="utf-8")
    (folder / "report.html").write_text("<h1>old</h1>", encoding="utf-8")
    (folder / "tank_model.obj").write_bytes(b"mtllib tank_model.mtl\r\no sediment\r\nv 0 0 0\r\n")
    (folder / "tank_model.mtl").write_bytes(b"newmtl sediment\r\nKd 1 0 0\r\n")
    (folder / "tank_model.html").write_text("<html></html>", encoding="utf-8")
    (folder / "overlay_1_a.png").write_bytes(b"png")
    if mtime is not None:
        os.utime(folder / "results.json", (mtime, mtime))
    return folder


def tree(root):
    return sorted((str(p.relative_to(root)), p.read_bytes() if p.is_file() else None) for p in root.rglob("*"))


def test_old_results_move_into_resultados(tmp_path):
    app = tmp_path / "app"
    when = time.mktime((2026, 11, 13, 9, 44, 0, 0, 0, -1))
    old_run(app / "results" / "2026-11-13_155612")
    old_run(app / "results" / "2026-11-13_155647")
    old_run(app / "results" / "teste do joão", mtime=when)
    old_run(app / "tank_report", mtime=when + 3600)
    old_run(app / "relatorio_tanque", mtime=when + 7200)
    existing = make_run(app / "resultados", "2026-11-13_155647", files=("relatorio.html",))
    existing_before = tree(existing)
    (app / "output").mkdir()
    (app / "output" / "notas.txt").write_text("not a run", encoding="utf-8")

    lines = migrate_legacy(app)
    target = app / "resultados"
    assert sorted(p.name for p in target.iterdir()) == [
        "2026-11-13_094400", "2026-11-13_104400", "2026-11-13_114400",
        "2026-11-13_155612", "2026-11-13_155647", "2026-11-13_155647_2"]
    assert tree(existing) == existing_before  # nothing overwritten
    assert not (app / "results").exists() and not (app / "tank_report").exists()
    assert not (app / "relatorio_tanque").exists()
    assert (app / "output" / "notas.txt").exists()  # not a run, left alone
    assert any("movida para" in line and "tank_report" in line for line in lines)
    assert any("results" in line and "removida" in line for line in lines)
    assert all("não foi possível" not in line for line in lines)

    for rid in ("2026-11-13_155612", "2026-11-13_155647_2", "2026-11-13_094400", "2026-11-13_104400"):
        run = target / rid
        assert sorted(p.name for p in run.iterdir()) == [
            "fotos", "linhas_1_a.png", "modelo_tanque.html", "modelo_tanque.mtl", "modelo_tanque.obj",
            "relatorio.html", "resultados.json"]
        assert (run / "fotos" / "01_a.png").read_bytes() == b"png"
        assert (run / "modelo_tanque.obj").read_bytes() == b"mtllib modelo_tanque.mtl\r\no sediment\r\nv 0 0 0\r\n"
        assert (run / "relatorio.html").read_text(encoding="utf-8") == "<h1>old</h1>"

    runs = {r.id: r for r in list_runs(target)}
    assert set(runs) == {p.name for p in target.iterdir()}
    assert runs["2026-11-13_155612"].has_report and runs["2026-11-13_155612"].model_file == "modelo_tanque.obj"
    assert run_file(target, "2026-11-13_155612", "fotos/01_a.png") is not None

    before = tree(app)
    assert migrate_legacy(app) == []  # a second start finds nothing to do
    assert tree(app) == before


def test_results_folder_is_kept_while_something_else_is_in_it(tmp_path):
    app = tmp_path / "app"
    old_run(app / "results" / "2026-11-16_075623")
    (app / "results" / "leia-me.txt").write_text("keep me", encoding="utf-8")
    (app / "results" / "rascunho").mkdir()
    lines = migrate_legacy(app)
    assert (app / "resultados" / "2026-11-16_075623" / "resultados.json").exists()
    assert sorted(p.name for p in (app / "results").iterdir()) == ["leia-me.txt", "rascunho"]
    assert not any("removida" in line for line in lines)
    assert migrate_legacy(app) == []


def test_a_rename_never_replaces_a_current_file(tmp_path):
    app = tmp_path / "app"
    run = old_run(app / "results" / "2026-11-16_081001")
    (run / "resultados.json").write_text('{"new": true}', encoding="utf-8")
    (run / "modelo_tanque.obj").write_bytes(b"new model")
    migrate_legacy(app)
    moved = app / "resultados" / "2026-11-16_081001"
    assert (moved / "resultados.json").read_text(encoding="utf-8") == '{"new": true}'
    assert (moved / "results.json").exists()
    assert (moved / "modelo_tanque.obj").read_bytes() == b"new model"
    # the old model stays under its old name and is pointed at the material file's new name
    assert (moved / "tank_model.obj").read_bytes().startswith(b"mtllib modelo_tanque.mtl\r\n")
    assert (moved / "modelo_tanque.mtl").exists() and not (moved / "tank_model.mtl").exists()
    assert migrate_legacy(app) == []


def test_a_locked_folder_is_reported_and_moved_on_the_next_start(tmp_path, monkeypatch):
    app = tmp_path / "app"
    old_run(app / "results" / "2026-11-16_075623")

    def locked(src, dst):
        raise PermissionError(13, "Acesso negado")

    monkeypatch.setattr(storage.os, "rename", locked)
    lines = migrate_legacy(app)
    monkeypatch.undo()
    assert lines and all("não foi possível mover" in line for line in lines)
    assert (app / "results" / "2026-11-16_075623" / "results.json").exists()
    assert any("movida para" in line for line in migrate_legacy(app))
    assert (app / "resultados" / "2026-11-16_075623" / "resultados.json").exists()


def test_an_interrupted_rename_is_finished_later(tmp_path):
    app = tmp_path / "app"
    run = old_run(app / "resultados" / "2026-11-16_075623")  # moved, but the renaming stopped
    (run / "tank_model.mtl").rename(run / "modelo_tanque.mtl")
    lines = migrate_legacy(app)
    assert lines == []  # renaming files inside resultados/ needs no announcement
    assert sorted(p.name for p in run.iterdir()) == [
        "fotos", "linhas_1_a.png", "modelo_tanque.html", "modelo_tanque.mtl", "modelo_tanque.obj",
        "relatorio.html", "resultados.json"]
    assert (run / "modelo_tanque.obj").read_bytes().startswith(b"mtllib modelo_tanque.mtl\r\n")


def test_nothing_to_move(tmp_path):
    assert migrate_legacy(tmp_path / "missing") == []
    assert migrate_legacy(tmp_path) == []
    (tmp_path / "tank_report").mkdir()  # an old folder without results stays where it is
    assert migrate_legacy(tmp_path) == [] and (tmp_path / "tank_report").is_dir()


def test_other_programs_folders_stay_where_they_are(tmp_path):
    """results.json, output/ and report.html are common names: only this app's own results move."""
    app = tmp_path / "app"
    (app / "output").mkdir(parents=True)
    (app / "output" / "results.json").write_text('{"accuracy": 0.93}', encoding="utf-8")
    (app / "output" / "report.html").write_text("<p>outro programa</p>", encoding="utf-8")
    (app / "results" / "experimento_A" / "photos").mkdir(parents=True)
    (app / "results" / "experimento_A" / "results.json").write_text('{"loss": 0.1}', encoding="utf-8")
    (app / "results" / "experimento_A" / "photos" / "familia.jpg").write_bytes(b"jpg")
    (app / "results" / "experimento_B").mkdir()
    (app / "results" / "experimento_B" / "results.json").write_text("{quebrado", encoding="utf-8")
    (app / "tank_report").mkdir()
    (app / "tank_report" / "resultados.json").write_text('{"tank": {"diameter_m": "18"}}', encoding="utf-8")
    (app / "relatorio_tanque").mkdir()
    (app / "relatorio_tanque" / "results.json").write_text("[1, 2]", encoding="utf-8")
    before = tree(app)
    assert migrate_legacy(app) == []
    assert tree(app) == before and not (app / "resultados").exists()


def test_folders_this_version_wrote_with_out_stay(tmp_path):
    """A folder named with --out holds resultados.json and stays. Older runs had results.json, or used relatorio_tanque/."""
    app = tmp_path / "app"
    for name in ("output", "tank_report"):
        make_run(app, name, run=storage.run_metadata())  # version 0.6
    make_run(app / "results", "2026-12-07_101500", run=storage.run_metadata())
    make_run(app / "results", "2026-12-06_101500")  # --out results/2026-12-06_101500 with version 0.5
    make_run(app / "results", "2026-11-30_101500", name="results.json")  # a run from before 0.4
    make_run(app, "relatorio_tanque", run=storage.run_metadata())  # --out relatorio_tanque with version 0.6
    before = tree(app / "output")
    lines = migrate_legacy(app)
    old = Path("results") / "2026-11-30_101500"
    assert lines == [f"{old} movida para {Path('resultados') / old.name}"]
    assert [p.name for p in (app / "resultados").iterdir()] == [old.name]
    assert sorted(p.name for p in (app / "results").iterdir()) == ["2026-12-06_101500", "2026-12-07_101500"]
    assert all((app / n / "resultados.json").is_file() for n in ("output", "relatorio_tanque", "tank_report"))
    assert tree(app / "output") == before
    assert migrate_legacy(app) == []


def test_a_version_0_5_output_folder_with_current_names(tmp_path):
    """relatorio_tanque/ was the command line's default in 0.4 and 0.5 and moves; output/ from 0.5 is someone's choice."""
    app = tmp_path / "app"
    make_run(app, "relatorio_tanque")
    make_run(app, "output")
    lines = migrate_legacy(app)
    assert len(lines) == 1 and "relatorio_tanque movida para" in lines[0]
    assert not (app / "relatorio_tanque").exists() and (app / "output" / "resultados.json").is_file()
    assert migrate_legacy(app) == []


def test_a_model_held_open_keeps_its_colours_until_the_next_start(tmp_path, monkeypatch):
    app = tmp_path / "app"
    old_run(app / "results" / "2026-11-13_155612")
    real = os.replace

    def held_open(src, dst):  # another program has the model open for the whole start
        if str(dst).endswith(".obj"):
            raise PermissionError(13, "O arquivo já está sendo usado por outro processo")
        real(src, dst)

    monkeypatch.setattr(storage.os, "replace", held_open)
    monkeypatch.setattr(storage.time, "sleep", lambda seconds: None)
    lines = migrate_legacy(app)
    monkeypatch.undo()
    run = app / "resultados" / "2026-11-13_155612"
    assert any("movida para" in line for line in lines)
    assert any("não foi possível atualizar" in line and "modelo_tanque.obj" in line for line in lines)
    # the material file keeps the name the model asks for, and no temporary copy is left behind
    assert (run / "modelo_tanque.obj").read_bytes().startswith(b"mtllib tank_model.mtl\r\n")
    assert (run / "tank_model.mtl").is_file() and not (run / "modelo_tanque.mtl").exists()
    assert not list(run.glob("*.tmp"))

    assert migrate_legacy(app) == []  # the next start, with the file closed, finishes the job
    assert sorted(p.name for p in run.iterdir()) == [
        "fotos", "linhas_1_a.png", "modelo_tanque.html", "modelo_tanque.mtl", "modelo_tanque.obj",
        "relatorio.html", "resultados.json"]
    assert (run / "modelo_tanque.obj").read_bytes() == b"mtllib modelo_tanque.mtl\r\no sediment\r\nv 0 0 0\r\n"
    before = tree(app)
    assert migrate_legacy(app) == [] and tree(app) == before


def test_a_model_held_open_for_a_moment_is_retried(tmp_path, monkeypatch):
    app = tmp_path / "app"
    old_run(app / "tank_report")
    real, refused = os.replace, []

    def briefly_held(src, dst):
        if str(dst).endswith(".obj") and not refused:
            refused.append(dst)
            raise PermissionError(13, "O arquivo já está sendo usado por outro processo")
        real(src, dst)

    monkeypatch.setattr(storage.os, "replace", briefly_held)
    lines = migrate_legacy(app)
    monkeypatch.undo()
    assert len(refused) == 1 and all("não foi possível" not in line for line in lines)
    [run] = (app / "resultados").iterdir()
    assert (run / "modelo_tanque.obj").read_bytes().startswith(b"mtllib modelo_tanque.mtl\r\n")
    assert (run / "modelo_tanque.mtl").is_file() and not list(run.glob("*.tmp"))


def test_a_model_left_pointing_at_the_old_material_file_is_fixed_on_the_next_start(tmp_path):
    """A start that renamed tank_model.mtl but could not rewrite the model, as an earlier build could leave it."""
    run = old_run(tmp_path / "app" / "resultados" / "2026-11-13_155612")
    for old, new in (("results.json", "resultados.json"), ("report.html", "relatorio.html"),
                     ("tank_model.html", "modelo_tanque.html"), ("photos", "fotos"),
                     ("overlay_1_a.png", "linhas_1_a.png"), ("tank_model.obj", "modelo_tanque.obj"),
                     ("tank_model.mtl", "modelo_tanque.mtl")):
        (run / old).rename(run / new)
    (run / "modelo_tanque.obj.tmp").write_bytes(b"half written")
    assert (run / "modelo_tanque.obj").read_bytes().startswith(b"mtllib tank_model.mtl\r\n")
    assert migrate_legacy(tmp_path / "app") == []
    assert (run / "modelo_tanque.obj").read_bytes() == b"mtllib modelo_tanque.mtl\r\no sediment\r\nv 0 0 0\r\n"
    assert not (run / "modelo_tanque.obj.tmp").exists()
    before = tree(tmp_path / "app")
    assert migrate_legacy(tmp_path / "app") == [] and tree(tmp_path / "app") == before


def test_old_data_folders_stay_out_of_git():
    """Until the app has moved them, results/ and the other old folders hold the person's photos."""
    entries = (storage.APP_DIR / ".gitignore").read_text(encoding="utf-8").splitlines()
    for entry in ("resultados/", "tanques.json", "tanques.corrompido-*.json",
                  "results/", "tank_report/", "relatorio_tanque/", "output/"):
        assert entry in entries, entry


# ---- run details in the results file and the report -------------------------------

@pytest.fixture(scope="module")
def analysed(tmp_path_factory):
    folder = tmp_path_factory.mktemp("photo")
    path = folder / "tank.png"
    cv2.imwrite(str(path), colourise(render_tank(sediment=0.25)))
    photo = analyse_photo(path, diameter=20, height=10)
    return photo, build_model([photo], diameter=20, height=10)


def test_results_file_records_the_tank_and_the_time(tmp_path, analysed):
    from tank_sediment import __version__

    photo, model = analysed
    root = tmp_path / "resultados"
    out = new_run_dir(root)
    run = {"created": "2026-12-07T10:15:00", "tank_id": "tanque-1", "tank_name": "Tanque <1> & Cia",
           "app_version": __version__}
    written = write_outputs(out, [photo], model, plotly_js="cdn", run=run)
    data = json.loads(written["results"].read_text(encoding="utf-8"))
    assert data["run"] == run and list(data)[:2] == ["run", "tank"]
    report = written["report"].read_text(encoding="utf-8")
    assert "Tanque &lt;1&gt; &amp; Cia" in report and "<1>" not in report
    assert "07/12/2026 10:15" in report
    assert (out / "linhas_1_tank.png").is_file()

    info = list_runs(root)[0]
    assert (info.id, info.tank_id, info.tank_name, info.created) == (
        out.name, "tanque-1", "Tanque <1> & Cia", datetime(2026, 12, 7, 10, 15))
    assert info.has_report and info.model_file == "modelo_tanque.obj" and info.n_photos == 1
    assert info.sediment_pct == pytest.approx(25, abs=1.5) and info.fill_pct == 100.0


def test_missing_run_details_are_filled_in(tmp_path, analysed):
    from tank_sediment import __version__

    photo, model = analysed
    data = json.loads(write_outputs(tmp_path / "a", [photo], model, report=False, plotly_js="cdn",
                                    run={"tank_name": "Tanque 2"})["results"].read_text(encoding="utf-8"))
    assert data["run"]["tank_name"] == "Tanque 2" and data["run"]["tank_id"] is None
    assert data["run"]["app_version"] == __version__ and datetime.fromisoformat(data["run"]["created"])

    written = write_outputs(tmp_path / "b", [photo], model, plotly_js="cdn")  # without run, as before
    assert "run" not in json.loads(written["results"].read_text(encoding="utf-8"))
    assert "<h1>Relatório de sedimento do tanque</h1>" in written["report"].read_text(encoding="utf-8")


def test_line_pictures_are_written_under_a_folder_with_accents(tmp_path, analysed):
    """A clone on a Portuguese OneDrive desktop: the run folder's full path has an accent."""
    import numpy as np

    photo, model = analysed
    out = tmp_path / "OneDrive - Empresa" / "Área de Trabalho" / "tank-sediment" / "resultados" / "2026-12-07_101500"
    written = write_outputs(out, [photo], model, report=False, plotly_js="cdn")
    picture = out / "linhas_1_tank.png"
    assert written["overlay_1"] == picture and picture.is_file()
    assert cv2.imdecode(np.fromfile(str(picture), np.uint8), cv2.IMREAD_COLOR) is not None
