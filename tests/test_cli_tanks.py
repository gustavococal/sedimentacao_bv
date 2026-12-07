"""The command line with the saved tank list, the default results folder and the move of old results."""

import json
import re
from datetime import datetime

import cv2
import pytest

from tank_sediment import __version__, storage
from tank_sediment.cli import build_parser, main
from tank_sediment.report import REPORT_FILE, RESULTS_FILE
from tank_sediment.storage import RUN_ID_RE, TankRegistry, list_runs
from tank_sediment.synthetic import colourise, render_tank

FAST = ["--mark", "never", "--plotly-cdn"]  # no marking page, small HTML files


@pytest.fixture
def data(tmp_path, monkeypatch):
    """The app's data folder for this test: tanques.json and resultados/ live here."""
    monkeypatch.setenv("TANK_SEDIMENT_DATA", str(tmp_path))
    return tmp_path


@pytest.fixture
def photo(tmp_path_factory):
    path = tmp_path_factory.mktemp("fotos") / "tank.png"
    cv2.imwrite(str(path), colourise(render_tank(sediment=0.25)))
    return path


def tanks(data, *entries):
    reg = TankRegistry(data / "tanques.json")
    for name, diameter, height in entries:
        reg.add(name, diameter, height, force=True)
    return reg


def only_run(data):
    runs = sorted((data / "resultados").iterdir())
    assert len(runs) == 1
    return runs[0], json.loads((runs[0] / RESULTS_FILE).read_text(encoding="utf-8"))


def test_tank_option_takes_the_saved_size(data, photo, capsys):
    saved = tanks(data, ("Tanque 1", "20,5", 10), ("Tanque 2", 30, 12)).find("tanque 1")
    assert main([str(photo), "--tank", "TQ-01", *FAST], interactive=False) == 0
    out = capsys.readouterr().out
    assert "Tanque escolhido: Tanque 1, Ø 20,5 m × 10 m" in out
    assert "obs.:" not in out

    folder, result = only_run(data)
    assert (result["tank"]["diameter_m"], result["tank"]["shell_height_m"]) == (20.5, 10)
    assert (result["run"]["tank_id"], result["run"]["tank_name"]) == (saved.id, "Tanque 1")
    assert "<h1>Relatório de sedimento: Tanque 1</h1>" in (folder / REPORT_FILE).read_text(encoding="utf-8")
    assert [r.tank_name for r in list_runs(data / "resultados")] == ["Tanque 1"]


def test_sizes_typed_with_the_tank_win(data, photo, tmp_path_factory, capsys):
    tanks(data, ("Tanque 1", 20, 10))
    out_dir = tmp_path_factory.mktemp("saida") / "caldo"
    assert main([str(photo), "--tank", "Tanque 1", "--diameter", "22", "--out", str(out_dir), "--no-report", *FAST],
                interactive=False) == 0
    printed = capsys.readouterr().out
    assert "--diameter 22 vale no lugar do valor salvo para o diâmetro (20 m)" in printed
    assert "--height" not in printed
    # the summary names the tank with the sizes its volumes were computed for
    assert printed.split("Conteúdo do tanque\n", 1)[1].splitlines()[0] == "  Tanque 1, Ø 22 m × 10 m"

    result = json.loads((out_dir / RESULTS_FILE).read_text(encoding="utf-8"))
    assert (result["tank"]["diameter_m"], result["tank"]["shell_height_m"]) == (22, 10)
    assert result["run"]["tank_name"] == "Tanque 1"  # the folder named with --out still records the tank
    assert not (data / "resultados").exists()
    assert "Análises anteriores" not in printed  # a folder of its own is not in the history


def test_unknown_tank_stops_with_the_saved_names(data, photo, capsys):
    tanks(data, ("Tanque 10", 30, 12), ("Tanque 2", 20, 10))
    with pytest.raises(SystemExit) as stop:
        main([str(photo), "--tank", "Tanque 9", "--diameter", "20", "--height", "10"], interactive=False)
    assert stop.value.code == 2
    err = capsys.readouterr().err
    assert 'nenhum tanque salvo se chama "Tanque 9"' in err and "Tanques salvos: Tanque 2; Tanque 10" in err
    assert not (data / "resultados").exists()


def test_unknown_tank_with_an_empty_list_points_to_the_browser_app(data, photo, capsys):
    with pytest.raises(SystemExit):
        main([str(photo), "--tank", "Tanque 9"], interactive=False)
    err = capsys.readouterr().err
    assert "lista de tanques está vazia" in err and "app do navegador" in err


def test_missing_size_mentions_the_tank_option(data, photo, capsys):
    with pytest.raises(SystemExit):
        main([str(photo)], interactive=False)
    assert "faltam: --diameter, --height (ou --tank" in capsys.readouterr().err


def test_list_tanks(data, capsys):
    assert main(["--list-tanks"]) == 0
    assert "Nenhum tanque salvo ainda" in capsys.readouterr().out

    tanks(data, ("Tanque 10", 30, 12), ("Tanque 2", 9.5, 12), ("Caldo clarificado", 18, 9))
    assert main(["--list-tanks"]) == 0
    out = capsys.readouterr().out
    lines = [line.strip() for line in out.splitlines() if "Ø" in line]
    assert lines == ["Caldo clarificado, Ø 18 m × 9 m", "Tanque 2, Ø 9,5 m × 12 m", "Tanque 10, Ø 30 m × 12 m"]
    assert str(data / "tanques.json") in out


def test_a_damaged_tank_list_is_reported(data, capsys):
    (data / "tanques.json").write_text("{not json", encoding="utf-8")
    assert main(["--list-tanks"]) == 0
    captured = capsys.readouterr()
    assert "Nenhum tanque salvo ainda" in captured.out
    assert "obs.: A lista de tanques estava danificada" in captured.err
    assert list(data.glob("tanques.corrompido-*.json"))


def test_default_out_is_a_new_folder_in_resultados(data, photo, tmp_path_factory, monkeypatch, capsys):
    elsewhere = tmp_path_factory.mktemp("outra_pasta")
    monkeypatch.chdir(elsewhere)  # a shortcut started from another folder still saves in the app folder
    args = [str(photo), "--diameter", "20", "--height", "10", "--no-report", *FAST]
    assert main(args, interactive=False) == 0
    assert 'Esta análise aparece em "Análises anteriores"' in capsys.readouterr().out
    assert main(args, interactive=False) == 0

    folders = sorted((data / "resultados").iterdir())
    assert len(folders) == 2 and all(re.match(RUN_ID_RE, f.name) for f in folders)
    for folder in folders:
        run = json.loads((folder / RESULTS_FILE).read_text(encoding="utf-8"))["run"]
        assert set(run) == {"created", "tank_id", "tank_name", "app_version"}
        assert run["tank_id"] is None and run["tank_name"] is None and run["app_version"] == __version__
        assert datetime.strptime(run["created"], "%Y-%m-%dT%H:%M:%S")
    assert len(list_runs(data / "resultados")) == 2
    assert list(elsewhere.iterdir()) == []


OLD_RESULTS = {"tank": {"diameter_m": 18.0, "shell_height_m": 9.0, "sediment_pct_of_contents": 21.5,
                        "liquid_pct_of_contents": 78.5, "sediment_volume_m3": 490.0}, "photos": []}


def test_old_results_are_moved_at_start(data, capsys):
    old = data / "results" / "2026-11-13_155612"
    old.mkdir(parents=True)
    (old / "results.json").write_text(json.dumps(OLD_RESULTS), encoding="utf-8")
    assert main(["--list-tanks"]) == 0
    out = capsys.readouterr().out
    assert "resultados antigos: " in out
    assert (data / "resultados" / "2026-11-13_155612" / RESULTS_FILE).is_file()
    assert not (data / "results").exists()

    assert main(["--list-tanks"]) == 0  # nothing left to move
    assert "resultados antigos" not in capsys.readouterr().out


def test_the_move_runs_in_the_data_folder(data, monkeypatch, capsys):
    calls = []

    def fake(root):
        calls.append(root)
        return ["results\\x movida para resultados\\x"]

    monkeypatch.setattr(storage, "migrate_legacy", fake)
    monkeypatch.setattr("tank_sediment.webapp.run_app", lambda **kw: None)
    assert main([], interactive=True) == 0
    assert calls == [data]
    assert "resultados antigos: results\\x movida para resultados\\x" in capsys.readouterr().out


def test_a_failing_move_does_not_stop_the_app(data, photo, monkeypatch, capsys):
    def broken(root):
        raise RuntimeError("disco cheio")

    started = []
    monkeypatch.setattr(storage, "migrate_legacy", broken)
    monkeypatch.setattr("tank_sediment.webapp.run_app", lambda **kw: started.append(kw))
    assert main([], interactive=True) == 0
    assert started == [{"port": 8765}]
    assert "resultados antigos: não foi possível conferir as pastas antigas (disco cheio)" in capsys.readouterr().out

    assert main([str(photo), "--diameter", "20", "--height", "10", "--no-report", *FAST], interactive=False) == 0
    assert len(list_runs(data / "resultados")) == 1


def test_a_saved_tank_is_picked_by_its_number(data, photo, monkeypatch, capsys):
    tanks(data, ("Tanque 10", 30, 12), ("Tanque 2", 20, 10))
    answers = iter(["7", "dois", "1"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    assert main([str(photo), "--no-report", *FAST], interactive=True) == 0
    out = capsys.readouterr().out
    assert " 1. Tanque 2, Ø 20 m × 10 m" in out and " 2. Tanque 10, Ø 30 m × 12 m" in out
    assert out.count("Digite um número de 1 a 2") == 2

    _, result = only_run(data)
    assert (result["tank"]["diameter_m"], result["tank"]["shell_height_m"]) == (20, 10)
    assert result["run"]["tank_name"] == "Tanque 2"


def test_enter_skips_the_list_and_asks_for_the_size(data, photo, monkeypatch):
    tanks(data, ("Tanque 2", 30, 12))
    answers = iter(["", "20", "10"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    assert main([str(photo), "--no-report", *FAST], interactive=True) == 0
    _, result = only_run(data)
    assert (result["tank"]["diameter_m"], result["tank"]["shell_height_m"]) == (20, 10)
    assert result["run"]["tank_name"] is None


def test_an_installed_copy_moves_nothing_from_the_working_folder(tmp_path, monkeypatch, capsys):
    """Without a clone the data folder is wherever the app was started, and its results/ may be anyone's."""
    installed = tmp_path / "site-packages"
    installed.mkdir()
    monkeypatch.setattr(storage, "APP_DIR", installed)  # no pyproject.toml beside the package
    monkeypatch.delenv("TANK_SEDIMENT_DATA")
    documentos = tmp_path / "Documentos"
    for folder in (documentos / "output", documentos / "results" / "2026-11-13_155612"):
        folder.mkdir(parents=True)
        (folder / "results.json").write_text(json.dumps(OLD_RESULTS), encoding="utf-8")
    monkeypatch.chdir(documentos)
    before = sorted(p.relative_to(documentos) for p in documentos.rglob("*"))
    assert storage.data_dir_is_working_folder()
    assert main(["--list-tanks"]) == 0
    assert "resultados antigos" not in capsys.readouterr().out
    assert sorted(p.relative_to(documentos) for p in documentos.rglob("*")) == before

    monkeypatch.setenv("TANK_SEDIMENT_DATA", str(documentos))  # a folder chosen on purpose is the app's own
    assert not storage.data_dir_is_working_folder()


def test_a_folder_chosen_with_out_stays_where_it_is(data, photo, monkeypatch, capsys):
    monkeypatch.chdir(data)  # run.bat starts in the app folder, so "--out output" lands beside resultados/
    args = [str(photo), "--diameter", "20", "--height", "10", "--out", "output", "--no-report", *FAST]
    assert main(args, interactive=False) == 0
    assert main(["--list-tanks"]) == 0  # the next start
    assert "resultados antigos" not in capsys.readouterr().out
    assert (data / "output" / RESULTS_FILE).is_file() and not (data / "resultados").exists()


def test_command_line_errors_and_help_are_in_portuguese(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["foto.png", "--tank"])
    assert stop.value.code == 2
    err = capsys.readouterr().err
    assert err.startswith("uso: tank-sediment") and "tank-sediment: erro: --tank precisa de um valor" in err
    for argv, words in ((["foto.png", "--diameter", "abc"], '--diameter: "abc" não é um número'),
                        (["foto.png", "--height", "0"], "--height: precisa ser maior que zero"),
                        (["foto.png", "--palette", "verde"], "'verde' não é uma escolha válida"),
                        (["foto.png", "--port", "x"], "--port: 'x' não é um número inteiro"),
                        (["foto.png", "--nada"], "opções desconhecidas: --nada"),
                        (["foto.png", "--azimuth"], "--azimuth precisa de pelo menos um valor")):
        with pytest.raises(SystemExit):
            main(argv)
        err = capsys.readouterr().err
        assert words in err, argv
        assert not any(english in err for english in ("usage:", "error:", "argument", "expected", "invalid")), err

    text = build_parser().format_help()
    assert text.startswith("uso: tank-sediment") and "\nargumentos:\n" in text and "\nopções:\n" in text
    assert not any(english in text for english in ("usage:", "positional arguments", "options:", "DIAMETER", "HEIGHT"))


def test_numbers_on_the_command_line_take_a_decimal_comma(data, photo, capsys):
    args = build_parser().parse_args(["foto.png", "--diameter", "20,5", "--height", "9.5", "--fill-height", "8,25",
                                      "--azimuth", "0", "-22,5", "45", "--min-contrast", "0,1"])
    assert (args.diameter, args.height, args.fill_height, args.min_contrast) == (20.5, 9.5, 8.25, 0.1)
    assert args.azimuth == [0, -22.5, 45]
    assert main([str(photo), "--diameter", "20,5", "--height", "10", *FAST], interactive=False) == 0
    _, result = only_run(data)
    assert result["tank"]["diameter_m"] == 20.5


def test_update_reads_portuguese_commit_subjects(tmp_path, monkeypatch):
    """Installed copies print the subjects of new commits; git writes them in UTF-8 whatever the code page."""
    import shutil
    import subprocess

    from tank_sediment.update import _git

    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    for key, value in (("GIT_AUTHOR_NAME", "teste"), ("GIT_AUTHOR_EMAIL", "teste@example.com"),
                       ("GIT_COMMITTER_NAME", "teste"), ("GIT_COMMITTER_EMAIL", "teste@example.com")):
        monkeypatch.setenv(key, value)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subject = "Lista de tanques e análises anteriores, ação concluída"
    subprocess.run(["git", "-C", str(tmp_path), "-c", "i18n.commitEncoding=utf-8", "commit", "-q", "--allow-empty",
                    "-m", subject], check=True)
    assert _git(tmp_path, "log", "--format=%s", "-1").stdout.strip() == subject
