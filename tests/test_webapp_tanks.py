"""The browser app: the tank list, choosing a tank before analysing, and the pages of past analyses."""

import base64
import http.client
import json
import os
import threading
import urllib.error
import urllib.request

import cv2
import numpy as np
import pytest

from tank_sediment import __version__, storage
from tank_sediment.synthetic import colourise, render_tank
from tank_sediment.webapp import TankApp, make_server

RID = "2026-11-13_155612"


class Browser:
    """Talks to the app the way its pages do."""

    def __init__(self, tmp_path):
        self.results = tmp_path / "resultados"
        self.tanks_file = tmp_path / "tanques.json"
        self.app = TankApp(self.results, tanks_path=self.tanks_file)
        self.server = make_server(self.app)
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def get(self, path):
        """Status, the path it ended on, and the body. Redirects are followed."""
        try:
            with urllib.request.urlopen(self.url + path) as res:
                return res.status, res.geturl()[len(self.url):], res.read()
        except urllib.error.HTTPError as err:
            return err.code, path, err.read()

    def get_json(self, path):
        code, _, body = self.get(path)
        return code, json.loads(body)

    def page(self, path):
        return self.get(path)[2].decode("utf-8")

    def raw_get(self, path):
        """GET with the path sent exactly as written: no client tidies up the dots."""
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request("GET", path)
            res = conn.getresponse()
            return res.status, res.read()
        finally:
            conn.close()

    def post(self, path, payload=None, headers=None):
        req = urllib.request.Request(self.url + path, data=json.dumps({} if payload is None else payload).encode(),
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req) as res:
                return res.status, _decoded(res)
        except urllib.error.HTTPError as err:
            return err.code, _decoded(err)


def _decoded(res):
    body = res.read()
    if res.headers.get_content_type() == "application/json":
        return json.loads(body)
    return body.decode("utf-8")


@pytest.fixture
def browser(tmp_path):
    b = Browser(tmp_path)
    yield b
    b.close()


def save_photo(path, azimuth=0, **kw):
    cv2.imwrite(str(path), colourise(render_tank(camera_azimuth_deg=azimuth, **kw)))
    return path


def upload(path):
    return {"name": path.name, "data": base64.b64encode(path.read_bytes()).decode()}


def add_tank(browser, name, diameter, height, **kw):
    code, reply = browser.post("/api/tanks", {"name": name, "diameter": diameter, "height": height, **kw})
    assert code == 200, reply
    return reply["tank"]


SUMMARY = {"diameter_m": 18.0, "shell_height_m": 9.0, "capacity_m3": 2290.2, "sediment_volume_m3": 458.0,
           "liquid_volume_m3": 1832.2, "sediment_pct_of_capacity": 20.0, "sediment_height_mean_m": 1.8,
           "sediment_height_min_m": 1.5, "sediment_height_max_m": 2.1, "wall_measured_deg": 120}


def fake_run(results, run_id, sediment=20.0, run=None, report=False, old_names=False, fill_height=9.0, fill_pct=100.0):
    """A saved analysis written straight to disk, the way this or an older version left it."""
    folder = results / run_id
    photos = folder / ("photos" if old_names else storage.PHOTOS_DIR)
    photos.mkdir(parents=True)
    tank = dict(SUMMARY, sediment_pct_of_contents=sediment, liquid_pct_of_contents=round(100 - sediment, 1))
    if fill_height is not None:
        tank["fill_height_m"] = fill_height
    if fill_pct is not None:
        tank["fill_pct_of_shell_height"] = fill_pct
    data = {"tank": tank, "wall_profile": {},
            "photos": [{"file": f"C:\\Users\\x\\results\\{run_id}\\photos\\01_vista.png", "camera_azimuth_deg": -25.0,
                        "camera_azimuth_source": "foto de referência", "ok": True,
                        "sediment_pct_of_shell_height": sediment, "frames": []}]}
    if run is not None:
        data = {"run": run, **data}
    (folder / ("results.json" if old_names else storage.RESULTS_FILE)).write_text(json.dumps(data), encoding="utf-8")
    picture = np.full((12, 16, 3), 90, np.uint8)
    cv2.imwrite(str(photos / "01_vista.png"), picture)
    cv2.imwrite(str(folder / f"{'overlay_' if old_names else 'linhas_'}1_01_vista.png"), picture)
    if report:
        (folder / storage.REPORT_FILE).write_text("<!doctype html><title>relatório</title><p>relatório</p>", encoding="utf-8")
    return folder


def tank_run(tank, created="2026-12-01T08:00:00"):
    return {"created": created, "tank_id": tank["id"], "tank_name": tank["name"], "app_version": __version__}


# ---- the tank list ----------------------------------------------------------

def test_tanks_are_added_checked_edited_and_removed(browser):
    assert browser.get_json("/api/tanks") == (200, {"tanks": [], "warning": None})
    one = add_tank(browser, "Tanque 1", 18, 9)
    caldo = add_tank(browser, "Caldo", "9,5", "12")
    assert one["id"] == "tanque-1" and caldo["diameter_m"] == 9.5
    assert (caldo["diameter_text"], caldo["size_text"]) == ("9,5", "Ø 9,5 m × 12 m")
    code, listed = browser.get_json("/api/tanks")
    assert [t["name"] for t in listed["tanks"]] == ["Caldo", "Tanque 1"]

    # what the page asks while the person types
    found = browser.get_json("/api/tanks/check?name=TANQUE%2001&diameter=&height=")[1]
    assert found["name"]["id"] == "tanque-1" and found["size"] == []
    found = browser.get_json("/api/tanks/check?name=Novo&diameter=18&height=9")[1]
    assert found["name"] is None and [t["id"] for t in found["size"]] == ["tanque-1"]
    found = browser.get_json("/api/tanks/check?name=Tanque%201&diameter=18&height=9&ignore=tanque-1")[1]
    assert found == {"name": None, "size": []}
    assert browser.get_json("/api/tanks/check")[1] == {"name": None, "size": []}

    code, reply = browser.post("/api/tanks/tanque-1", {"name": "Tanque 1", "diameter": "18,5", "height": 9})
    assert code == 200 and (reply["tank"]["id"], reply["tank"]["diameter_m"]) == ("tanque-1", 18.5)

    code, reply = browser.post("/api/tanks/caldo/delete")
    assert code == 200 and reply["tank"]["name"] == "Caldo"
    assert [t["id"] for t in browser.get_json("/api/tanks")[1]["tanks"]] == ["tanque-1"]
    assert browser.post("/api/tanks/caldo/delete")[0] == 404
    assert browser.post("/api/tanks/caldo", {"name": "Caldo", "diameter": 9, "height": 12})[0] == 404
    assert browser.post("/api/tanks/Not_An_Id")[0] == 404

    code, reply = browser.post("/api/tanks", {"name": "  ", "diameter": 18, "height": 9})
    assert code == 400 and reply["ok"] is False and reply["message"] == "Digite o nome do tanque."
    code, reply = browser.post("/api/tanks", {"name": "Novo", "diameter": "abc", "height": 9})
    assert code == 400 and "diâmetro" in reply["message"]
    assert json.loads(browser.tanks_file.read_text(encoding="utf-8"))["tanks"][0]["name"] == "Tanque 1"


@pytest.mark.parametrize("name", ["TANQUE 01", "tq-1", "Tanque-1", "tanque 1"])
def test_a_name_already_saved_is_refused(browser, name):
    first = add_tank(browser, "Tanque 1", 18, 9)
    for force in (False, True):  # no answer lets a second tank of this name in
        code, reply = browser.post("/api/tanks", {"name": name, "diameter": 30, "height": 12, "force": force})
        assert code == 409
        assert (reply["ok"], reply["conflict"], reply["tank"]["id"]) == (False, "name", first["id"])
        assert reply["message"]
    assert len(browser.get_json("/api/tanks")[1]["tanks"]) == 1


def test_tank_10_is_another_tank(browser):
    add_tank(browser, "Tanque 1", 18, 9)
    assert browser.post("/api/tanks", {"name": "Tanque 10", "diameter": 30, "height": 12})[0] == 200
    assert browser.get_json("/api/tanks/check?name=tanque%2010")[1]["name"]["name"] == "Tanque 10"


def test_a_size_already_saved_asks_first(browser):
    first = add_tank(browser, "Tanque 1", 18, 9)
    code, reply = browser.post("/api/tanks", {"name": "Tanque 2", "diameter": "18,0", "height": 9})
    assert code == 409 and (reply["conflict"], reply["tank"]["id"]) == ("size", first["id"])
    assert [t["id"] for t in reply["tanks"]] == [first["id"]] and reply["message"]
    code, reply = browser.post("/api/tanks", {"name": "Tanque 2", "diameter": 18, "height": 9, "force": True})
    assert code == 200 and reply["tank"]["name"] == "Tanque 2"
    code, reply = browser.post("/api/tanks", {"name": "Tanque 3", "diameter": 18, "height": 9})
    assert code == 409 and [t["name"] for t in reply["tanks"]] == ["Tanque 1", "Tanque 2"]


def test_an_edit_into_a_duplicate_is_refused(browser):
    a = add_tank(browser, "Tanque 1", 18, 9)
    b = add_tank(browser, "Tanque 2", 20, 10)
    code, reply = browser.post(f"/api/tanks/{b['id']}", {"name": "TQ 01", "diameter": 20, "height": 10})
    assert code == 409 and (reply["conflict"], reply["tank"]["id"]) == ("name", a["id"])
    code, reply = browser.post(f"/api/tanks/{b['id']}", {"name": "Tanque 2", "diameter": 18, "height": 9})
    assert code == 409 and (reply["conflict"], reply["tank"]["id"]) == ("size", a["id"])
    assert browser.post(f"/api/tanks/{b['id']}", {"name": "Tanque 2", "diameter": 20, "height": 10})[0] == 200
    assert browser.post(f"/api/tanks/{b['id']}", {"name": "Tanque 2", "diameter": 18, "height": 9, "force": True})[0] == 200
    tanks = browser.get_json("/api/tanks")[1]["tanks"]
    assert [(t["id"], t["name"], t["diameter_m"]) for t in tanks] == [(a["id"], "Tanque 1", 18), (b["id"], "Tanque 2", 18)]


def test_a_damaged_tank_list_is_reported(browser, tmp_path):
    browser.tanks_file.write_text("{ isto não é JSON", encoding="utf-8")
    code, reply = browser.get_json("/api/tanks")
    assert code == 200 and reply["tanks"] == [] and reply["warning"]
    assert len(list(tmp_path.glob("tanques.corrompido-*.json"))) == 1
    assert browser.get_json("/api/tanks")[1]["warning"] is None
    add_tank(browser, "Tanque 1", 18, 9)


def test_other_websites_cannot_change_the_tanks(browser):
    body = {"name": "Tanque 1", "diameter": 18, "height": 9}
    assert browser.post("/api/tanks", body, headers={"Origin": "http://exemplo.com"})[0] == 403
    assert browser.get_json("/api/tanks")[1]["tanks"] == []
    assert browser.post("/api/tanks", body, headers={"Origin": browser.url})[0] == 200


def test_the_home_page_starts_with_the_tank(browser):
    page = browser.page("/")
    assert page.index("1. Tanque") < page.index("Solte as fotos aqui")
    assert 'id="tank"' in page and "Adicionar tanque" in page and "Ainda não há tanques salvos" in page
    assert 'href="/historico"' in page


# ---- analysing a chosen tank ------------------------------------------------

def test_an_analysis_records_the_chosen_tank(browser, tmp_path):
    tank = add_tank(browser, "Tanque 3", "20", "10")
    photo = save_photo(tmp_path / "tank.png", sediment=0.25)
    code, reply = browser.post("/api/start", {"tank_id": tank["id"], "fill_height": "", "photos": [upload(photo)]})
    assert (code, reply["next"]) == (200, "/result")
    [run] = storage.list_runs(browser.results)
    data = json.loads((run.path / storage.RESULTS_FILE).read_text(encoding="utf-8"))
    assert {k: data["run"][k] for k in ("tank_id", "tank_name", "app_version")} == {
        "tank_id": tank["id"], "tank_name": "Tanque 3", "app_version": __version__}
    assert (data["tank"]["diameter_m"], data["tank"]["shell_height_m"]) == (20, 10)
    assert (run.path / storage.PHOTOS_DIR / "01_tank.png").is_file()

    page = browser.page("/result")
    assert "Tanque 3" in page and "Sedimento 2" in page and 'href="/historico"' in page
    assert f'src="/runs/{run.id}/{storage.REPORT_FILE}"' in page
    assert browser.get(f"/runs/{run.id}/{storage.REPORT_FILE}")[0] == 200

    # scripts written for older versions send the size instead: the run has no tank
    code, reply = browser.post("/api/start", {"diameter": 20, "height": 10, "photos": [upload(photo)]})
    assert code == 200
    newest, older = storage.list_runs(browser.results)
    assert older.id == run.id and newest.id != run.id
    assert (newest.tank_id, newest.tank_name) == (None, None)
    history = browser.page("/historico")
    assert history.index(f"/historico/{newest.id}") < history.index(f"/historico/{run.id}")
    assert "Sem nome" in history and "Tanque 3" in history


def test_analysing_needs_a_known_tank(browser, tmp_path):
    photo = save_photo(tmp_path / "tank.png", sediment=0.25)
    code, text = browser.post("/api/start", {"tank_id": "nao-existe", "photos": [upload(photo)]})
    assert code == 400 and "não está mais na lista" in text
    code, text = browser.post("/api/start", {"fill_height": "", "photos": [upload(photo)]})
    assert code == 400 and "Escolha o tanque" in text
    tank = add_tank(browser, "Tanque 1", 20, 10)
    code, text = browser.post("/api/start", {"tank_id": tank["id"], "fill_height": "10,5", "photos": [upload(photo)]})
    assert code == 400 and "nível do líquido" in text
    notes = tmp_path / "notes.txt"
    notes.write_text("not a picture")
    code, text = browser.post("/api/start", {"tank_id": tank["id"], "photos": [upload(notes)]})
    assert code == 400 and "notes.txt não é uma imagem" in text
    assert not browser.results.exists() or not any(browser.results.iterdir())  # a refused analysis leaves no folder
    assert browser.get("/result")[1] == "/"


# ---- past analyses ------------------------------------------------------------

def test_history_lists_runs_newest_first(browser):
    results = browser.results
    tank = add_tank(browser, "Tanque 1", 18, 9)
    fake_run(results, RID, sediment=21.5, fill_height=None, fill_pct=None)  # moved from results/: no level known
    fake_run(results, "2026-11-20_101010", sediment=27.3, old_names=True, fill_pct=None)  # still under the old names
    fake_run(results, "2026-12-01_080000", sediment=30.0, report=True, run=tank_run(tank))
    (results / "2026-12-02_090000").mkdir()  # an analysis that never finished
    (results / "notas").mkdir()
    page = browser.page("/historico")
    order = [page.index(f'href="/historico/{rid}"') for rid in ("2026-12-01_080000", "2026-11-20_101010", RID)]
    assert order == sorted(order)
    assert "2026-12-02_090000" not in page and "notas" not in page
    assert "01/12/2026 08:00" in page and "13/11/2026 15:56" in page
    assert "Tanque 1" in page and "Sem nome" in page and "Ø 18 m × 9 m" in page
    assert "21,5%" in page and "78,5%" in page and "—" in page
    assert 'value="id:tanque-1"' in page and "Todos os tanques" in page


def test_history_without_analyses(browser):
    code, _, body = browser.get("/historico")
    assert code == 200 and "Nenhuma análise salva ainda" in body.decode()


def test_a_past_run_without_its_report(browser):
    fake_run(browser.results, RID, sediment=21.5)
    page = browser.page(f"/historico/{RID}")
    assert "<iframe" not in page and "não foi guardado" in page
    assert "Sedimento 21,5%" in page and "Voltar à lista" in page and "Baixar o modelo 3D" not in page
    assert f'src="/runs/{RID}/linhas_1_01_vista.png"' in page
    assert f'href="/runs/{RID}/fotos/01_vista.png"' in page and "-25°" in page
    for path in (f"/runs/{RID}/linhas_1_01_vista.png", f"/runs/{RID}/fotos/01_vista.png"):
        code, _, data = browser.get(path)
        assert code == 200 and data[:4] == b"\x89PNG", path


def test_a_past_run_with_its_report_and_model(browser):
    tank = add_tank(browser, "Tanque 1", 18, 9)
    folder = fake_run(browser.results, RID, report=True, run=tank_run(tank))
    (folder / storage.MODEL_FILE).write_text("mtllib modelo_tanque.mtl\n", encoding="utf-8")
    page = browser.page(f"/historico/{RID}")
    assert f'<iframe src="/runs/{RID}/{storage.REPORT_FILE}"' in page and "Abrir o relatório em outra aba" in page
    assert f'href="/runs/{RID}/{storage.MODEL_FILE}" download' in page and "Tanque 1" in page
    assert "01/12/2026 08:00" in page and str(folder.resolve()) in page
    assert b"relat" in browser.get(f"/runs/{RID}/{storage.REPORT_FILE}")[2]
    assert browser.get(f"/runs/{RID}/{storage.MODEL_FILE}")[0] == 200


@pytest.mark.parametrize("path", ["/historico/2099-01-01_000000", "/historico/nao-existe", "/historico/..%2F..%2Ftanques.json"])
def test_unknown_runs_get_a_page_in_portuguese(browser, path):
    code, _, body = browser.get(path)
    assert code == 404 and "Página não encontrada" in body.decode() and 'href="/historico"' in body.decode()


def test_run_files_stay_inside_the_run_folder(browser, tmp_path):
    fake_run(browser.results, RID)
    for folder in (tmp_path, browser.results):
        (folder / "segredo.txt").write_text("segredo")
    (browser.results / RID / ".oculto").write_text("segredo")
    for path in (f"/runs/{RID}/../segredo.txt", f"/runs/{RID}/../../segredo.txt", f"/runs/{RID}/%2e%2e/segredo.txt",
                 f"/runs/{RID}/%2e%2e%2f%2e%2e%2fsegredo.txt", f"/runs/{RID}/..%5c..%5csegredo.txt",
                 f"/runs/{RID}/fotos/../../segredo.txt", f"/runs/{RID}/fotos/..%2f..%2fsegredo.txt",
                 f"/runs/{RID}/.oculto", f"/runs/{RID}", f"/runs/{RID}/", f"/runs/{RID}/fotos",
                 "/runs/bad-id/segredo.txt", "/runs/%2e%2e/segredo.txt", "/runs//segredo.txt",
                 f"/runs/{RID}/C:%5csegredo.txt", "/files/..%2Fsegredo.txt", "/segredo.txt"):
        code, body = browser.raw_get(path)
        assert code == 404, path
        assert b"segredo" not in body, path


def test_tank_names_are_escaped_in_pages(browser):
    evil = '<script>alert("x")</script> & "aspas"'
    tank = add_tank(browser, evil, 18, 9)
    fake_run(browser.results, RID, run=tank_run(tank))
    for path in ("/", "/historico", f"/historico/{RID}"):
        assert "<script>alert" not in browser.page(path), path
    escaped = "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt; &amp; &quot;aspas&quot;"
    assert escaped in browser.page("/historico") and escaped in browser.page(f"/historico/{RID}")
    assert browser.get_json("/api/tanks")[1]["tanks"][0]["name"] == evil  # the page sets it as text


def test_show_the_files_of_a_past_run(browser, monkeypatch):
    folder = fake_run(browser.results, RID)
    opened = []
    monkeypatch.setattr(os, "startfile", opened.append, raising=False)
    assert browser.post("/api/open-folder", {"run": RID}) == (200, {"ok": True})
    assert browser.post("/api/open-folder", {"run": "2099-01-01_000000"}) == (200, {"ok": False})
    assert browser.post("/api/open-folder", {"run": "../.."}) == (200, {"ok": False})
    assert browser.post("/api/open-folder", {}) == (200, {"ok": False})  # nothing analysed in this session
    assert opened == [str(folder.resolve())]


def test_every_page_has_the_navigation(browser):
    fake_run(browser.results, RID)
    for path in ("/", "/historico", f"/historico/{RID}", "/nada"):
        page = browser.page(path)
        assert 'href="/"' in page and 'href="/historico"' in page and "Análises anteriores" in page, path
    assert browser.get("/nada")[0] == 404


# ---- regressions found in review ------------------------------------------------

def _break_tank_list(browser):
    browser.tanks_file.write_text('{"version": 1, "tanks": [{"id": "tanque-1", "name": "Tanque 1"', encoding="utf-8")


def test_a_damaged_list_found_by_analisar_is_still_reported(browser, tmp_path):
    """Whichever request reads a damaged tanques.json first, the tank list on the page says so once."""
    photo = save_photo(tmp_path / "tank.png", sediment=0.25)
    _break_tank_list(browser)
    code, text = browser.post("/api/start", {"tank_id": "tanque-1", "photos": [upload(photo)]})
    assert code == 400 and "tanques.corrompido-" in text
    reply = browser.get_json("/api/tanks")[1]
    assert reply["tanks"] == [] and "tanques.corrompido-" in reply["warning"]
    assert browser.get_json("/api/tanks")[1]["warning"] is None  # shown once

    for first in ("/api/tanks/check?name=Tanque%201&diameter=18&height=9", "/historico"):
        _break_tank_list(browser)
        assert browser.get(first)[0] == 200
        assert "tanques.corrompido-" in browser.get_json("/api/tanks")[1]["warning"], first
    assert len(list(tmp_path.glob("tanques.corrompido-*.json"))) == 3


def _request(browser, method, path, host, origin=None, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", browser.port, timeout=10)
    headers = {"Host": host, "Content-Type": "application/json"}
    if origin:
        headers["Origin"] = origin
    try:
        conn.request(method, path, body=None if body is None else json.dumps(body), headers=headers)
        res = conn.getresponse()
        return res.status, res.read()
    finally:
        conn.close()


def test_a_rebound_host_name_is_refused(browser):
    """A website whose name points at 127.0.0.1 sends its own name as Host and Origin."""
    tank = add_tank(browser, "Tanque 1", 18, 9)
    fake_run(browser.results, RID)
    rebound = f"rebound.example.test:{browser.port}"
    body = {"name": "Plantado", "diameter": 20, "height": 10}
    assert _request(browser, "POST", "/api/tanks", rebound, "http://" + rebound, body)[0] == 403
    assert _request(browser, "POST", f"/api/tanks/{tank['id']}/delete", rebound, "http://" + rebound, {})[0] == 403
    for path in ("/api/tanks", "/historico", f"/runs/{RID}/fotos/01_vista.png", "/"):
        assert _request(browser, "GET", path, rebound)[0] == 403, path
    assert [t["name"] for t in browser.get_json("/api/tanks")[1]["tanks"]] == ["Tanque 1"]
    # the app's own names still work
    for host in (f"127.0.0.1:{browser.port}", f"localhost:{browser.port}"):
        assert _request(browser, "GET", "/api/tanks", host)[0] == 200
        assert _request(browser, "GET", f"/runs/{RID}/fotos/01_vista.png", host)[0] == 200
    local = f"localhost:{browser.port}"
    assert _request(browser, "POST", "/api/tanks", local, "http://" + local, body)[0] == 200
    assert _request(browser, "POST", "/api/tanks", local, "http://evil.example", body)[0] == 403


def test_twin_tanks_are_renamed_without_the_size_question(browser):
    a = add_tank(browser, "Tanque 1", 30, 12)
    b = add_tank(browser, "Tanque 2", 30, 12, force=True)
    assert browser.get_json(f"/api/tanks/check?name=Tanque%203&diameter=30&height=12&ignore={b['id']}")[1] == {
        "name": None, "size": []}
    assert browser.post(f"/api/tanks/{a['id']}", {"name": "Tanque 1", "diameter": 30, "height": 12})[0] == 200
    code, reply = browser.post(f"/api/tanks/{b['id']}", {"name": "Tanque 3", "diameter": "30", "height": "12"})
    assert code == 200 and reply["tank"]["name"] == "Tanque 3"
    # a new size that clashes is still asked about
    c = add_tank(browser, "Tanque 4", 20, 10)
    code, reply = browser.post(f"/api/tanks/{c['id']}", {"name": "Tanque 4", "diameter": 30, "height": 12})
    assert code == 409 and reply["conflict"] == "size"


def test_a_renamed_tank_shows_its_current_name_and_the_old_one(browser):
    tank = add_tank(browser, "Tanque 1", 18, 9)
    fake_run(browser.results, RID, run=tank_run(tank))
    assert browser.post(f"/api/tanks/{tank['id']}", {"name": "Tanque Norte", "diameter": 18, "height": 9})[0] == 200
    history = browser.page("/historico")
    assert '<option value="id:' + tank["id"] + '">Tanque Norte</option>' in history
    row = history[history.index(f'href="/historico/{RID}"'):]
    row = row[:row.index("</tr>")]
    assert "Tanque Norte" in row and "antes chamado Tanque 1" in row
    detail = browser.page(f"/historico/{RID}")
    assert "Tanque Norte" in detail and "antes chamado Tanque 1" in detail
    # a removed tank keeps the name the analysis recorded
    assert browser.post(f"/api/tanks/{tank['id']}/delete")[0] == 200
    history = browser.page("/historico")
    assert "Tanque 1" in history and "Tanque Norte" not in history and "antes chamado" not in history


def test_an_analysis_left_half_way_leaves_no_folder(browser, tmp_path):
    tank = add_tank(browser, "Tanque 1", 20, 10)
    photo = save_photo(tmp_path / "tank.png", sediment=0.25)
    body = {"tank_id": tank["id"], "photos": [upload(photo)]}
    assert browser.post("/api/start", dict(body, mark_always=True)) == (200, {"ok": True, "next": "/mark"})
    assert not browser.results.exists() or not any(browser.results.iterdir())  # nothing saved before an answer
    staged = browser.app.staging
    assert staged is not None and staged.is_dir()
    assert browser.post("/api/start", body) == (200, {"ok": True, "next": "/result"})  # "Nova análise", then again
    assert not staged.exists()
    folders = list(browser.results.iterdir())
    assert [r.id for r in storage.list_runs(browser.results)] == [f.name for f in folders]
    assert (folders[0] / storage.PHOTOS_DIR / "01_tank.png").is_file()
    browser.app.close()
    assert browser.app.staging is None


def test_a_connection_reset_prints_nothing(browser, capfd):
    import socket
    import struct
    import time

    s = socket.create_connection(("127.0.0.1", browser.port))
    s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))  # close with a reset
    time.sleep(0.1)
    s.close()
    time.sleep(0.5)
    assert browser.get_json("/api/tanks")[0] == 200
    out, err = capfd.readouterr()
    assert "Traceback" not in out + err and "ConnectionResetError" not in out + err


def test_the_server_reports_other_errors_in_one_portuguese_line(browser, capsys):
    try:
        raise ValueError("pedido estranho")
    except ValueError:
        browser.server.handle_error(None, ("127.0.0.1", 1))
    err = capsys.readouterr().err
    assert err.strip() == "aviso: um pedido do navegador falhou (ValueError: pedido estranho)"


def test_use_tank_reloads_the_list_for_a_tank_added_elsewhere(browser):
    """'Usar <nome>' for a tank another window added: the page reads the list again before choosing it."""
    page = browser.page("/")
    body = page[page.index("function useTank(id)"):]
    body = body[:body.index("\n}\n")]
    assert "if (!tanks.some(t => t.id === id)) return loadTanks(id);" in body
    assert body.index("loadTanks(id)") < body.index("tankSelect.value = id")
