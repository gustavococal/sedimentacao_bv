"""Where the app keeps its data: the list of tanks and one folder per analysis.

Everything lives in the app folder, whatever the working folder is:

    tanques.json                  the saved tanks with their sizes
    resultados/<data_hora>/       one analysis: resultados.json, relatorio.html,
                                  modelo_tanque.*, linhas_*.png and fotos/

Older versions wrote English file names into results/<run>/ or tank_report/.
migrate_legacy() moves those runs into resultados/ and renames their files.
Nothing here imports OpenCV or NumPy, so the command line can call it cheaply
at start.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
import threading
import time
import unicodedata
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from .text import fmt_g

APP_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIRNAME = "resultados"
TANKS_FILENAME = "tanques.json"

# File names inside a run folder, as the person sees them
REPORT_FILE = "relatorio.html"
RESULTS_FILE = "resultados.json"
MODEL_FILE = "modelo_tanque.obj"
MODEL_MTL = "modelo_tanque.mtl"
MODEL_PAGE = "modelo_tanque.html"
OVERLAY_PREFIX = "linhas_"
PHOTOS_DIR = "fotos"

# The same files as versions before 0.4 named them
LEGACY_RESULTS_FILE = "results.json"
LEGACY_RENAMES = {  # old name -> current name, for plain files and the photos folder
    LEGACY_RESULTS_FILE: RESULTS_FILE,
    "report.html": REPORT_FILE,
    "tank_model.html": MODEL_PAGE,
    "photos": PHOTOS_DIR,
}
LEGACY_MODEL_FILE, LEGACY_MODEL_MTL, LEGACY_OVERLAY_PREFIX = "tank_model.obj", "tank_model.mtl", "overlay_"
LEGACY_CONTAINERS = ("results",)  # folders that hold one folder per run
LEGACY_SINGLE_RUNS = ("tank_report", "relatorio_tanque", "output")  # folders that are one run
# The command line's default folder in versions 0.4 and 0.5, which already used the current file names.
# Every other old folder moves only with the English results.json, so a folder a person chose with --out,
# holding resultados.json, stays where it is.
CURRENT_NAMES_DEFAULT_RUN = "relatorio_tanque"

RUN_ID_RE = r"^\d{4}-\d{2}-\d{2}_\d{6}(_\d+)?$"
_RUN_ID = re.compile(RUN_ID_RE)
_RUN_STAMP = "%Y-%m-%d_%H%M%S"
_STAMP_LEN = 17  # characters of a run id before any _2 suffix


def data_dir() -> Path:
    """The folder that holds tanques.json and resultados/.

    TANK_SEDIMENT_DATA wins (tests use it). Otherwise the app folder of a
    clone, so a shortcut started from another working folder still finds the
    data. An installed package without the source tree falls back to the
    working folder.
    """
    env = os.environ.get("TANK_SEDIMENT_DATA")
    if env:
        return Path(env)
    if (APP_DIR / "pyproject.toml").exists():
        return APP_DIR
    return Path.cwd()


def data_dir_is_working_folder() -> bool:
    """True when data_dir() fell back to the working folder: an installed package without TANK_SEDIMENT_DATA.

    That folder can be any folder the person started the app from, so the
    move of older results must leave it alone.
    """
    return not os.environ.get("TANK_SEDIMENT_DATA") and not (APP_DIR / "pyproject.toml").exists()


def results_dir(root: str | Path | None = None) -> Path:
    return Path(data_dir() if root is None else root) / RESULTS_DIRNAME


def tanks_path(root: str | Path | None = None) -> Path:
    return Path(data_dir() if root is None else root) / TANKS_FILENAME


def now_iso() -> str:
    """Local time as YYYY-MM-DDTHH:MM:SS."""
    return datetime.now().isoformat(timespec="seconds")


def fmt_datetime(value: datetime | str | None) -> str:
    """dd/mm/aaaa hh:mm for a datetime or an ISO text. Empty text if it cannot be read."""
    if isinstance(value, str):
        value = _parse_iso(value)
    if not isinstance(value, datetime):
        return ""
    return value.strftime("%d/%m/%Y %H:%M")


# ---- tanks -----------------------------------------------------------------

MAX_NAME = 80
MAX_DIAMETER_M, MAX_HEIGHT_M = 200.0, 100.0
SIZE_TOLERANCE_M = 0.01
_GENERIC_WORDS = {"tanque", "tq", "tk", "tank"}
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,79}$")


@dataclass
class Tank:
    id: str
    name: str
    diameter_m: float
    height_m: float
    created: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Tank":
        """A tank read from the file. Raises ValueError, KeyError or TypeError on a bad entry."""
        if not isinstance(data, dict):
            raise TypeError("a tank entry must be an object")
        name = _clean_name(data["name"])
        created = data.get("created")
        return cls(
            id=str(data.get("id") or ""),
            name=name,
            diameter_m=_number(data["diameter_m"], "O diâmetro", MAX_DIAMETER_M),
            height_m=_number(data["height_m"], "A altura do costado", MAX_HEIGHT_M),
            created=created if isinstance(created, str) else "",
        )


def normalize_name(name: str) -> str:
    """The part of a tank name that tells tanks apart.

    Accents, case, punctuation, leading zeros and the generic words tanque, tq,
    tk and tank do not count: "Tanque 01", "TQ-1" and "tanque 1" are one tank.
    Letters and digits form separate runs, so "1A" is "1 a" and differs from "1".
    """
    text = unicodedata.normalize("NFKD", str(name))
    text = "".join(c for c in text if not unicodedata.combining(c)).casefold()
    runs = [(r.lstrip("0") or "0") if r.isdigit() else r for r in re.findall(r"\d+|[^\W\d_]+", text)]
    kept = [r for r in runs if r not in _GENERIC_WORDS]
    return " ".join(kept or runs)


def same_size(a_d: float, a_h: float, b_d: float, b_h: float) -> bool:
    """Diameters and heights within 1 cm of each other."""
    tol = SIZE_TOLERANCE_M + 1e-9  # 18.01 - 18.0 is 0.0100000000000016 in floating point
    return abs(float(a_d) - float(b_d)) <= tol and abs(float(a_h) - float(b_h)) <= tol


class TankExists(ValueError):
    """A tank with this name, or with this size, is already saved.

    conflict is "name" or "size"; tank is the saved tank. Pages decide what to
    show from conflict, never from the message.
    """

    def __init__(self, conflict: str, tank: Tank, message: str | None = None) -> None:
        if message is None:
            if conflict == "name":
                message = f'Já existe um tanque com este nome: "{tank.name}".'
            else:
                message = (f'O tanque "{tank.name}" já tem estas medidas '
                           f"(Ø {fmt_g(tank.diameter_m)} m × {fmt_g(tank.height_m)} m). É o mesmo tanque?")
        super().__init__(message)
        self.conflict = conflict
        self.tank = tank
        self.message = message


class TankNotFound(ValueError):
    """No saved tank has this id."""

    def __init__(self, tank_id: str) -> None:
        super().__init__("Este tanque não está mais na lista. Recarregue a página.")
        self.tank_id = tank_id


def _clean_name(name) -> str:
    text = " ".join(str("" if name is None else name).split())
    if not text:
        raise ValueError("Digite o nome do tanque.")
    if len(text) > MAX_NAME:
        raise ValueError(f"O nome do tanque pode ter no máximo {MAX_NAME} caracteres.")
    return text


def _number(value, label: str, upper: float) -> float:
    """A size in metres from a number or a text such as "9,5"."""
    hint = f"{label} precisa ser um número em metros, por exemplo 18 ou 9,5."
    if isinstance(value, bool) or value is None:
        raise ValueError(hint)
    if isinstance(value, str):
        value = value.strip().replace(",", ".")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(hint) from None
    if not math.isfinite(number) or not 0 < number <= upper:
        raise ValueError(f"{label} precisa ser maior que 0 e no máximo {fmt_g(upper)} m.")
    return number


def _number_or_none(value, upper: float) -> float | None:
    try:
        return _number(value, "", upper)
    except ValueError:
        return None


def _slug(name: str) -> str:
    text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-")[:60].strip("-") or "tanque"


def _unique_id(name: str, taken: set[str]) -> str:
    base = _slug(name)
    tank_id, n = base, 2
    while tank_id in taken:
        tank_id, n = f"{base}-{n}", n + 1
    return tank_id


_FILE_LOCKS: dict[str, threading.RLock] = {}
_FILE_LOCKS_GUARD = threading.Lock()


def _lock_for(path: Path) -> threading.RLock:
    """One lock per file, shared by every registry on it in this process."""
    key = os.path.normcase(os.path.abspath(path))
    with _FILE_LOCKS_GUARD:
        return _FILE_LOCKS.setdefault(key, threading.RLock())


def _replace(src: str | Path, dst: str | Path, attempts: int = 5) -> None:
    """os.replace, tried again for a moment when Windows reports the target as in use."""
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:  # a reader or a virus scanner holds the file for a moment
            if attempt == attempts - 1:
                raise
            time.sleep(0.05 * (attempt + 1))


def _natural_key(tank: Tank) -> tuple:
    text = unicodedata.normalize("NFKD", tank.name)
    text = "".join(c for c in text if not unicodedata.combining(c)).casefold()
    parts = re.split(r"(\d+)", text)  # text, digits, text, ...: types line up between names
    return ([int(p) if i % 2 else p for i, p in enumerate(parts)], tank.name, tank.id)


class TankRegistry:
    """The saved tanks, kept in one JSON file.

    Every call reads the file again, so the browser app and the command line
    see each other's changes. A file that cannot be read is renamed to
    tanques.corrompido-<data>.json and the list starts empty; warning then
    says so.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.warning: str | None = None
        self._lock = _lock_for(self.path)

    # ---- reading ------------------------------------------------------------

    def list(self) -> list[Tank]:
        with self._lock:
            return sorted(self._read(), key=_natural_key)

    def get(self, id: str) -> Tank | None:
        return next((t for t in self.list() if t.id == id), None)

    def find(self, name: str) -> Tank | None:
        """The saved tank whose name means the same as this one, see normalize_name."""
        key = normalize_name(name)
        if not key:
            return None
        return next((t for t in self.list() if normalize_name(t.name) == key), None)

    def check(self, name: str, diameter, height, ignore_id: str | None = None) -> dict:
        """Saved tanks that clash with a tank being typed: {"name": Tank | None, "size": [Tank, ...]}.

        Half-typed values are fine here: an empty name or size just finds nothing.
        ignore_id is the tank being edited. If it already has this size, the
        person accepted that size before, so no size clash is reported.
        """
        everything = self.list()
        own = next((t for t in everything if t.id == ignore_id), None) if ignore_id else None
        tanks = [t for t in everything if t.id != ignore_id]
        key = normalize_name(name or "")
        by_name = next((t for t in tanks if key and normalize_name(t.name) == key), None)
        d, h = _number_or_none(diameter, MAX_DIAMETER_M), _number_or_none(height, MAX_HEIGHT_M)
        if d is None or h is None or (own is not None and same_size(own.diameter_m, own.height_m, d, h)):
            by_size = []
        else:
            by_size = [t for t in tanks if same_size(t.diameter_m, t.height_m, d, h)]
        return {"name": by_name, "size": by_size}

    # ---- changing -----------------------------------------------------------

    def add(self, name: str, diameter, height, force: bool = False) -> Tank:
        """Save a new tank. Raises ValueError for bad input and TankExists for a duplicate.

        A tank with the same name is always refused. A tank with the same size
        is refused unless force is true: two tanks of one model can share a size.
        """
        name, diameter, height = self._validate(name, diameter, height)
        with self._lock:
            tanks = self._read(for_write=True)
            self._refuse_duplicates(tanks, name, diameter, height, force, ignore_id=None)
            tank = Tank(_unique_id(name, {t.id for t in tanks}), name, diameter, height, now_iso())
            self._write(tanks + [tank])
            return tank

    def update(self, id: str, name: str, diameter, height, force: bool = False) -> Tank:
        """Change a saved tank's name or size. Same rules as add, ignoring the tank itself. The id stays.

        A size the tank already has is not asked about again: two tanks of one
        model, saved with "Adicionar mesmo assim", can each be renamed freely.
        Raises TankNotFound (a ValueError) for an unknown id.
        """
        name, diameter, height = self._validate(name, diameter, height)
        with self._lock:
            tanks = self._read(for_write=True)
            index = next((i for i, t in enumerate(tanks) if t.id == id), None)
            if index is None:
                raise TankNotFound(id)
            old = tanks[index]
            keeps_size = same_size(old.diameter_m, old.height_m, diameter, height)
            self._refuse_duplicates(tanks, name, diameter, height, force or keeps_size, ignore_id=id)
            tanks[index] = Tank(old.id, name, diameter, height, old.created)
            self._write(tanks)
            return tanks[index]

    def remove(self, id: str) -> Tank | None:
        """Delete a saved tank. Returns it, or None if no tank had this id."""
        with self._lock:
            tanks = self._read(for_write=True)
            gone = next((t for t in tanks if t.id == id), None)
            if gone is not None:
                self._write([t for t in tanks if t.id != id])
            return gone

    # ---- internals ----------------------------------------------------------

    @staticmethod
    def _validate(name, diameter, height) -> tuple[str, float, float]:
        name = _clean_name(name)
        if not normalize_name(name):  # "---" or "#": nothing to tell it apart from other tanks, or to find it by
            raise ValueError("O nome do tanque precisa ter pelo menos uma letra ou um número.")
        return (name, _number(diameter, "O diâmetro", MAX_DIAMETER_M),
                _number(height, "A altura do costado", MAX_HEIGHT_M))

    @staticmethod
    def _refuse_duplicates(tanks: list[Tank], name: str, diameter: float, height: float, force: bool,
                           ignore_id: str | None) -> None:
        others = sorted((t for t in tanks if t.id != ignore_id), key=_natural_key)
        key = normalize_name(name)
        for t in others:
            if key and normalize_name(t.name) == key:  # an empty key matches nothing, as in find() and check()
                raise TankExists("name", t)
        if not force:
            for t in others:
                if same_size(t.diameter_m, t.height_m, diameter, height):
                    raise TankExists("size", t)

    def _read(self, for_write: bool = False) -> list[Tank]:
        """The tanks in the file. Before a change, a file that cannot be opened stops the change."""
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            return []
        except OSError as err:
            return self._unreadable(err, for_write)
        if not raw.strip():
            return []
        try:
            data = json.loads(raw)
            entries = data["tanks"]
            if not isinstance(entries, list):
                raise TypeError("tanks is not a list")
        except (ValueError, KeyError, TypeError, IndexError, RecursionError):
            return self._set_aside(None, for_write)

        tanks: list[Tank] = []
        bad = 0
        written_ids = {str(e.get("id")) for e in entries if isinstance(e, dict)}
        for entry in entries:
            try:
                tank = Tank.from_dict(entry)
            except (ValueError, KeyError, TypeError):
                bad += 1
                continue
            ids = {t.id for t in tanks}
            if not _ID_RE.fullmatch(tank.id) or tank.id in ids:  # edited by hand: give it a usable id
                tank.id = _unique_id(tank.name, ids | written_ids)
            tanks.append(tank)
        if bad:
            return self._set_aside(tanks, for_write, bad)
        return tanks

    def _unreadable(self, err: OSError, for_write: bool) -> list[Tank]:
        message = f"Não foi possível abrir a lista de tanques em {self.path} ({err.strerror or err})."
        if for_write:
            raise ValueError(message + " Feche outros programas que estejam usando o arquivo e tente de novo.")
        self.warning = message
        return []

    def _set_aside(self, keep: list[Tank] | None, for_write: bool, bad: int = 0) -> list[Tank]:
        """Rename a damaged file so nothing in it is lost, and carry on with what could be read."""
        stamp = time.strftime("%Y%m%d-%H%M%S")
        backup = self.path.with_name(f"{self.path.stem}.corrompido-{stamp}{self.path.suffix}")
        n = 2
        while backup.exists():
            backup = self.path.with_name(f"{self.path.stem}.corrompido-{stamp}-{n}{self.path.suffix}")
            n += 1
        try:
            os.replace(self.path, backup)
        except OSError as err:
            return self._unreadable(err, for_write)
        if keep is None:
            self.warning = (f"A lista de tanques estava danificada e foi guardada como {backup.name}. "
                            "A lista recomeçou vazia.")
            return []
        self.warning = (f"{bad} tanque(s) da lista não puderam ser lidos. O arquivo original foi guardado "
                        f"como {backup.name}.")
        try:
            self._write(keep)
        except OSError:
            pass  # the next change writes the file again
        return keep

    def _write(self, tanks: list[Tank]) -> None:
        """Write the whole list to a temporary file next to the real one, then swap it in."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {"version": 1, "tanks": [t.to_dict() for t in tanks]}
        fd, tmp = tempfile.mkstemp(prefix=f".{self.path.stem}-", suffix=".tmp", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            _replace(tmp, self.path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise


# ---- runs ------------------------------------------------------------------

@dataclass
class RunInfo:
    id: str
    path: Path
    created: datetime
    tank_id: str | None
    tank_name: str | None
    diameter_m: float
    height_m: float
    fill_pct: float | None
    sediment_pct: float
    liquid_pct: float
    sediment_volume_m3: float
    n_photos: int
    has_report: bool
    model_file: str | None


def is_run_id(text) -> bool:
    return isinstance(text, str) and _RUN_ID.fullmatch(text) is not None


def run_metadata(tank: Tank | None = None, created: str | None = None) -> dict:
    """The "run" entry of resultados.json: when the analysis ran and which tank it was."""
    from . import __version__

    return {
        "created": created or now_iso(),
        "tank_id": tank.id if tank else None,
        "tank_name": tank.name if tank else None,
        "app_version": __version__,
    }


def new_run_dir(results_root: str | Path) -> Path:
    """A new, empty folder named after the current time. Two runs in one second get _2, _3 ..."""
    root = Path(results_root)
    root.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime(_RUN_STAMP)
    n = 1
    while True:
        path = root / (stamp if n == 1 else f"{stamp}_{n}")
        try:
            path.mkdir()  # fails if the folder exists, so two callers never share one
            return path
        except FileExistsError:
            n += 1


def run_path(results_root: str | Path, run_id) -> Path | None:
    """The folder of a run, or None for an id that is malformed or not on disk."""
    if not is_run_id(run_id):
        return None
    path = Path(results_root) / run_id
    return path if path.is_dir() else None


def run_file(results_root: str | Path, run_id, relpath) -> Path | None:
    """A file of a run for the browser: a bare file name or fotos/<name>, nothing else."""
    run = run_path(results_root, run_id)
    if run is None or not isinstance(relpath, str) or "\\" in relpath:
        return None
    parts = relpath.split("/")
    if len(parts) == 2 and parts[0] == PHOTOS_DIR:
        name = parts[1]
    elif len(parts) == 1:
        name = parts[0]
    else:
        return None
    # Windows ignores trailing dots and spaces, and a colon opens a hidden stream: one spelling per file
    if not name or name.startswith(".") or name.endswith(".") or ":" in name or "\x00" in name or name != name.strip():
        return None
    try:
        base = run.resolve()
        target = (run / relpath).resolve()
        if not target.is_relative_to(base) or not target.is_file():
            return None
    except (OSError, ValueError):
        return None
    return target


def _parse_iso(text) -> datetime | None:
    if not isinstance(text, str):
        return None
    try:
        dt = datetime.fromisoformat(text.strip())
    except ValueError:
        return None
    return dt.astimezone().replace(tzinfo=None) if dt.tzinfo else dt


def _results_file(folder: Path) -> Path | None:
    for name in (RESULTS_FILE, LEGACY_RESULTS_FILE):
        p = folder / name
        if p.is_file():
            return p
    return None


def _read_run(folder: Path) -> tuple[RunInfo, dict] | None:
    """A run folder as a RunInfo and the parsed results file, or None if it cannot be read."""
    results = _results_file(folder)
    if results is None:
        return None
    try:
        data = json.loads(results.read_bytes())
        tank = data["tank"]
        diameter, height = float(tank["diameter_m"]), float(tank["shell_height_m"])
        sediment, liquid = float(tank["sediment_pct_of_contents"]), float(tank["liquid_pct_of_contents"])
        volume = float(tank["sediment_volume_m3"])
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None

    fill = tank.get("fill_pct_of_shell_height")
    if not isinstance(fill, (int, float)) or isinstance(fill, bool):
        fill_height = tank.get("fill_height_m")  # older runs: the level the analysis used
        fill = round(100 * fill_height / height, 1) if isinstance(fill_height, (int, float)) and height > 0 else None
    run = data.get("run") if isinstance(data.get("run"), dict) else {}
    created = _parse_iso(run.get("created"))
    if created is None:
        try:
            created = datetime.strptime(folder.name[:_STAMP_LEN], _RUN_STAMP)
        except ValueError:
            created = datetime.fromtimestamp(results.stat().st_mtime)
    photos = data.get("photos")
    model = next((n for n in (MODEL_FILE, LEGACY_MODEL_FILE) if (folder / n).is_file()), None)
    text_or_none = lambda v: v if isinstance(v, str) and v else None
    info = RunInfo(
        id=folder.name,
        path=folder,
        created=created,
        tank_id=text_or_none(run.get("tank_id")),
        tank_name=text_or_none(run.get("tank_name")),
        diameter_m=diameter,
        height_m=height,
        fill_pct=None if fill is None else float(fill),
        sediment_pct=sediment,
        liquid_pct=liquid,
        sediment_volume_m3=volume,
        n_photos=len(photos) if isinstance(photos, list) else 0,
        has_report=(folder / REPORT_FILE).is_file(),
        model_file=model,
    )
    return info, data


def list_runs(results_root: str | Path) -> list[RunInfo]:
    """Every saved analysis, newest first. Folders without a readable results file are left out."""
    runs: list[RunInfo] = []
    try:
        folders = [p for p in Path(results_root).iterdir() if is_run_id(p.name) and p.is_dir()]
    except OSError:
        return []
    for folder in folders:
        try:
            read = _read_run(folder)
        except Exception:  # one odd folder must not hide the others
            read = None
        if read is not None:
            runs.append(read[0])
    runs.sort(key=lambda r: (r.created, r.id[:_STAMP_LEN], int(r.id[_STAMP_LEN + 1:] or 1)), reverse=True)
    return runs


def load_run(results_root: str | Path, run_id) -> tuple[RunInfo, dict] | None:
    """One analysis and its results, or None if the id is unknown or the file cannot be read."""
    folder = run_path(results_root, run_id)
    if folder is None:
        return None
    try:
        return _read_run(folder)
    except Exception:
        return None


# ---- results from older versions -------------------------------------------

def _rename(folder: Path, old: str, new: str, lines: list[str]) -> bool:
    src, dst = folder / old, folder / new
    if not (src.exists() or src.is_symlink()) or dst.exists() or dst.is_symlink():
        return False
    try:
        os.rename(src, dst)
        return True
    except OSError as err:
        lines.append(f"não foi possível renomear {src}: {err.strerror or err}")
        return False


def _point_obj_at_new_mtl(obj: Path, lines: list[str]) -> bool:
    """Make a model ask for modelo_tanque.mtl. False, with a line, if the file could not be rewritten."""
    tmp = obj.with_name(obj.name + ".tmp")
    try:
        data = obj.read_bytes()
        fixed = re.sub(rb"(?m)^mtllib[ \t]+" + re.escape(LEGACY_MODEL_MTL.encode()) + rb"[ \t]*(\r?)$",
                       b"mtllib " + MODEL_MTL.encode() + rb"\1", data)
        if fixed != data:
            tmp.write_bytes(fixed)  # also replaces a copy left by a start that was closed half-way
            _replace(tmp, obj)
        return True
    except OSError as err:
        lines.append(f"não foi possível atualizar {obj}: {err.strerror or err}")
        try:
            tmp.unlink()
        except OSError:
            pass
        return False


def rename_legacy_files(folder: str | Path) -> list[str]:
    """Give the files of one run folder their current names. Existing files are never replaced.

    The material file is renamed last, after every model in the folder asks
    for its new name. If a model cannot be rewritten (a file held open),
    tank_model.mtl keeps its name, so the models still find their colours,
    and the next start tries again.
    """
    folder = Path(folder)
    lines: list[str] = []
    try:
        names = {p.name for p in folder.iterdir()}
    except OSError as err:
        return [f"não foi possível ler {folder}: {err.strerror or err}"]
    for old, new in LEGACY_RENAMES.items():
        if old in names:
            _rename(folder, old, new, lines)
    for old in sorted(n for n in names if n.startswith(LEGACY_OVERLAY_PREFIX) and n.lower().endswith(".png")):
        _rename(folder, old, OVERLAY_PREFIX + old[len(LEGACY_OVERLAY_PREFIX):], lines)
    if LEGACY_MODEL_FILE in names:
        _rename(folder, LEGACY_MODEL_FILE, MODEL_FILE, lines)
    old_mtl, new_mtl = folder / LEGACY_MODEL_MTL, folder / MODEL_MTL
    mtl_moves = old_mtl.is_file() and not (new_mtl.exists() or new_mtl.is_symlink())
    mtl_moved = new_mtl.is_file() and not (old_mtl.exists() or old_mtl.is_symlink())
    if mtl_moves or mtl_moved:
        models = [folder / n for n in (MODEL_FILE, LEGACY_MODEL_FILE) if (folder / n).is_file()]
        if all([_point_obj_at_new_mtl(obj, lines) for obj in models]) and mtl_moves:
            _rename(folder, LEGACY_MODEL_MTL, MODEL_MTL, lines)
    return lines


def _asks_for_old_mtl(obj: Path) -> bool:
    """True when a model still names tank_model.mtl. The mtllib line comes first, so the head is enough."""
    try:
        with open(obj, "rb") as f:
            head = f.read(512)
    except OSError:
        return False
    return re.search(rb"(?m)^mtllib[ \t]+" + re.escape(LEGACY_MODEL_MTL.encode()) + rb"[ \t]*\r?$", head) is not None


def _has_legacy_names(folder: Path) -> bool:
    """True when a run folder still holds an old name, or a model that asks for the old material file."""
    try:
        names = {p.name for p in folder.iterdir()}
    except OSError:
        return False
    if names & (set(LEGACY_RENAMES) | {LEGACY_MODEL_FILE, LEGACY_MODEL_MTL}) or any(
            n.startswith(LEGACY_OVERLAY_PREFIX) and n.lower().endswith(".png") for n in names):
        return True
    # tank_model.mtl was renamed but the model could not be rewritten: it would lose its colours for good
    return MODEL_FILE in names and MODEL_MTL in names and _asks_for_old_mtl(folder / MODEL_FILE)


_OLD_RUN_KEYS = ("diameter_m", "shell_height_m", "sediment_pct_of_contents")


def _old_run_file(folder: Path, names: tuple[str, ...] = (LEGACY_RESULTS_FILE,)) -> Path | None:
    """The results file of an analysis saved by an older version, or None.

    names are the results file names to look for: by default only the
    English results.json of versions before 0.4. Only a file that reads as
    this app's results counts: a JSON object whose "tank" holds the tank's
    sizes and the sediment share. results.json and output/ are common names,
    and another program's folder stays where it is. Version 0.6 and later
    write a "run" entry; such a folder was made on purpose with --out and
    stays where it is too.
    """
    for name in names:
        path = folder / name
        try:
            if not path.is_file():
                continue
            data = json.loads(path.read_bytes())
        except (OSError, ValueError, RecursionError):
            continue
        if not isinstance(data, dict) or "run" in data:
            continue
        tank = data.get("tank")
        if isinstance(tank, dict) and all(
                isinstance(tank.get(k), (int, float)) and not isinstance(tank.get(k), bool) for k in _OLD_RUN_KEYS):
            return path
    return None


def _free_run_id(target_root: Path, wanted: str) -> str:
    if not (target_root / wanted).exists():
        return wanted
    base, n = wanted[:_STAMP_LEN], 2
    while (target_root / f"{base}_{n}").exists():
        n += 1
    return f"{base}_{n}"


def _move_run(src: Path, results: Path, target_root: Path, app_root: Path, lines: list[str]) -> None:
    try:
        if is_run_id(src.name):
            wanted = src.name
        else:
            when = results.stat().st_mtime
            wanted = time.strftime(_RUN_STAMP, time.localtime(when))
        target_root.mkdir(parents=True, exist_ok=True)
        run_id = _free_run_id(target_root, wanted)
        dst = target_root / run_id
        os.rename(src, dst)
    except OSError as err:
        lines.append(f"não foi possível mover {_rel(src, app_root)}: {err.strerror or err}")
        return
    lines.append(f"{_rel(src, app_root)} movida para {_rel(dst, app_root)}")
    lines.extend(rename_legacy_files(dst))


def _rel(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def migrate_legacy(app_root: str | Path) -> list[str]:
    """Move runs saved by older versions into resultados/ and give their files current names.

    Sources: results/<run>/ and the single-run folders tank_report/ and
    output/, each only if it holds a results.json written by this app before
    version 0.4, and relatorio_tanque/, the command line's default folder in
    0.4 and 0.5, which may also hold resultados.json without a "run" entry
    (see _old_run_file). Nothing is overwritten,
    a source folder is removed only once it is empty, and a second call finds
    nothing to do. Returns one line in Portuguese per thing done or not done.
    Never raises.
    """
    lines: list[str] = []
    try:
        root = Path(app_root)
        target_root = root / RESULTS_DIRNAME
        for name in LEGACY_CONTAINERS:
            container = root / name
            if not container.is_dir() or container.is_symlink():
                continue
            try:
                children = sorted(p for p in container.iterdir() if p.is_dir() and not p.is_symlink())
            except OSError as err:
                lines.append(f"não foi possível ler {name}: {err.strerror or err}")
                continue
            for child in children:
                results = _old_run_file(child)
                if results is not None:
                    _move_run(child, results, target_root, root, lines)
            results = _old_run_file(container)
            if results is not None:  # someone saved one run straight into results/
                _move_run(container, results, target_root, root, lines)
            elif container.is_dir():
                try:
                    if not any(container.iterdir()):
                        container.rmdir()
                        lines.append(f"pasta vazia {name} removida")
                except OSError as err:
                    lines.append(f"não foi possível remover {name}: {err.strerror or err}")
        for name in LEGACY_SINGLE_RUNS:
            folder = root / name
            names = (LEGACY_RESULTS_FILE, RESULTS_FILE) if name == CURRENT_NAMES_DEFAULT_RUN else (LEGACY_RESULTS_FILE,)
            results = _old_run_file(folder, names) if folder.is_dir() and not folder.is_symlink() else None
            if results is not None:
                _move_run(folder, results, target_root, root, lines)
        # runs already in resultados/ whose renaming was interrupted, for instance by a locked file
        if target_root.is_dir():
            for folder in sorted(p for p in target_root.iterdir() if is_run_id(p.name) and p.is_dir()):
                if _has_legacy_names(folder):
                    lines.extend(rename_legacy_files(folder))
    except Exception as err:  # the app must start whatever happens here
        lines.append(f"erro ao mover resultados antigos: {err}")
    return lines
