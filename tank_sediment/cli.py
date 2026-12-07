"""Command-line interface. Messages and help are in Portuguese."""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

from . import storage
from .analysis import PhotoOptions, PhotoResult, analyse_photo, build_model, needs_help
from .marking import apply_marks, mark_in_browser
from .detect import DetectionError
from .palette import PALETTE_CHOICES
from .placement import place_in_browser, place_in_terminal
from .registration import overlap_disagreement, register_views
from .report import write_outputs
from .text import fmt, fmt_g

_FILE_LABELS = {"results": "resultados", "model_obj": "modelo 3D", "model_html": "modelo 3D (página)", "report": "relatório"}


def _points(text: str) -> list[tuple[float, float]]:
    try:
        return [tuple(float(v) for v in pair.split(",")) for pair in text.replace(" ", "").split(";") if pair]
    except ValueError as exc:
        raise argparse.ArgumentTypeError('pontos esperados no formato "x,y;x,y;x,y"') from exc


def _decimal(text: str) -> float:
    """A number typed on the command line, with a decimal point or a decimal comma."""
    try:
        value = float(str(text).strip().replace(",", "."))
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f'"{text}" não é um número. Digite, por exemplo, 18 ou 9,5')
    return value


def _positive(text: str) -> float:
    value = _decimal(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"precisa ser maior que zero, e não {fmt_g(value)}")
    return value


# argparse writes its own messages in English. These patterns turn the ones a person can meet into Portuguese.
_ARGPARSE_MESSAGES = (
    (r"argument (\S+): expected one argument", r"\1 precisa de um valor"),
    (r"argument (\S+): expected at least one argument", r"\1 precisa de pelo menos um valor"),
    (r"argument (\S+): expected (\d+) arguments?", r"\1 precisa de \2 valores"),
    (r"argument (\S+): invalid choice: (.+?) \(choose from (.+)\)", r"\1: \2 não é uma escolha válida. Escolha entre \3"),
    (r"argument (\S+): invalid int value: (.+)", r"\1: \2 não é um número inteiro"),
    (r"argument (\S+): invalid float value: (.+)", r"\1: \2 não é um número"),
    (r"argument (\S+): invalid \S+ value: (.+)", r"\1: o valor \2 não serve"),
    (r"argument (\S+): ignored explicit argument (.+)", r"\1 não aceita o valor \2"),
    (r"argument (\S+): not allowed with argument (\S+)", r"\1 não pode ser usada junto com \2"),
    (r"the following arguments are required: (.+)", r"faltam: \1"),
    (r"unrecognized arguments: (.+)", r"opções desconhecidas: \1. Veja as opções com -h"),
    (r"ambiguous option: (\S+) could match (.+)", r"a opção \1 é ambígua. Pode ser \2"),
    (r"argument (\S+): (.+)", r"\1: \2"),  # the rest come from this module and are already in Portuguese
)


def _portuguese(message: str) -> str:
    for pattern, replacement in _ARGPARSE_MESSAGES:
        if re.fullmatch(pattern, message, flags=re.S):
            return re.sub(pattern, replacement, message, count=1, flags=re.S)
    return message


class _Formatter(argparse.HelpFormatter):
    def add_usage(self, usage, actions, groups, prefix=None) -> None:
        super().add_usage(usage, actions, groups, "uso: " if prefix is None else prefix)


class _Parser(argparse.ArgumentParser):
    """argparse with its headings and error messages in Portuguese."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, formatter_class=_Formatter, **kwargs)
        self._positionals.title = "argumentos"
        self._optionals.title = "opções"
        # "--azimuth 0 -22,5": a negative number with a decimal comma is a value, not an unknown option
        self._negative_number_matcher = re.compile(r"^-\d+([.,]\d+)?$|^-[.,]\d+$")

    def error(self, message: str):
        self.print_usage(sys.stderr)
        self.exit(2, f"{self.prog}: erro: {_portuguese(message)}\n")


def _box(text: str) -> tuple[int, int, int, int]:
    parts = [int(v) for v in text.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("formato esperado: x0,y0,x1,y1")
    return tuple(parts)


def _per_photo(values: list[float] | None, n: int, default, name: str) -> list:
    if not values:
        return [default] * n
    if len(values) == 1:
        return values * n
    if len(values) != n:
        raise SystemExit(f"--{name}: informe um valor, ou um por foto ({n}). Recebidos: {len(values)}.")
    return values


def _version() -> str:
    from . import __version__

    return f"tank-sediment {__version__}"


def build_parser() -> argparse.ArgumentParser:
    p = _Parser(
        prog="tank-sediment",
        description="Mede o sedimento decantado em um tanque cilíndrico a partir de fotos infravermelhas e monta um modelo 3D.",
        add_help=False,
    )
    p.add_argument("-h", "--help", action="help", help="mostra esta ajuda e sai")
    p.add_argument("photos", nargs="*", metavar="fotos",
                   help="foto(s) infravermelha(s) do tanque, um arquivo por ponto de vista. "
                        "Sem nenhum argumento, o app abre no navegador e pergunta o que precisa")
    p.add_argument("--version", action="version", version=_version(), help="mostra a versão e sai")
    p.add_argument("--gui", action="store_true",
                   help="abre o app como página no navegador. Isso também acontece sem nenhum argumento")
    p.add_argument("--port", type=int, default=8765, metavar="PORTA", help="porta do app no navegador (padrão 8765)")
    p.add_argument("--no-update", action="store_true", help="não procura versão nova no repositório Git")
    tank = p.add_argument_group("tanque")
    tank.add_argument("--tank", metavar="NOME",
                      help="tanque da lista de tanques salvos. O app usa o diâmetro e a altura guardados para ele. "
                           "Os tanques são adicionados no app do navegador")
    tank.add_argument("--list-tanks", action="store_true", help="mostra os tanques salvos com as medidas e sai")
    tank.add_argument("--diameter", type=_positive, metavar="M",
                      help="diâmetro do tanque em metros. Junto com --tank, vale no lugar do diâmetro salvo")
    tank.add_argument("--height", type=_positive, metavar="M",
                      help="altura do costado em metros. Junto com --tank, vale no lugar da altura salva")
    tank.add_argument("--fill-height", type=_decimal, metavar="M",
                      help="nível do líquido acima do fundo, em metros (padrão: lido na linha de nível das fotos, ou tanque cheio)")

    cam = p.add_argument_group("câmera (um valor para todas as fotos, ou um por foto)")
    cam.add_argument("--azimuth", type=_decimal, nargs="+", metavar="GRAUS",
                     help="de onde cada foto foi tirada em volta do tanque, em graus no sentido anti-horário visto de cima. "
                          "Sem isso, o app encaixa as fotos umas nas outras ou pergunta a você")
    cam.add_argument("--place", choices=("auto", "browser", "terminal"), default="auto",
                     help="como obter as posições da câmera sem --azimuth. auto: encaixa as fotos e pergunta "
                          "só se o encaixe não for claro. browser: sempre pergunta numa página com a planta do tanque. "
                          "terminal: sempre pergunta por texto")
    cam.add_argument("--place-port", type=int, default=0, metavar="PORTA",
                     help="porta da página de posições (padrão: qualquer porta livre)")
    cam.add_argument("--distance", type=_positive, nargs="+", metavar="M",
                     help="distância da câmera ao ponto mais próximo da parede do tanque, em metros")
    cam.add_argument("--pitch", type=_decimal, nargs="+", metavar="GRAUS",
                     help="inclinação da câmera, positiva quando apontada para cima. Ativa a correção de perspectiva")
    cam.add_argument("--vfov", type=_positive, default=45.0, metavar="GRAUS", help="campo de visão vertical (padrão 45)")

    img = p.add_argument_group("imagem")
    img.add_argument("--palette", default="auto", choices=PALETTE_CHOICES, help="paleta térmica (padrão auto)")
    img.add_argument("--panel", default="all", metavar="IMAGEM", help="imagem de uma montagem a usar: all, ou o índice a partir de 0")
    img.add_argument("--crop", type=_box, metavar="x0,y0,x1,y1", help="analisa só este retângulo de cada arquivo")

    det = p.add_argument_group("detecção")
    det.add_argument("--min-contrast", type=_decimal, default=0.08, metavar="FRAÇÃO",
                     help="menor degrau de temperatura tratado como linha, parte da faixa da imagem (padrão 0,08)")
    det.add_argument("--skip-lines", type=int, default=0, metavar="N",
                     help="linhas térmicas acima da linha de sedimento a ignorar. A última ignorada conta como linha de nível")
    det.add_argument("--mark", choices=("auto", "always", "never"), default="auto",
                     help="pergunta numa página do navegador quantas imagens há no arquivo e onde ficam os limites do tanque. "
                          "auto: só para fotos que o app não consegue ler sozinho. always: para todas. never: não pergunta")
    det.add_argument("--fill-line", type=_points, metavar='"x,y;x,y;..."',
                     help="superfície aproximada do líquido na parede, para tanque que não está cheio, em pixels da imagem. "
                          "O app ajusta ao degrau de temperatura mais próximo")
    det.add_argument("--sediment-line", type=_points, metavar='"x,y;x,y;..."',
                     help="linha de sedimento aproximada, de um lado ao outro da parede, em pixels da imagem. "
                          "O app ajusta ao degrau de temperatura mais próximo. Use quando a parede mostrar várias faixas")
    det.add_argument("--top-line", type=_points, metavar='"x,y;x,y;..."',
                     help="topo do costado, como pontos ao longo da borda em pixels da imagem, contados do canto superior esquerdo")
    det.add_argument("--bottom-line", type=_points, metavar='"x,y;x,y;..."',
                     help="base do costado, como pontos ao longo do pé da parede, mesma contagem de pixels")

    out = p.add_argument_group("saída")
    out.add_argument("--out", default=None, metavar="PASTA",
                     help="pasta de saída. Padrão: uma pasta nova com a data e a hora em resultados, na pasta do app. "
                          "Só as análises em resultados aparecem em Análises anteriores no app do navegador")
    out.add_argument("--no-report", action="store_true", help="não gera o relatório HTML")
    out.add_argument("--open-report", action="store_true", help="abre o relatório no navegador no final")
    out.add_argument("--plotly-cdn", action="store_true",
                     help="carrega o Plotly da internet, para arquivos HTML menores que precisam de conexão para abrir")
    return p


def _signed(angle: float) -> float:
    return (angle + 180) % 360 - 180


def resolve_positions(photos: list[PhotoResult], mode: str, port: int = 0, interactive: bool | None = None) -> bool:
    """Work out where each photo was taken and store it on the photos.

    First tries to match the photos to each other by what they show on the
    wall. Asks the person when the match is unclear or when `mode` says to.
    Returns False when the positions stay unknown.
    """
    if interactive is None:
        interactive = sys.stdin.isatty()
    usable = [i for i, p in enumerate(photos) if p.ok]
    reg = register_views([p.profile if p.ok else None for p in photos])

    print("\nPosições da câmera")
    for i in usable[1:]:
        m = reg.matches[i]
        if reg.azimuths[i] is not None:
            print(f"  foto {i + 1}: encaixada nas outras fotos a {reg.azimuths[i]:+.0f} graus ({m.describe()})")
        elif m is not None:
            print(f"  foto {i + 1}: sem encaixe claro. Melhor palpite {m.offset_deg:+.0f} graus ({m.describe()})")
        else:
            print(f"  foto {i + 1}: tem pouca parede em comum com as outras fotos para encaixar")

    ask = mode
    if mode == "auto":
        ask = None if reg.complete else ("browser" if interactive else "fail")
    if ask == "fail":
        print(
            "\nerro: não foi possível encaixar as fotos umas nas outras, e não há ninguém para perguntar.\n"
            "  Diga de onde cada foto foi tirada de uma destas formas:\n"
            "    --place browser     arraste as câmeras numa planta do tanque\n"
            "    --place terminal    responda perguntas por texto\n"
            "    --azimuth A B ...   informe os ângulos diretamente",
            file=sys.stderr,
        )
        return False

    if ask is None:
        for i in usable:
            photos[i].azimuth_deg = float(reg.azimuths[i])
            photos[i].azimuth_source = "foto de referência" if i == usable[0] else "encaixada pelo padrão da parede"
        print("  Para mudar, use --azimuth, ou confira na planta com --place browser.")
        return True

    if ask == "browser":
        def ready(url: str) -> None:
            print(f"\n  Posicione as câmeras na planta: {url}")
            print("  Esperando você clicar em 'Usar estas posições'. Ctrl+C cancela. Sem navegador aqui? Use --place terminal.")

        try:
            positions = place_in_browser(photos, reg, port=port, on_ready=ready)
        except KeyboardInterrupt:
            print("\ncancelado", file=sys.stderr)
            return False
    else:
        try:
            positions = place_in_terminal(photos, reg)
        except (EOFError, KeyboardInterrupt):
            print("\ncancelado", file=sys.stderr)
            return False
    for i, angle in positions.items():
        photos[i].azimuth_deg = _signed(angle)
        photos[i].azimuth_source = "posicionada à mão"
    return True


def report_positions(photos: list[PhotoResult]) -> None:
    """Print the final camera positions and how well overlapping photos agree."""
    usable = [i for i, p in enumerate(photos) if p.ok]
    for i in usable:
        print(f"  foto {i + 1}: câmera a {photos[i].azimuth_deg:+.0f} graus ({photos[i].azimuth_source})")
    for n, a in enumerate(usable):
        for b in usable[n + 1:]:
            shared = overlap_disagreement(photos[a].wall_profile, photos[b].wall_profile)
            if shared is None:
                print(f"  as fotos {a + 1} e {b + 1} mostram partes diferentes da parede")
                continue
            degrees, gap = shared
            line = (f"  as fotos {a + 1} e {b + 1} têm {degrees} graus de parede em comum, "
                    f"as linhas de sedimento diferem {fmt(100 * gap, 1)} pontos")
            if gap > 0.05:
                line += ". Isso não combina bem com um único tanque: confira as posições"
            print(line)
    angles = " ".join(f"{p.azimuth_deg:g}" for p in photos)
    print(f"  Para repetir estas posições: --azimuth {angles}")


def _print_photo(path, photo: PhotoResult) -> None:
    print(f"\n{path}")
    for p in photo.panels:
        x0, y0, x1, y1 = p.panel.box
        tag = f"  imagem {p.panel.index + 1} [{p.palette.get('palette')}] (x {x0}-{x1}, y {y0}-{y1} no arquivo)"
        if p.ok:
            d = p.detection
            print(f"{tag}: sedimento a {fmt(100 * p.fraction, 1):>5s}% da altura do costado   "
                  f"contraste da linha {d.contrast / max(d.noise, 1e-4):.0f}x o ruído")
            for note in d.notes:
                print(f"      obs.: {note}")
        else:
            print(f"{tag}: sem leitura. {p.error}")
        if "warning" in p.palette:
            print(f"      obs.: {p.palette['warning']}")
    if photo.liquid_level is not None:
        print(f"  nível do líquido a {fmt(100 * photo.liquid_level, 1)}% da altura do costado")
    if photo.ok and len([p for p in photo.panels if p.ok]) > 1:
        print(f"  combinado: sedimento a {fmt(100 * photo.fraction, 1):>5s}% da altura do costado "
              f"(as imagens diferem ±{fmt(100 * photo.spread, 1)} pontos)")


def ask_for_marks(photos: list[PhotoResult], reasons: dict[int, list[str]], args, port: int = 0,
                  open_browser: bool = True, rounds: int = 3) -> bool:
    """Ask the person for the picture count and the tank's limits, then read the photos again.

    Asks again, up to `rounds` times, while a photo still gives no reading.
    Returns False if the person cancels.
    """
    for attempt in range(rounds):
        def ready(url: str) -> None:
            print(f"\n  Marque as imagens e os limites do tanque nesta página: {url}")
            print("  Esperando você clicar em 'Usar estas marcações'. Ctrl+C cancela.")

        try:
            marks = mark_in_browser(photos, reasons, port=port, open_browser=open_browser, on_ready=ready)
        except KeyboardInterrupt:
            print("\ncancelado", file=sys.stderr)
            return False
        reasons = {}
        for i, answer in marks.items():
            old = photos[i]
            opt = apply_marks(old.options, answer)
            photos[i] = analyse_photo(old.path, opt, diameter=args.diameter, height=args.height)
            _print_photo(old.path, photos[i])
            if not photos[i].ok:
                reasons[i] = ["Ainda sem leitura com estas marcações. " + " ".join(sorted({p.error for p in photos[i].panels if p.error}))]
        if not reasons:
            return True
    return True


def _ask_number(prompt: str) -> float:
    while True:
        try:
            value = float(input(prompt).strip().replace(",", "."))
            if value > 0:
                return value
        except ValueError:
            pass
        print("  Digite um número maior que zero, como 18 ou 9,5.")


def _tank_line(tank: storage.Tank) -> str:
    return f"{tank.name}, Ø {fmt_g(tank.diameter_m)} m × {fmt_g(tank.height_m)} m"


def _registry() -> storage.TankRegistry:
    return storage.TankRegistry(storage.tanks_path())


def _warn(registry: storage.TankRegistry) -> None:
    """Say so if the tank list file could not be read and was set aside."""
    if registry.warning:
        print(f"obs.: {registry.warning}", file=sys.stderr)


def _saved_tanks() -> list[storage.Tank]:
    registry = _registry()
    tanks = registry.list()
    _warn(registry)
    return tanks


def _print_tanks() -> int:
    tanks = _saved_tanks()
    if not tanks:
        print("Nenhum tanque salvo ainda. Adicione tanques no app do navegador: rode o app sem argumentos, "
              "ou dê dois cliques no atalho.")
        return 0
    print(f"Tanques salvos ({len(tanks)}), em {storage.tanks_path()}:")
    for tank in tanks:
        print(f"  {_tank_line(tank)}")
    print('Para usar um deles: --tank "nome do tanque"')
    return 0


def _use_tank(args, tank: storage.Tank) -> None:
    """Take the size of a saved tank. A size typed on the command line wins, with a note."""
    print(f"\nTanque escolhido: {_tank_line(tank)}")
    for option, attr, label, saved in (("--diameter", "diameter", "o diâmetro", tank.diameter_m),
                                       ("--height", "height", "a altura do costado", tank.height_m)):
        typed = getattr(args, attr)
        if not typed:
            setattr(args, attr, saved)
        elif abs(typed - saved) > 1e-9:
            print(f"  obs.: {option} {fmt_g(typed)} vale no lugar do valor salvo para {label} ({fmt_g(saved)} m)")


def _tank_from_option(args, parser: argparse.ArgumentParser) -> storage.Tank:
    """The saved tank named by --tank. Stops with the saved names if there is none by that name."""
    registry = _registry()
    tank = registry.find(args.tank)
    _warn(registry)
    if tank is None:
        tanks = registry.list()
        if tanks:
            names = "; ".join(t.name for t in tanks)
            parser.error(f'--tank: nenhum tanque salvo se chama "{args.tank}". Tanques salvos: {names}. '
                         "As medidas aparecem com --list-tanks")
        parser.error(f'--tank: nenhum tanque salvo se chama "{args.tank}", porque a lista de tanques está vazia. '
                     "Adicione tanques no app do navegador (rode o app sem argumentos), "
                     "ou informe --diameter e --height")
    _use_tank(args, tank)
    return tank


def _choose_tank(tanks: list[storage.Tank]) -> storage.Tank | None:
    """Let the person pick a saved tank by its number. Enter means typing the size instead."""
    print("\nTanques salvos")
    for i, tank in enumerate(tanks, 1):
        print(f"  {i:2d}. {_tank_line(tank)}")
    while True:
        text = input("Número do tanque, ou Enter para digitar as medidas: ").strip()
        if not text:
            return None
        if text.isdigit() and 1 <= int(text) <= len(tanks):
            return tanks[int(text) - 1]
        print(f"  Digite um número de 1 a {len(tanks)}, ou aperte Enter para digitar as medidas.")


def _fill_in_missing(args, parser: argparse.ArgumentParser, interactive: bool) -> storage.Tank | None:
    """Ask for the tank size if the command line left it out. Returns the saved tank picked, if any."""
    missing = [name for name, value in (("fotos", args.photos), ("--diameter", args.diameter), ("--height", args.height)) if not value]
    if not missing:
        return None
    if not interactive or not args.photos:
        hint = " (ou --tank com o nome de um tanque salvo)" if missing != ["fotos"] else ""
        parser.error("faltam: " + ", ".join(missing) + hint)
    tank = None
    tanks = _saved_tanks()
    if tanks:
        tank = _choose_tank(tanks)
        if tank is not None:
            _use_tank(args, tank)
    if not args.diameter:
        args.diameter = _ask_number("Diâmetro do tanque em metros: ")
    if not args.height:
        args.height = _ask_number("Altura do costado em metros: ")
    return tank


def _move_old_results() -> None:
    """Move analyses saved by older versions into resultados/. Never stops the app.

    An installed package keeps its data in the working folder, which can be
    any folder. Its results/ or output/ may belong to another program, so
    nothing is moved there.
    """
    try:
        if storage.data_dir_is_working_folder():
            return
        lines = storage.migrate_legacy(storage.data_dir())
    except Exception as exc:
        lines = [f"não foi possível conferir as pastas antigas ({exc})"]
    for line in lines:
        print(f"resultados antigos: {line}")


def run() -> None:
    """Entry point for the command line: update first, then run."""
    from .update import self_update

    try:  # tank names are typed by people: a console code page without a character must not stop the app
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass
    self_update(sys.argv[1:])
    sys.exit(main())


def main(argv: list[str] | None = None, interactive: bool | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _move_old_results()
    if args.list_tanks:
        return _print_tanks()
    if interactive is None:
        interactive = sys.stdin.isatty()
    if args.gui or (interactive and not args.photos):
        # no photos named: open the app as a page in the browser
        from . import webapp

        webapp.run_app(port=args.port)
        return 0
    tank = _tank_from_option(args, parser) if args.tank is not None else None
    tank = _fill_in_missing(args, parser, interactive) or tank
    n = len(args.photos)
    azimuths = _per_photo(args.azimuth, n, None, "azimuth")
    distances = _per_photo(args.distance, n, None, "distance")
    pitches = _per_photo(args.pitch, n, 0.0, "pitch")
    panel = args.panel if args.panel == "all" else int(args.panel)

    photos = []
    for path, az, dist, pitch in zip(args.photos, azimuths, distances, pitches):
        opt = PhotoOptions(
            azimuth_deg=az, distance_m=dist, pitch_deg=pitch, vfov_deg=args.vfov, palette=args.palette,
            panel=panel, crop=args.crop, top_line=args.top_line, bottom_line=args.bottom_line, sediment_line=args.sediment_line, fill_line=args.fill_line,
            min_contrast=args.min_contrast, skip_lines=args.skip_lines,
        )
        try:
            photo = analyse_photo(path, opt, diameter=args.diameter, height=args.height)
        except (ValueError, OSError) as exc:
            print(f"erro: {exc}", file=sys.stderr)
            return 2
        photos.append(photo)

        _print_photo(path, photo)

    # Photos the app cannot read on its own: ask for the picture count and the limits.
    reasons = {i: needs_help(p) for i, p in enumerate(photos)}
    reasons = {i: r for i, r in reasons.items() if r}
    if args.mark == "always":
        reasons = {i: reasons.get(i) or ["Você pediu para marcar todas as fotos."] for i in range(len(photos))}
    if reasons and args.mark != "never":
        for i, why in reasons.items():
            print(f"\n  a foto {i + 1} precisa da sua ajuda: {' '.join(why)}")
        if interactive or args.mark == "always":
            if not ask_for_marks(photos, reasons, args, port=args.place_port):
                return 3
        else:
            print("  Não há ninguém para perguntar aqui. Rode o app num terminal, ou use --mark always, para marcar os limites à mão.")

    if sum(p.ok for p in photos) > 1:
        if args.azimuth is None:
            if not resolve_positions(photos, args.place, args.place_port, interactive):
                return 3
        else:
            print("\nPosições da câmera")
        report_positions(photos)

    try:
        model = build_model(photos, args.diameter, args.height, args.fill_height)
    except DetectionError as exc:
        print(f"\nerro: {exc}", file=sys.stderr)
        return 1

    s = model.summary()
    try:
        out_dir = Path(args.out) if args.out else storage.new_run_dir(storage.results_dir())
    except OSError as exc:
        print(f"\nerro: não foi possível criar a pasta da análise em {storage.results_dir()}: {exc.strerror or exc}",
              file=sys.stderr)
        return 2
    written = write_outputs(out_dir, photos, model, report=not args.no_report,
                            plotly_js="cdn" if args.plotly_cdn else "inline", run=storage.run_metadata(tank))
    if args.fill_height is not None:
        source = "informado na linha de comando"
    elif any(p.liquid_level is not None for p in photos):
        source = "lido na linha de nível das fotos"
    else:
        source = "nenhuma linha de nível encontrada, tanque considerado cheio. Use --fill-height ou --fill-line para mudar"
    print("\nConteúdo do tanque")
    if tank is not None:  # the sizes used, which --diameter or --height may have changed
        print(f"  {tank.name}, Ø {fmt_g(args.diameter)} m × {fmt_g(args.height)} m")
    print(f"  nível do líquido a {fmt(s['fill_height_m'], 2)} m ({source})")
    print(f"  sedimento  {fmt(s['sediment_pct_of_contents'], 1):>5s}%   {fmt(s['sediment_volume_m3'], 1):>10s} m3")
    print(f"  líquido    {fmt(s['liquid_pct_of_contents'], 1):>5s}%   {fmt(s['liquid_volume_m3'], 1):>10s} m3")
    print(f"  altura do sedimento na parede: média {fmt(s['sediment_height_mean_m'], 2)} m, "
          f"entre {fmt(s['sediment_height_min_m'], 2)} e {fmt(s['sediment_height_max_m'], 2)} m")
    print(f"  parede vista nas fotos: {s['wall_measured_deg']} de 360 graus")
    print("\nArquivos gravados")
    for key, path in written.items():
        label = _FILE_LABELS.get(key) or key.replace("overlay_", "linhas da foto ")
        print(f"  {label:20s} {path}")
    if not args.out:
        print('  Esta análise aparece em "Análises anteriores" no app do navegador.')
    if args.open_report and "report" in written:
        import webbrowser

        webbrowser.open(written["report"].resolve().as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())
