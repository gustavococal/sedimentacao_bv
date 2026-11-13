"""Command-line interface."""

from __future__ import annotations

import argparse
import sys

from .analysis import PhotoOptions, PhotoResult, analyse_photo, build_model, needs_help
from .marking import apply_marks, mark_in_browser
from .detect import DetectionError
from .palette import PALETTE_CHOICES
from .placement import place_in_browser, place_in_terminal
from .registration import overlap_disagreement, register_views
from .report import write_outputs


def _points(text: str) -> list[tuple[float, float]]:
    try:
        return [tuple(float(v) for v in pair.split(",")) for pair in text.replace(" ", "").split(";") if pair]
    except ValueError as exc:
        raise argparse.ArgumentTypeError('expected points as "x,y;x,y;x,y"') from exc


def _box(text: str) -> tuple[int, int, int, int]:
    parts = [int(v) for v in text.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("expected x0,y0,x1,y1")
    return tuple(parts)


def _per_photo(values: list[float] | None, n: int, default, name: str) -> list:
    if not values:
        return [default] * n
    if len(values) == 1:
        return values * n
    if len(values) != n:
        raise SystemExit(f"--{name}: give one value, or one per photo ({n}). Got {len(values)}.")
    return values


def _version() -> str:
    from . import __version__

    return f"tank-sediment {__version__}"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tank-sediment",
        description="Measure settled sediment in a cylindrical tank from infrared photos and build a 3D model.",
    )
    p.add_argument("photos", nargs="*", help="infrared photo(s) of the tank, one file per viewpoint. "
                                             "Leave everything out and the app asks for what it needs")
    p.add_argument("--version", action="version", version=_version())
    p.add_argument("--gui", action="store_true",
                   help="open the app as a page in the browser. This also happens when no arguments are given")
    p.add_argument("--port", type=int, default=8765, help="port for the browser app (default 8765)")
    p.add_argument("--no-update", action="store_true", help="do not check the Git repository for a newer version")
    tank = p.add_argument_group("tank")
    tank.add_argument("--diameter", type=float, help="tank diameter in metres")
    tank.add_argument("--height", type=float, help="shell height in metres")
    tank.add_argument("--fill-height", type=float, help="liquid surface above the floor in metres (default: full)")

    cam = p.add_argument_group("camera (one value for all photos, or one per photo)")
    cam.add_argument("--azimuth", type=float, nargs="+", metavar="DEG",
                     help="where each photo was taken around the tank, degrees counter-clockwise seen from above. "
                          "Leave it out and the app matches the photos to each other, or asks you")
    cam.add_argument("--place", choices=("auto", "browser", "terminal"), default="auto",
                     help="how to get camera positions when --azimuth is absent. auto: match the photos, and ask "
                          "only if the match is unclear. browser: always ask on a page with a plan of the tank. "
                          "terminal: always ask with typed questions")
    cam.add_argument("--place-port", type=int, default=0, metavar="PORT",
                     help="port for the placement page (default: any free port)")
    cam.add_argument("--distance", type=float, nargs="+", metavar="M",
                     help="camera distance to the nearest point of the tank wall, metres")
    cam.add_argument("--pitch", type=float, nargs="+", metavar="DEG",
                     help="camera tilt, positive when aimed upward. Enables keystone correction")
    cam.add_argument("--vfov", type=float, default=45.0, metavar="DEG", help="vertical field of view (default 45)")

    img = p.add_argument_group("image")
    img.add_argument("--palette", default="auto", choices=PALETTE_CHOICES, help="thermal palette (default auto)")
    img.add_argument("--panel", default="all", help="frame of a montage to use: all, or 0-based index")
    img.add_argument("--crop", type=_box, metavar="x0,y0,x1,y1", help="analyse only this box of each file")

    det = p.add_argument_group("detection")
    det.add_argument("--min-contrast", type=float, default=0.08,
                     help="smallest temperature step treated as a line, share of the image range (default 0.08)")
    det.add_argument("--skip-lines", type=int, default=0,
                     help="thermal lines above the sediment line to ignore, e.g. 1 when the liquid surface shows")
    det.add_argument("--mark", choices=("auto", "always", "never"), default="auto",
                     help="ask for the number of pictures in a file and the tank's limits on a page in the browser. "
                          "auto: only for photos the app cannot read on its own. always: for every photo. never: do not ask")
    det.add_argument("--fill-line", type=_points, metavar='"x,y;x,y;..."',
                     help="rough liquid surface on the wall, for a tank that is not full, in pixels of the frame. "
                          "The app snaps it to the nearest temperature step")
    det.add_argument("--sediment-line", type=_points, metavar='"x,y;x,y;..."',
                     help="rough sediment line, from one side of the wall to the other, in pixels of the frame. "
                          "The app snaps it to the nearest temperature step. Use it when the wall shows several bands")
    det.add_argument("--top-line", type=_points, metavar='"x,y;x,y;..."', help="shell top, as points along the rim in pixels of the frame, counted from its top-left corner")
    det.add_argument("--bottom-line", type=_points, metavar='"x,y;x,y;..."', help="shell base, as points along the foot of the wall, same pixel counting")

    out = p.add_argument_group("output")
    out.add_argument("--out", default="tank_report", help="output folder (default tank_report)")
    out.add_argument("--no-report", action="store_true", help="skip the HTML report")
    out.add_argument("--open-report", action="store_true", help="open the report in the browser when done")
    out.add_argument("--plotly-cdn", action="store_true",
                     help="load Plotly from the web, for small HTML files that need a connection to open")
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

    print("\nCamera positions")
    for i in usable[1:]:
        m = reg.matches[i]
        if reg.azimuths[i] is not None:
            print(f"  photo {i + 1}: matched to the other photos at {reg.azimuths[i]:+.0f} degrees ({m.describe()})")
        elif m is not None:
            print(f"  photo {i + 1}: no clear match. Best guess {m.offset_deg:+.0f} degrees ({m.describe()})")
        else:
            print(f"  photo {i + 1}: shares too little wall with the other photos to match")

    ask = mode
    if mode == "auto":
        ask = None if reg.complete else ("browser" if interactive else "fail")
    if ask == "fail":
        print(
            "\nerror: the photos could not be matched to each other, and there is no one to ask.\n"
            "  Say where each photo was taken in one of these ways:\n"
            "    --place browser     drag the cameras on a plan of the tank\n"
            "    --place terminal    answer typed questions\n"
            "    --azimuth A B ...   give the angles directly",
            file=sys.stderr,
        )
        return False

    if ask is None:
        for i in usable:
            photos[i].azimuth_deg = float(reg.azimuths[i])
            photos[i].azimuth_source = "reference photo" if i == usable[0] else "matched from the wall pattern"
        print("  Override with --azimuth, or check on the plan with --place browser.")
        return True

    if ask == "browser":
        def ready(url: str) -> None:
            print(f"\n  Place the cameras on the plan: {url}")
            print("  Waiting for you to press 'Use these positions'. Ctrl+C cancels. No browser here? Use --place terminal.")

        try:
            positions = place_in_browser(photos, reg, port=port, on_ready=ready)
        except KeyboardInterrupt:
            print("\ncancelled", file=sys.stderr)
            return False
    else:
        try:
            positions = place_in_terminal(photos, reg)
        except (EOFError, KeyboardInterrupt):
            print("\ncancelled", file=sys.stderr)
            return False
    for i, angle in positions.items():
        photos[i].azimuth_deg = _signed(angle)
        photos[i].azimuth_source = "placed by hand"
    return True


def report_positions(photos: list[PhotoResult]) -> None:
    """Print the final camera positions and how well overlapping photos agree."""
    usable = [i for i, p in enumerate(photos) if p.ok]
    for i in usable:
        print(f"  photo {i + 1}: camera at {photos[i].azimuth_deg:+.0f} degrees ({photos[i].azimuth_source})")
    for n, a in enumerate(usable):
        for b in usable[n + 1:]:
            shared = overlap_disagreement(photos[a].wall_profile, photos[b].wall_profile)
            if shared is None:
                print(f"  photos {a + 1} and {b + 1} show different parts of the wall")
                continue
            degrees, gap = shared
            line = f"  photos {a + 1} and {b + 1} share {degrees} degrees of wall, sediment lines differ by {100 * gap:.1f} points"
            if gap > 0.05:
                line += ". That is a poor fit for one tank: check the positions"
            print(line)
    angles = " ".join(f"{p.azimuth_deg:g}" for p in photos)
    print(f"  To reuse these positions: --azimuth {angles}")


def _print_photo(path, photo: PhotoResult) -> None:
    print(f"\n{path}")
    for p in photo.panels:
        x0, y0, x1, y1 = p.panel.box
        tag = f"  frame {p.panel.index + 1} [{p.palette.get('palette')}] (x {x0}-{x1}, y {y0}-{y1} in the file)"
        if p.ok:
            d = p.detection
            print(f"{tag}: sediment {100 * p.fraction:5.1f}% of shell height   "
                  f"line contrast {d.contrast / max(d.noise, 1e-4):.0f}x noise")
            for note in d.notes:
                print(f"      note: {note}")
        else:
            print(f"{tag}: no reading. {p.error}")
        if "warning" in p.palette:
            print(f"      note: {p.palette['warning']}")
    if photo.liquid_level is not None:
        print(f"  liquid surface at {100 * photo.liquid_level:.1f}% of shell height")
    if photo.ok and len([p for p in photo.panels if p.ok]) > 1:
        print(f"  combined: sediment {100 * photo.fraction:5.1f}% of shell height "
              f"(frames differ by ±{100 * photo.spread:.1f} points)")


def ask_for_marks(photos: list[PhotoResult], reasons: dict[int, list[str]], args, port: int = 0,
                  open_browser: bool = True, rounds: int = 3) -> bool:
    """Ask the person for the picture count and the tank's limits, then read the photos again.

    Asks again, up to `rounds` times, while a photo still gives no reading.
    Returns False if the person cancels.
    """
    for attempt in range(rounds):
        def ready(url: str) -> None:
            print(f"\n  Mark the pictures and the tank's limits on this page: {url}")
            print("  Waiting for you to press 'Use these marks'. Ctrl+C cancels.")

        try:
            marks = mark_in_browser(photos, reasons, port=port, open_browser=open_browser, on_ready=ready)
        except KeyboardInterrupt:
            print("\ncancelled", file=sys.stderr)
            return False
        reasons = {}
        for i, answer in marks.items():
            old = photos[i]
            opt = apply_marks(old.options, answer)
            photos[i] = analyse_photo(old.path, opt, diameter=args.diameter, height=args.height)
            _print_photo(old.path, photos[i])
            if not photos[i].ok:
                reasons[i] = ["Still no reading with these marks. " + " ".join(sorted({p.error for p in photos[i].panels if p.error}))]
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
        print("  Type a number greater than zero, such as 18 or 9.5.")


def _fill_in_missing(args, parser: argparse.ArgumentParser, interactive: bool) -> None:
    """Ask for the tank size if the command line left it out."""
    missing = [name for name, value in (("photos", args.photos), ("--diameter", args.diameter), ("--height", args.height)) if not value]
    if not missing:
        return
    if not interactive or not args.photos:
        parser.error("missing " + ", ".join(missing))
    if not args.diameter:
        args.diameter = _ask_number("Tank diameter in metres: ")
    if not args.height:
        args.height = _ask_number("Shell height in metres: ")


def run() -> None:
    """Entry point for the command line: update first, then run."""
    from .update import self_update

    self_update(sys.argv[1:])
    sys.exit(main())


def main(argv: list[str] | None = None, interactive: bool | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if interactive is None:
        interactive = sys.stdin.isatty()
    if args.gui or (interactive and not args.photos):
        # no photos named: open the app as a page in the browser
        from . import webapp

        webapp.run_app(port=args.port)
        return 0
    _fill_in_missing(args, parser, interactive)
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
            print(f"error: {exc}", file=sys.stderr)
            return 2
        photos.append(photo)

        _print_photo(path, photo)

    # Photos the app cannot read on its own: ask for the picture count and the limits.
    reasons = {i: needs_help(p) for i, p in enumerate(photos)}
    reasons = {i: r for i, r in reasons.items() if r}
    if args.mark == "always":
        reasons = {i: reasons.get(i) or ["You asked to mark every photo."] for i in range(len(photos))}
    if reasons and args.mark != "never":
        for i, why in reasons.items():
            print(f"\n  photo {i + 1} needs your help: {' '.join(why)}")
        if interactive or args.mark == "always":
            if not ask_for_marks(photos, reasons, args, port=args.place_port):
                return 3
        else:
            print("  No one to ask here. Run the app from a terminal, or add --mark always, to mark the limits by hand.")

    if sum(p.ok for p in photos) > 1:
        if args.azimuth is None:
            if not resolve_positions(photos, args.place, args.place_port, interactive):
                return 3
        else:
            print("\nCamera positions")
        report_positions(photos)

    try:
        model = build_model(photos, args.diameter, args.height, args.fill_height)
    except DetectionError as exc:
        print(f"\nerror: {exc}", file=sys.stderr)
        return 1

    s = model.summary()
    written = write_outputs(args.out, photos, model, report=not args.no_report,
                            plotly_js="cdn" if args.plotly_cdn else "inline")
    if args.fill_height is not None:
        source = "given on the command line"
    elif any(p.liquid_level is not None for p in photos):
        source = "read from the fill line in the photos"
    else:
        source = "no fill line found, tank taken as full. Set --fill-height or --fill-line to change"
    print("\nTank contents")
    print(f"  liquid surface at {s['fill_height_m']:.2f} m ({source})")
    print(f"  sediment  {s['sediment_pct_of_contents']:5.1f}%   {s['sediment_volume_m3']:10.1f} m3")
    print(f"  liquid    {s['liquid_pct_of_contents']:5.1f}%   {s['liquid_volume_m3']:10.1f} m3")
    print(f"  sediment height at the wall: mean {s['sediment_height_mean_m']:.2f} m, "
          f"range {s['sediment_height_min_m']:.2f} to {s['sediment_height_max_m']:.2f} m")
    print(f"  wall seen in photos: {s['wall_measured_deg']} of 360 degrees")
    print("\nFiles written")
    for key, path in written.items():
        print(f"  {key:12s} {path}")
    if args.open_report and "report" in written:
        import webbrowser

        webbrowser.open(written["report"].resolve().as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())
