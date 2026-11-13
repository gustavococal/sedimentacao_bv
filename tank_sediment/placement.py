"""Ask the person where each photo was taken.

Used when the photos cannot be matched to each other with confidence. The
main route is a page in the browser with a top-down plan of the tank: drag
each camera to the spot the photo was taken from. A plain terminal dialogue
covers machines with no browser.
"""

from __future__ import annotations

import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

from .plan import PLAN_CSS, PLAN_JS, plan_data
from .registration import Registration

_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Place the cameras</title>
<style>
:root{--ink:#1c2329;--muted:#5b6770;--line:#dde2e6;--bg:#f5f6f7}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1120px;margin:0 auto;padding:22px 16px 40px}
h1{font-size:23px;margin:0 0 6px}
.lead{margin:0 0 6px;max-width:760px}
.how{color:var(--muted);margin:0 0 18px;max-width:760px}
.bar{position:sticky;bottom:0;background:var(--bg);padding:14px 0 4px;margin-top:18px;display:flex;gap:14px;align-items:center;flex-wrap:wrap;border-top:1px solid var(--line)}
#done{font:inherit;font-weight:600;padding:10px 18px;border:0;border-radius:8px;background:#1f6fb4;color:#fff;cursor:pointer}
#done:disabled{background:#8a97a1;cursor:default}
#status{color:var(--muted)}
#status.warn{color:#a23b00}
__CSS__
</style></head><body><main>
<h1>Where was each photo taken?</h1>
<p class="lead">Drag each numbered camera around the tank to the spot you stood on. The shaded strip inside the tank is the sediment that photo shows on the wall, so strips from neighbouring photos should join up.</p>
<p class="how">Only the angles between the cameras count, so the plan can face any way you like. Arrow keys nudge a selected camera by 1°, with Shift by 10°. You can also type the angle.</p>
<div id="plan"></div>
<div class="bar"><button id="done" type="button">Use these positions</button><span id="status" role="status"></span></div>
</main>
<script>__JS__
const plan = tankPlan(document.getElementById('plan'), __DATA__, true);
const done = document.getElementById('done'), status = document.getElementById('status');
let confirmed = false;
done.addEventListener('click', async () => {
  const waiting = plan.unplaced();
  if (waiting.length && !confirmed) {
    confirmed = true;
    status.className = 'warn';
    status.textContent = waiting.join(', ') + (waiting.length > 1 ? ' have' : ' has') + ' not been moved. Press again if the position is right.';
    return;
  }
  done.disabled = true;
  status.className = '';
  status.textContent = 'Sending...';
  try {
    const res = await fetch('/submit', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({positions: plan.azimuths()})});
    if (!res.ok) throw new Error(await res.text());
    status.textContent = 'Saved. The analysis is finishing in the terminal. You can close this tab.';
  } catch (err) {
    done.disabled = false;
    status.className = 'warn';
    status.textContent = 'Could not send the positions: ' + err.message;
  }
});
</script></body></html>
"""


def _start_angles(photos, registration: Registration | None) -> tuple[list[float], list[bool], list[str]]:
    """Per photo: the angle its camera starts at, whether that is settled, and why."""
    start: list[float] = []
    placed: list[bool] = []
    notes: list[str] = []
    first = next((i for i, p in enumerate(photos) if p.ok), None)
    for i in range(len(photos)):
        match = registration.matches[i] if registration else None
        sure = registration.azimuths[i] if registration else None
        guess = registration.hints[i] if registration else None
        if i == first:
            start.append(0.0)
            placed.append(True)
            notes.append("Reference photo. Leave it here, or turn the whole plan to suit you.")
        elif sure is not None and match is not None:
            start.append(sure)
            placed.append(True)
            notes.append(f"Matched to the other photos ({match.describe()}). Adjust it if you know better.")
        elif guess is not None and match is not None:
            start.append(guess)
            placed.append(False)
            notes.append(f"No clear match. Best guess {guess:+.0f}\u00b0 ({match.describe()}). Drag the camera to the right spot.")
        else:
            start.append(180.0)
            placed.append(False)
            notes.append("Could not be matched to the other photos. Drag the camera to the right spot.")
    return start, placed, notes


def placement_page(photos, registration: Registration | None = None) -> str:
    """HTML for the placement page."""
    start, placed, notes = _start_angles(photos, registration)
    data = plan_data(photos, start=start, placed=placed, notes=notes)
    return (
        _PAGE.replace("__CSS__", PLAN_CSS)
        .replace("__JS__", PLAN_JS)
        .replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
    )


def place_in_browser(
    photos,
    registration: Registration | None = None,
    port: int = 0,
    open_browser: bool = True,
    on_ready: Callable[[str], None] | None = None,
) -> dict[int, float]:
    """Serve the placement page and wait for the person to submit it.

    Returns {photo index: camera angle in degrees}. Blocks until the page is
    submitted. Ctrl+C cancels.
    """
    page = placement_page(photos, registration).encode("utf-8")
    valid = {i for i, p in enumerate(photos) if p.ok}
    result: dict[int, float] = {}
    submitted = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:  # keep the terminal quiet
            pass

        def _send(self, code: int, body: bytes, kind: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.split("?")[0] in ("/", "/index.html"):
                self._send(200, page, "text/html; charset=utf-8")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self) -> None:
            if self.path != "/submit":
                self._send(404, b"not found", "text/plain")
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length > 100_000:
                    raise ValueError("request too large")
                body = json.loads(self.rfile.read(length))
                positions = {int(p["index"]): float(p["azimuth"]) for p in body["positions"]}
                if set(positions) != valid or not all(-360 <= a <= 360 for a in positions.values()):
                    raise ValueError("positions do not match the photos")
            except (ValueError, KeyError, TypeError) as exc:
                self._send(400, str(exc).encode(), "text/plain")
                return
            result.update(positions)
            self._send(200, b'{"ok": true}', "application/json")
            submitted.set()

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        if on_ready:
            on_ready(url)
        if open_browser:
            try:
                webbrowser.open(url)
            except Exception:  # no browser on this machine: the printed address still works
                pass
        while not submitted.wait(0.25):
            pass
    finally:
        server.shutdown()
        server.server_close()
    return result


def _parse_angle(text: str) -> float | None:
    """Read '90', '-45', '45 left', '30 r', 'opposite'. None when unreadable."""
    t = text.strip().lower().replace("°", "").replace("degrees", "").replace("deg", "")
    if t in ("opposite", "far side", "behind"):
        return 180.0
    sign = 1.0
    for word, s in (("left", -1.0), ("right", 1.0), ("l", -1.0), ("r", 1.0)):
        if t.endswith(word):
            t, sign = t[: -len(word)].strip(), s
            break
    try:
        value = sign * float(t)
    except ValueError:
        return None
    return value if -360 <= value <= 360 else None


def place_in_terminal(
    photos,
    registration: Registration | None = None,
    ask: Callable[[str], str] | None = None,
    say: Callable[[str], None] = print,
) -> dict[int, float]:
    """Ask for each camera position with typed questions."""
    ask = ask or input
    usable = [i for i, p in enumerate(photos) if p.ok]
    first = usable[0]
    result = {first: 0.0}
    say("\nWhere was each photo taken?")
    say(f"  Photo {first + 1} ({photos[first].path.name}) is the reference.")
    say(f"  Picture yourself where you took photo {first + 1}, facing the tank. For each other photo,")
    say("  give how far round the tank you walked: degrees to your right (e.g. 90), to your left")
    say("  (e.g. -45 or '45 left'), or 180 for the far side.")
    for i in usable[1:]:
        match = registration.matches[i] if registration else None
        guess = None
        if registration is not None:
            guess = registration.azimuths[i] if registration.azimuths[i] is not None else registration.hints[i]
        if guess is not None and match is not None:
            kind = "matched" if match.confident else "weak guess"
            prompt = f"  Photo {i + 1} ({photos[i].path.name}) [{kind}: {guess:+.0f}, Enter to accept]: "
        else:
            prompt = f"  Photo {i + 1} ({photos[i].path.name}): "
        while True:
            answer = ask(prompt)
            if not answer.strip() and guess is not None:
                result[i] = float(guess)
                break
            angle = _parse_angle(answer)
            if angle is not None:
                result[i] = angle
                break
            say("    Type a number of degrees, such as 90, -45 or '30 left'.")
    return result
