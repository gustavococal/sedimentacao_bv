"""Ask the person where each photo was taken.

Used when the photos cannot be matched to each other with confidence. The
main route is a page in the browser with a top-down plan of the tank: drag
each camera to the spot the photo was taken from. A plain terminal dialogue
covers machines with no browser.
"""

from __future__ import annotations

import json
from typing import Callable

from .plan import PLAN_CSS, PLAN_JS, plan_data
from .registration import Registration
from .webform import serve_form

_PAGE = """<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Posicione as câmeras</title>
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
<h1>De onde foi tirada cada foto?</h1>
<p class="lead">Arraste cada câmera numerada em volta do tanque até o lugar onde você estava. A faixa colorida dentro do tanque é o sedimento que aquela foto mostra na parede, então as faixas de fotos vizinhas devem se encaixar.</p>
<p class="how">Só contam os ângulos entre as câmeras, então a planta pode ficar virada para qualquer lado. As setas do teclado movem a câmera selecionada 1°, com Shift 10°. Você também pode digitar o ângulo.</p>
<div id="plan"></div>
<div class="bar"><button id="done" type="button">Usar estas posições</button><span id="status" role="status"></span></div>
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
    status.textContent = waiting.join(', ') + (waiting.length > 1 ? ' não foram movidas' : ' não foi movida') + '. Clique de novo se a posição estiver certa.';
    return;
  }
  done.disabled = true;
  status.className = '';
  status.textContent = 'Enviando...';
  try {
    const res = await fetch('/submit', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({positions: plan.azimuths()})});
    if (!res.ok) throw new Error(await res.text());
    const reply = await res.json();
    if (reply.next) { status.textContent = 'Salvo. Montando o modelo...'; location.href = reply.next; return; }
    status.textContent = 'Salvo. A análise termina na janela preta. Pode fechar esta aba.';
  } catch (err) {
    done.disabled = false;
    status.className = 'warn';
    status.textContent = 'Não foi possível enviar as posições: ' + err.message;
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
            notes.append("Foto de referência. Deixe aqui, ou gire a planta inteira como preferir.")
        elif sure is not None and match is not None:
            start.append(sure)
            placed.append(True)
            notes.append(f"Encaixada nas outras fotos ({match.describe()}). Ajuste se souber a posição melhor.")
        elif guess is not None and match is not None:
            start.append(guess)
            placed.append(False)
            notes.append(f"Sem encaixe claro. Melhor palpite {guess:+.0f}\u00b0 ({match.describe()}). Arraste a câmera para o lugar certo.")
        else:
            start.append(180.0)
            placed.append(False)
            notes.append("Não foi possível encaixar nas outras fotos. Arraste a câmera para o lugar certo.")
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
    valid = {i for i, p in enumerate(photos) if p.ok}

    def parse(body) -> dict[int, float]:
        positions = {int(p["index"]): float(p["azimuth"]) for p in body["positions"]}
        if set(positions) != valid or not all(-360 <= a <= 360 for a in positions.values()):
            raise ValueError("as posições não correspondem às fotos")
        return positions

    return serve_form(placement_page(photos, registration), parse, port, open_browser, on_ready)


def _parse_angle(text: str) -> float | None:
    """Read '90', '-45', '45 esquerda', '30 d', '12,5', 'oposto' (English words work too). None when unreadable."""
    t = text.strip().lower().replace("°", "")
    for unit in ("graus", "grau", "degrees", "deg"):
        t = t.replace(unit, "")
    t = t.strip().replace(",", ".")
    if t in ("oposto", "outro lado", "atrás", "atras", "opposite", "far side", "behind"):
        return 180.0
    sign = 1.0
    for word, s in (("esquerda", -1.0), ("direita", 1.0), ("left", -1.0), ("right", 1.0),
                    ("esq", -1.0), ("dir", 1.0), ("e", -1.0), ("d", 1.0), ("l", -1.0), ("r", 1.0)):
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
    say("\nDe onde foi tirada cada foto?")
    say(f"  A foto {first + 1} ({photos[first].path.name}) é a referência.")
    say(f"  Imagine-se onde tirou a foto {first + 1}, de frente para o tanque. Para cada outra foto,")
    say("  diga quanto você andou em volta do tanque: graus para a direita (ex.: 90), para a esquerda")
    say("  (ex.: -45 ou '45 esquerda'), ou 180 para o lado oposto.")
    for i in usable[1:]:
        match = registration.matches[i] if registration else None
        guess = None
        if registration is not None:
            guess = registration.azimuths[i] if registration.azimuths[i] is not None else registration.hints[i]
        if guess is not None and match is not None:
            kind = "encaixada" if match.confident else "palpite fraco"
            prompt = f"  Foto {i + 1} ({photos[i].path.name}) [{kind}: {guess:+.0f}, Enter para aceitar]: "
        else:
            prompt = f"  Foto {i + 1} ({photos[i].path.name}): "
        while True:
            answer = ask(prompt)
            if not answer.strip() and guess is not None:
                result[i] = float(guess)
                break
            angle = _parse_angle(answer)
            if angle is not None:
                result[i] = angle
                break
            say("    Digite um número de graus, como 90, -45 ou '30 esquerda'.")
    return result
