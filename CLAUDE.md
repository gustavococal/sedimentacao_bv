# Tank sediment analyzer

Python app that reads infrared photos of a tank and reports the share of settled sediment. See README.md.

## Working rules

- Commit and push every change to `main` on `origin` without asking. The owner asked for this on 2026-11-13. Installed copies update themselves from `origin/main` at start, so a push is a release.
- Run `python -m pytest -q` before each push. Push only if every test passes.
- The owner runs the app on Windows. Keep paths, launchers (`install.bat`, `run.bat`) and console output Windows-safe.
- The app must give a result for any photo. If a detector cannot read something, ask the person on a browser page (see `marking.py`, `placement.py`) instead of failing.
- Verify detection changes on the photos in `examples/` and on synthetic tanks from `tank_sediment/synthetic.py`.
- Do not edit `run.bat`. Installed copies update themselves while it is running, and Windows reads a running batch file by position, so a changed file can run stray commands. Put new start-up behaviour in Python (`cli.py`).
- Everything the person sees is in Brazilian Portuguese: pages, report, overlays, console messages, errors, command-line help and the README. Numbers shown to the person use a decimal comma (`text.fmt`). Overlay labels drawn with OpenCV must stay plain ASCII, because OpenCV cannot draw accents. Code, comments, option names and JSON keys stay in English.
- Write commit subject lines in Portuguese. Installed copies print them in the app window when they update.
- Logic must never depend on the wording of a message. Use flags such as `WallDetection.hand_marked`.
- Double-click use goes through the browser app in `webapp.py`. Every feature the command line gets needs a way to reach it from that page.
