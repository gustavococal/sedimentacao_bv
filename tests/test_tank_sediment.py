"""Tests against synthetic renders with known sediment levels, plus the example photos."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from tank_sediment import PhotoOptions, analyse_photo, build_model
from tank_sediment.cli import main
from tank_sediment.detect import DetectionError, detect_wall
from tank_sediment.geometry import (
    N_BINS,
    ViewProfile,
    apply_keystone,
    column_azimuth,
    complete_profile,
    estimate_axis,
    keystone_matrix,
    merge_views,
    view_profile,
)
from tank_sediment.analysis import needs_help
from tank_sediment.imageio import grid_boxes, load_panels, split_panels
from tank_sediment.marking import apply_marks, mark_in_browser, marking_page, parse_marks
from tank_sediment.update import pull_updates
from tank_sediment.placement import _parse_angle, place_in_browser, place_in_terminal, placement_page
from tank_sediment.registration import match_views, register_views
from tank_sediment.report import MODEL_FILE, MODEL_PAGE, REPORT_FILE, RESULTS_FILE
from tank_sediment.model3d import TankModel
from tank_sediment.palette import to_thermal
from tank_sediment.synthetic import colourise, render_tank

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def measured_fraction(thermal: np.ndarray) -> float:
    det = detect_wall(thermal)
    return float(np.median(det.fraction[det.valid]))


# ---- detection -------------------------------------------------------------

@pytest.mark.parametrize("level", [0.08, 0.15, 0.25, 0.40, 0.60])
def test_level_bed_is_recovered(level):
    assert measured_fraction(render_tank(sediment=level)) == pytest.approx(level, abs=0.015)


def test_sediment_hotter_than_liquid():
    thermal = render_tank(sediment=0.3, liquid_temp=0.55, sediment_temp=0.85)
    det = detect_wall(thermal)
    assert det.polarity == -1
    assert np.median(det.fraction[det.valid]) == pytest.approx(0.3, abs=0.015)


def test_noisy_image():
    assert measured_fraction(render_tank(sediment=0.25, noise=0.05)) == pytest.approx(0.25, abs=0.02)


def test_tank_partly_out_of_frame():
    assert measured_fraction(render_tank(sediment=0.2, yaw_deg=14)) == pytest.approx(0.2, abs=0.015)


def test_flat_image_raises():
    with pytest.raises(DetectionError):
        detect_wall(np.full((240, 320), 0.5, np.float32))


def test_visible_liquid_surface(tmp_path):
    """With the liquid surface showing, --skip-lines 1 reads the line below it."""
    thermal = render_tank(sediment=0.2)
    det = detect_wall(thermal)
    for x, top, bottom in zip(det.x, det.top, det.bottom):  # cooler vapour space, top 30% of the wall
        thermal[int(top) : int(top + 0.3 * (bottom - top)), x] -= 0.25
    path = tmp_path / "vapour.png"
    cv2.imwrite(str(path), colourise(np.clip(thermal, 0, 1)))

    photo = analyse_photo(path, PhotoOptions(palette="white-hot", skip_lines=1))
    assert photo.fraction == pytest.approx(0.2, abs=0.02)
    assert photo.liquid_level == pytest.approx(0.7, abs=0.03)
    # the model takes the fill height from the photo: sediment is 0.2 / 0.7 of the contents
    model = build_model([photo], diameter=20, height=10)
    assert model.fill_height == pytest.approx(7.0, abs=0.3)
    assert model.summary()["sediment_pct_of_contents"] == pytest.approx(100 * 0.2 / 0.7, abs=3)


def test_hand_drawn_lines_override_detection(tmp_path):
    thermal = render_tank(sediment=0.25)
    det = detect_wall(thermal)
    path = tmp_path / "tank.png"
    cv2.imwrite(str(path), colourise(thermal))
    # draw the base 10% of the wall height too low: the sediment share must grow to match
    wall = float(np.median(det.bottom - det.top))
    cols = det.x[[0, len(det.x) // 2, -1]]
    # points count from the frame's own corner, and the loader trims flat rows off the top
    _, top_trim, _, _ = split_panels(cv2.imread(str(path)))[0]
    low = [(float(x), float(np.interp(x, det.x, det.bottom)) + 0.1 * wall - top_trim) for x in cols]
    photo = analyse_photo(path, PhotoOptions(palette="white-hot", bottom_line=low))
    assert "linha da base marcada pelo usuário" in photo.panels[0].detection.notes
    assert photo.fraction == pytest.approx((0.25 + 0.1) / 1.1, abs=0.02)


def test_rough_sediment_line_snaps_to_the_step(tmp_path):
    """Several bands on the wall: the person says which one is the sediment line."""
    thermal = render_tank(sediment=0.25)
    det = detect_wall(thermal)
    path = tmp_path / "tank.png"
    cv2.imwrite(str(path), colourise(thermal))
    _, top_trim, _, _ = split_panels(cv2.imread(str(path)))[0]
    xs = det.x[[0, -1]]
    rough = [(float(x), float(np.interp(x, det.x, det.interface)) + 5 - top_trim) for x in xs]  # 5 px off
    photo = analyse_photo(path, PhotoOptions(palette="white-hot", sediment_line=rough))
    assert "linha de sedimento marcada à mão" in " ".join(photo.panels[0].detection.notes)
    assert photo.fraction == pytest.approx(0.25, abs=0.02)


def test_sediment_line_with_no_step_nearby_is_used_as_drawn(tmp_path):
    """The app still answers: a line drawn where no step lies is taken at face value."""
    thermal = render_tank(sediment=0.25)
    det = detect_wall(thermal)
    path = tmp_path / "tank.png"
    cv2.imwrite(str(path), colourise(thermal))
    _, top_trim, _, _ = split_panels(cv2.imread(str(path)))[0]
    ends = det.x[[0, -1]]
    rim = [(float(x), float(np.interp(x, det.x, det.top)) - top_trim) for x in ends]
    foot = [(float(x), float(np.interp(x, det.x, det.bottom)) - top_trim) for x in ends]
    drawn = [(x, fy - 0.60 * (fy - ry)) for (x, ry), (_, fy) in zip(rim, foot)]  # 60% up the wall, no step there
    photo = analyse_photo(path, PhotoOptions(palette="white-hot", top_line=rim, bottom_line=foot, sediment_line=drawn))
    assert photo.ok and "usada exatamente como desenhada" in " ".join(photo.panels[0].detection.notes)
    assert photo.fraction == pytest.approx(0.60, abs=0.03)


# ---- geometry --------------------------------------------------------------

def test_keystone_removes_tilt_bias():
    kw = dict(sediment=0.3, camera_distance=17, vfov_deg=70, pitch_deg=18)
    raw = render_tank(**kw)
    matrix, size = keystone_matrix(raw.shape, 18, 70)
    fixed = apply_keystone(raw, matrix, size)
    assert measured_fraction(raw) > 0.36  # a tilted camera reads high
    assert measured_fraction(fixed) == pytest.approx(0.3, abs=0.015)


def test_column_azimuth_limits():
    assert column_azimuth(np.array([0.0]))[0] == pytest.approx(0.0)
    assert column_azimuth(np.array([1.0]))[0] == pytest.approx(np.pi / 2)
    # A camera two radii from the axis sees the wall out to acos(1/2) = 60 degrees.
    assert column_azimuth(np.array([1.0]), 2.0)[0] == pytest.approx(np.radians(60), abs=1e-6)


def test_distance_from_tank_proportions():
    """With both outlines in view, the tank's proportions give the camera distance."""
    det = detect_wall(render_tank(sediment=0.25, camera_distance=32))  # radius 10 m, so ratio 3.2
    axis = estimate_axis(det, radius_over_height=1.0)
    assert axis.method == "both outlines"
    assert axis.distance_ratio == pytest.approx(3.2, rel=0.15)


def test_axis_from_known_distance():
    thermal = render_tank(sediment=0.2, yaw_deg=14)  # right outline is out of frame
    axis = estimate_axis(detect_wall(thermal), radius_over_height=1.0, distance_ratio=3.2)
    # true outline spans columns 208 to 513, so the axis sits near 355 with radius 150
    assert axis.centre_x == pytest.approx(355, abs=12)
    assert axis.radius_px == pytest.approx(150, abs=10)


def test_uneven_bed_from_three_sides():
    """Photos from three sides rebuild a tilted bed at the right place on the wall."""
    def bed(phi):
        return 0.25 + 0.08 * np.cos(phi - np.radians(40))

    profiles = []
    for azimuth in (0, 120, 240):
        thermal = render_tank(sediment=bed, camera_azimuth_deg=azimuth)
        det = detect_wall(thermal)
        axis = estimate_axis(det, radius_over_height=1.0, distance_ratio=3.2)
        profiles.append(view_profile(det, axis, azimuth, 3.2))
    fraction, measured = complete_profile(merge_views(profiles))
    truth = bed(np.radians(np.arange(N_BINS)))
    assert measured.sum() > 250
    assert np.abs(fraction - truth)[measured].max() < 0.03
    assert fraction.mean() == pytest.approx(0.25, abs=0.01)


def test_unseen_wall_takes_the_measured_mean():
    fraction = np.full(N_BINS, np.nan)
    fraction[100:160] = 0.3
    full, measured = complete_profile(ViewProfile(fraction, np.where(np.isnan(fraction), 0.0, 1.0)))
    assert measured.sum() == 60
    assert full == pytest.approx(np.full(N_BINS, 0.3), abs=1e-6)


# ---- working out where each photo was taken --------------------------------

def relative_profile(azimuth, **kw):
    """Wall profile of a synthetic photo, with angles relative to its own camera."""
    thermal = render_tank(camera_azimuth_deg=azimuth, **kw)
    det = detect_wall(thermal)
    axis = estimate_axis(det, radius_over_height=1.0)
    return view_profile(det, axis, 0.0, axis.distance_ratio, thermal=thermal)


def save_photo(path, azimuth, **kw):
    cv2.imwrite(str(path), colourise(render_tank(camera_azimuth_deg=azimuth, **kw)))
    return path


PATTERNED = dict(sediment=0.25, wall_pattern=0.06, pattern_seed=6)


@pytest.mark.parametrize("truth", [(0, 40), (0, -55), (0, 60, 120), (0, 50, 100, 150, 200, 250, 300)])
def test_photos_of_a_patterned_wall_are_matched(truth):
    reg = register_views([relative_profile(a, **PATTERNED) for a in truth])
    assert reg.complete
    for found, true in zip(reg.azimuths, truth):
        assert abs((found - true + 180) % 360 - 180) <= 4


def test_repeating_seams_are_not_trusted():
    """Evenly spaced seams fit at many positions, so the matcher must decline."""
    reg = register_views([relative_profile(a, sediment=0.25) for a in (0, 50)])
    assert reg.azimuths == [0.0, None]
    assert reg.hints[1] is not None  # a guess is still offered for a person to check


def test_opposite_sides_are_not_matched():
    reg = register_views([relative_profile(a, **PATTERNED) for a in (0, 180)])
    assert reg.azimuths == [0.0, None]


def test_sediment_line_rules_out_conflicting_positions():
    """A position where two photos disagree on the sediment height cannot be right."""
    def bed(phi):
        return 0.25 + 0.08 * np.cos(phi - 0.7)

    a, b = (relative_profile(az, sediment=bed, wall_pattern=0.06, pattern_seed=2) for az in (0, 60))
    match = match_views(a, b)
    assert match.confident and abs(match.offset_deg - 60) <= 4
    assert match.sediment_gap < 0.02


def test_example_photos_need_a_person():
    close = analyse_photo(EXAMPLES / "tank_view2_montage.webp", diameter=18, height=9)
    distant = analyse_photo(EXAMPLES / "tank_view1_montage.webp", diameter=18, height=9)
    reg = register_views([close.profile, distant.profile])
    assert not reg.complete
    assert reg.matches[1] is not None and not reg.matches[1].confident


@pytest.mark.parametrize("text, angle", [("90", 90), ("-45", -45), ("45 esquerda", -45), ("30d", 30),
                                          ("120 direita", 120), ("oposto", 180), ("12,5°", 12.5), ("60 graus", 60),
                                          ("45 left", -45), ("120 right", 120), ("opposite", 180)])
def test_typed_angles(text, angle):
    assert _parse_angle(text) == pytest.approx(angle)


def test_unreadable_angle():
    assert _parse_angle("lá atrás do galpão") is None
    assert _parse_angle("900") is None


def three_photos(tmp_path):
    return [analyse_photo(save_photo(tmp_path / f"p{a}.png", a, sediment=0.25), diameter=20, height=10)
            for a in (0, 90, 180)]


def test_terminal_placement(tmp_path):
    photos = three_photos(tmp_path)
    answers = iter(["45 esquerda", "em algum lugar", "180"])
    said = []
    positions = place_in_terminal(photos, None, ask=lambda prompt: next(answers), say=said.append)
    assert positions == {0: 0.0, 1: -45.0, 2: 180.0}
    assert any("Digite um número" in line for line in said)  # the unreadable answer was asked again


def test_browser_placement_round_trip(tmp_path):
    import json
    import threading
    import urllib.error
    import urllib.request

    photos = three_photos(tmp_path)
    ready = threading.Event()
    box = {}

    def run():
        box["positions"] = place_in_browser(photos, None, open_browser=False,
                                            on_ready=lambda url: (box.update(url=url), ready.set()))

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    assert ready.wait(10)

    page = urllib.request.urlopen(box["url"]).read().decode()
    assert "De onde foi tirada cada foto?" in page and "p90.png" in page

    def post(payload):
        req = urllib.request.Request(box["url"] + "submit", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req).status

    with pytest.raises(urllib.error.HTTPError):  # one photo missing
        post({"positions": [{"index": 0, "azimuth": 0}]})
    assert worker.is_alive()
    good = [{"index": 0, "azimuth": 0}, {"index": 1, "azimuth": 85}, {"index": 2, "azimuth": -170}]
    assert post({"positions": good}) == 200
    worker.join(10)
    assert box["positions"] == {0: 0.0, 1: 85.0, 2: -170.0}


def test_placement_page_flags_unmatched_photos(tmp_path):
    photos = three_photos(tmp_path)
    reg = register_views([p.profile for p in photos])
    page = placement_page(photos, reg)
    assert '"placed": false' in page and "Foto de refer" in page


def test_cli_stops_when_positions_are_unknown(tmp_path, capsys):
    """No match and no one to ask: stop, and say how to supply the positions."""
    a = save_photo(tmp_path / "a.png", 0, sediment=0.25)
    b = save_photo(tmp_path / "b.png", 90, sediment=0.25)
    code = main([str(a), str(b), "--diameter", "20", "--height", "10", "--out", str(tmp_path / "out")])
    assert code == 3
    assert "--place browser" in capsys.readouterr().err
    assert not (tmp_path / "out" / REPORT_FILE).exists()


def test_cli_uses_matched_positions(tmp_path):
    import json

    a = save_photo(tmp_path / "a.png", 0, **PATTERNED)
    b = save_photo(tmp_path / "b.png", 60, **PATTERNED)
    out = tmp_path / "out"
    assert main([str(a), str(b), "--diameter", "20", "--height", "10", "--out", str(out)]) == 0
    photos = json.loads((out / RESULTS_FILE).read_text())["photos"]
    assert photos[1]["camera_azimuth_deg"] == pytest.approx(60, abs=4)
    assert photos[1]["camera_azimuth_source"] == "encaixada pelo padrão da parede"
    assert "Posições da câmera" in (out / REPORT_FILE).read_text(encoding="utf-8")


def test_cli_asks_in_the_terminal(tmp_path, monkeypatch):
    import json

    a = save_photo(tmp_path / "a.png", 0, sediment=0.25)
    b = save_photo(tmp_path / "b.png", 90, sediment=0.25)
    monkeypatch.setattr("builtins.input", lambda prompt="": "90")
    out = tmp_path / "out"
    code = main([str(a), str(b), "--diameter", "20", "--height", "10", "--place", "terminal", "--out", str(out)])
    assert code == 0
    photos = json.loads((out / RESULTS_FILE).read_text())["photos"]
    assert photos[1]["camera_azimuth_deg"] == 90
    assert photos[1]["camera_azimuth_source"] == "posicionada à mão"
    assert json.loads((out / RESULTS_FILE).read_text())["tank"]["wall_measured_deg"] > 150


# ---- palettes and montages -------------------------------------------------

@pytest.mark.parametrize("palette", ["white-hot", "black-hot", "rainbow", "jet", "lava", "ironbow"])
def test_palette_round_trip(palette):
    thermal = render_tank(sediment=0.25, noise=0.0)
    recovered, info = to_thermal(colourise(thermal, palette))
    assert info["palette"] == palette
    assert np.abs(recovered - thermal).mean() < 0.02


def test_montage_is_split_into_frames():
    frame = colourise(render_tank(width=200, height=150))
    gutter = np.full((150, 6, 3), 255, np.uint8)
    montage = np.hstack([gutter, frame, gutter, frame, gutter, frame, gutter])
    montage = cv2.copyMakeBorder(montage, 10, 10, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    boxes = split_panels(montage)
    assert len(boxes) == 3
    assert all(x1 - x0 == 200 and y1 - y0 == 150 for x0, y0, x1, y1 in boxes)


def test_montage_with_thin_dark_gutters():
    """Small exports have gutters a pixel or two wide, in the colour of the sky."""
    frame = colourise(render_tank(width=130, height=110))
    gutter = np.zeros((110, 2, 3), np.uint8)
    montage = np.hstack([frame, gutter, frame, gutter, frame, gutter, frame])
    boxes = split_panels(montage)
    assert len(boxes) == 4
    assert all(abs((x1 - x0) - 130) <= 3 for x0, _, x1, _ in boxes)


def test_greyscale_polarity_follows_the_colour_frames(tmp_path):
    """With no cold sky to go by, a colour frame says which grey frame is white-hot."""
    thermal = render_tank(sediment=0.25, sky_temp=0.55, ground_temp=0.2)
    gutter = np.full((thermal.shape[0], 6, 3), 255, np.uint8)
    montage = np.hstack([gutter] + [f for pal in ("white-hot", "black-hot", "lava") for f in (colourise(thermal, pal), gutter)])
    path = tmp_path / "montage.png"
    cv2.imwrite(str(path), montage)
    photo = analyse_photo(path)
    assert [p.palette["palette"] for p in photo.panels] == ["white-hot", "black-hot", "lava"]


def test_plain_photo_is_one_frame():
    assert len(split_panels(colourise(render_tank()))) == 1


# ---- tank model ------------------------------------------------------------

def test_level_bed_volume():
    model = TankModel(diameter=20, height=10, fill_height=10,
                      wall_height=np.full(N_BINS, 2.5), measured=np.ones(N_BINS, bool))
    s = model.summary()
    assert s["sediment_volume_m3"] == pytest.approx(np.pi * 100 * 2.5, rel=1e-3)
    assert s["sediment_pct_of_contents"] == pytest.approx(25.0, abs=0.1)
    assert s["liquid_pct_of_contents"] == pytest.approx(75.0, abs=0.1)


def test_tilted_bed_volume_matches_mean_wall_height():
    wall = 2.0 + 1.0 * np.cos(np.radians(np.arange(N_BINS)))
    model = TankModel(diameter=20, height=10, fill_height=10, wall_height=wall, measured=np.ones(N_BINS, bool))
    assert model.sediment_volume == pytest.approx(np.pi * 100 * 2.0, rel=5e-3)
    # the bed is a tilted plane: full height at angle 0, lowest opposite
    assert model.bed_height(10.0, 0.0) == pytest.approx(3.0, abs=0.01)
    assert model.bed_height(0.0, 0.0) == pytest.approx(2.0, abs=0.01)


def test_partial_fill_changes_the_share():
    model = TankModel(diameter=20, height=10, fill_height=5,
                      wall_height=np.full(N_BINS, 2.5), measured=np.ones(N_BINS, bool))
    assert model.summary()["sediment_pct_of_contents"] == pytest.approx(50.0, abs=0.1)


def test_meshes_are_well_formed(tmp_path):
    wall = 2.0 + 0.5 * np.sin(np.radians(np.arange(N_BINS)))
    model = TankModel(diameter=12, height=8, fill_height=7, wall_height=wall, measured=np.ones(N_BINS, bool))
    for mesh in model.meshes():
        assert mesh.faces.min() >= 0 and mesh.faces.max() < len(mesh.vertices)
        assert np.isfinite(mesh.vertices).all()
    model.write_obj(tmp_path / "tank.obj")
    text = (tmp_path / "tank.obj").read_text()
    assert "o sedimento" in text and "o liquido" in text and "o costado" in text


# ---- end to end ------------------------------------------------------------

def test_cli_writes_report(tmp_path):
    photo = tmp_path / "tank.png"
    cv2.imwrite(str(photo), colourise(render_tank(sediment=0.25), "lava"))
    out = tmp_path / "out"
    code = main([str(photo), "--diameter", "20", "--height", "10", "--distance", "22", "--out", str(out)])
    assert code == 0
    for name in (REPORT_FILE, RESULTS_FILE, MODEL_FILE, MODEL_PAGE, "linhas_1_tank.png"):
        assert (out / name).stat().st_size > 0
    import json

    tank = json.loads((out / RESULTS_FILE).read_text())["tank"]
    assert tank["sediment_pct_of_contents"] == pytest.approx(25.0, abs=1.5)


@pytest.mark.parametrize("name, expected", [("tank_view1_montage.webp", 0.216), ("tank_view2_montage.webp", 0.279)])
def test_example_photos(name, expected):
    """The four palettes of each example show one scene, so they must agree."""
    photo = analyse_photo(EXAMPLES / name)
    values = [p.fraction for p in photo.panels]
    assert all(p.ok for p in photo.panels)
    assert [p.palette["palette"] for p in photo.panels] == ["white-hot", "black-hot", "rainbow", "lava"]
    assert max(values) - min(values) < 0.02
    assert photo.fraction == pytest.approx(expected, abs=0.015)


def test_build_model_from_example():
    photo = analyse_photo(EXAMPLES / "tank_view1_montage.webp", diameter=18, height=9)
    model = build_model([photo], diameter=18, height=9)
    s = model.summary()
    assert 18 < s["sediment_pct_of_contents"] < 25
    assert s["sediment_pct_of_contents"] + s["liquid_pct_of_contents"] == pytest.approx(100, abs=0.11)


# ---- asking for what the app cannot work out --------------------------------

def busy_montage(tmp_path, frames=3):
    """A montage the automatic splitter cannot split: frames touch, with no gutter."""
    thermal = render_tank(width=200, height=150, sediment=0.25)
    path = tmp_path / "montage.png"
    cv2.imwrite(str(path), np.hstack([colourise(thermal, pal) for pal in ("white-hot", "lava", "rainbow")[:frames]]))
    return path, thermal


def test_grid_given_by_the_person_splits_the_file(tmp_path):
    path, _ = busy_montage(tmp_path)
    assert len(load_panels(path)) == 1  # the app alone sees one picture
    panels = load_panels(path, grid=(3, 1))
    assert [p.image.shape[1] for p in panels] == [200, 200, 200]


def test_grid_boxes_drop_gutter_strips():
    frame = colourise(render_tank(width=200, height=150))
    gutter = np.full((150, 6, 3), 255, np.uint8)
    montage = np.hstack([frame, gutter, frame])  # 406 wide: each equal cell holds half the gutter
    boxes = [b for b, _ in grid_boxes(montage, 2, 1)]
    assert boxes[0][2] <= 200 and boxes[1][0] >= 206


def test_unreadable_file_is_flagged_and_marks_fix_it(tmp_path):
    path, thermal = busy_montage(tmp_path)
    photo = analyse_photo(path)
    assert needs_help(photo)  # three palettes read as one picture

    det = detect_wall(thermal)
    cols = det.x[[0, len(det.x) // 2, -1]]
    line = lambda ys, shift=0.0: [(float(x), float(np.interp(x, det.x, ys)) + shift) for x in cols]
    marks = {"grid": (3, 1), "palette": "auto", "top": line(det.top), "base": line(det.bottom),
             "sediment": line(det.interface, 4.0)}
    fixed = analyse_photo(path, apply_marks(PhotoOptions(), marks))
    assert [p.palette["palette"] for p in fixed.panels] == ["white-hot", "lava", "rainbow"]
    assert all(p.ok for p in fixed.panels)
    assert fixed.fraction == pytest.approx(0.25, abs=0.02)
    assert not needs_help(fixed)


def test_good_photo_needs_no_help():
    assert needs_help(analyse_photo(EXAMPLES / "tank_view1_montage.webp")) == []
    assert needs_help(analyse_photo(EXAMPLES / "tank_view2_montage.webp")) == []


def test_example_with_buildings_behind_the_tank_is_flagged():
    assert needs_help(analyse_photo(EXAMPLES / "caldo_clarificado_example.png"))


def test_parse_marks_rejects_bad_answers():
    good = {"photos": [{"index": 0, "cols": 4, "rows": 1, "palette": "auto",
                        "lines": {"top": [[1, 2]], "sediment": [[5, 9], [1, 9]], "base": []}}]}
    parsed = parse_marks(good, {0})
    assert parsed[0]["grid"] == (4, 1) and parsed[0]["sediment"] == [(1.0, 9.0), (5.0, 9.0)]
    with pytest.raises(ValueError):
        parse_marks({"photos": [dict(good["photos"][0], cols=0)]}, {0})
    with pytest.raises(ValueError):
        parse_marks({"photos": [dict(good["photos"][0], palette="sepia")]}, {0})
    with pytest.raises(ValueError):
        parse_marks(good, {0, 1})


def post_when_open(monkeypatch, payload_for):
    """Stand in for the person: when the app opens a page, post an answer to it."""
    import json
    import threading
    import urllib.request

    def fake_open(url):
        def answer():
            page = urllib.request.urlopen(url).read().decode()
            req = urllib.request.Request(url + "submit", data=json.dumps(payload_for(page)).encode(),
                                         headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req)

        threading.Thread(target=answer, daemon=True).start()
        return True

    monkeypatch.setattr("tank_sediment.webform.webbrowser.open", fake_open)


def test_marking_page_round_trip(tmp_path, monkeypatch):
    path, _ = busy_montage(tmp_path)
    photo = analyse_photo(path)
    seen = {}

    def payload(page):
        seen["page"] = page
        return {"photos": [{"index": 0, "cols": 3, "rows": 1, "palette": "auto",
                            "lines": {"top": [], "sediment": [], "base": []}}]}

    post_when_open(monkeypatch, payload)
    marks = mark_in_browser([photo], {0: ["test"]})
    assert marks[0]["grid"] == (3, 1)
    assert "Quantas imagens há neste arquivo?" in seen["page"] and "montage.png" in seen["page"]


def test_cli_asks_for_marks_and_then_reads_the_file(tmp_path, monkeypatch):
    import json

    path, thermal = busy_montage(tmp_path)
    det = detect_wall(thermal)
    cols = det.x[[0, len(det.x) // 2, -1]]
    pts = lambda ys, shift=0.0: [[float(x), float(np.interp(x, det.x, ys)) + shift] for x in cols]
    post_when_open(monkeypatch, lambda page: {"photos": [{
        "index": 0, "cols": 3, "rows": 1, "palette": "auto",
        "lines": {"top": pts(det.top), "sediment": pts(det.interface, -3.0), "base": pts(det.bottom)}}]})
    out = tmp_path / "out"
    code = main([str(path), "--diameter", "20", "--height", "10", "--out", str(out)], interactive=True)
    assert code == 0
    result = json.loads((out / RESULTS_FILE).read_text())
    assert len(result["photos"][0]["frames"]) == 3
    assert result["tank"]["sediment_pct_of_contents"] == pytest.approx(25.0, abs=2.0)


def test_cli_asks_for_missing_tank_size(tmp_path, monkeypatch):
    import json

    photo = tmp_path / "tank.png"
    cv2.imwrite(str(photo), colourise(render_tank(sediment=0.25)))
    answers = iter(["vinte", "20", "10"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    out = tmp_path / "out"
    assert main([str(photo), "--out", str(out), "--mark", "never"], interactive=True) == 0
    tank = json.loads((out / RESULTS_FILE).read_text())["tank"]
    assert (tank["diameter_m"], tank["shell_height_m"]) == (20, 10)


def test_cli_without_arguments_and_no_one_to_ask(capsys):
    with pytest.raises(SystemExit):
        main([], interactive=False)
    assert "faltam: fotos" in capsys.readouterr().err


def test_no_photos_named_opens_the_browser_app(monkeypatch):
    started = []
    monkeypatch.setattr("tank_sediment.webapp.run_app", lambda **kw: started.append(kw))
    assert main([], interactive=True) == 0
    assert main(["--open-report"], interactive=True) == 0  # what run.bat passes on a double-click
    assert main(["--gui", "--port", "9001"], interactive=False) == 0
    assert [k["port"] for k in started] == [8765, 8765, 9001]


# ---- the browser app -------------------------------------------------------

class Browser:
    """Talks to the app the way its pages do."""

    def __init__(self, tmp_path):
        import threading

        from tank_sediment.webapp import TankApp, make_server

        self.app = TankApp(tmp_path / "results")
        self.server = make_server(self.app)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def get(self, path):
        import urllib.request

        with urllib.request.urlopen(self.url + path) as res:
            return res.status, res.geturl()[len(self.url):], res.read()

    def post(self, path, payload):
        import json
        import urllib.error
        import urllib.request

        req = urllib.request.Request(self.url + path, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as res:
                return res.status, json.loads(res.read())
        except urllib.error.HTTPError as err:
            return err.code, err.read().decode()

    @staticmethod
    def upload(path):
        import base64

        return {"name": path.name, "data": base64.b64encode(path.read_bytes()).decode()}


@pytest.fixture
def browser(tmp_path):
    b = Browser(tmp_path)
    yield b
    b.close()


def test_app_reads_a_clear_photo_straight_through(browser, tmp_path):
    import json

    photo = save_photo(tmp_path / "tank.png", 0, sediment=0.25)
    assert "Solte as fotos aqui".encode() in browser.get("/")[2]
    code, reply = browser.post("/api/start", {"diameter": 20, "height": 10, "fill_height": "", "photos": [browser.upload(photo)]})
    assert (code, reply["next"]) == (200, "/result")
    assert "Sedimento 2".encode() in browser.get("/result")[2]
    assert browser.get("/files/" + REPORT_FILE)[0] == 200
    tank = json.loads(browser.get("/files/" + RESULTS_FILE)[2])["tank"]
    assert tank["sediment_pct_of_contents"] == pytest.approx(25.0, abs=1.5)
    assert browser.get("/mark")[1] == "/result"  # a stale page leads back to where the person is


def test_app_asks_for_marks_then_shows_the_result(browser, tmp_path):
    path, thermal = busy_montage(tmp_path)
    code, reply = browser.post("/api/start", {"diameter": 20, "height": 10, "photos": [browser.upload(path)]})
    assert reply["next"] == "/mark"
    assert "Quantas imagens há neste arquivo?".encode() in browser.get("/mark")[2]
    det = detect_wall(thermal)
    cols = det.x[[0, len(det.x) // 2, -1]]
    pts = lambda ys: [[float(x), float(np.interp(x, det.x, ys))] for x in cols]
    marks = {"photos": [{"index": 0, "cols": 3, "rows": 1, "palette": "auto",
                         "lines": {"top": pts(det.top), "sediment": pts(det.interface), "base": pts(det.bottom)}}]}
    code, reply = browser.post("/submit", marks)
    assert (code, reply["next"]) == (200, "/result")
    assert browser.app.summary["sediment_pct_of_contents"] == pytest.approx(25.0, abs=2.0)


def test_app_asks_where_the_photos_were_taken(browser, tmp_path):
    import json

    a = save_photo(tmp_path / "a.png", 0, sediment=0.25)
    b = save_photo(tmp_path / "b.png", 90, sediment=0.25)
    code, reply = browser.post("/api/start", {"diameter": 20, "height": 10, "photos": [browser.upload(a), browser.upload(b)]})
    assert reply["next"] == "/place"
    assert "De onde foi tirada cada foto?".encode() in browser.get("/place")[2]
    assert browser.post("/submit", {"positions": [{"index": 0, "azimuth": 0}]})[0] == 400  # one camera missing
    code, reply = browser.post("/submit", {"positions": [{"index": 0, "azimuth": 0}, {"index": 1, "azimuth": 90}]})
    assert reply["next"] == "/result"
    photos = json.loads(browser.get("/files/" + RESULTS_FILE)[2])["photos"]
    assert (photos[1]["camera_azimuth_deg"], photos[1]["camera_azimuth_source"]) == (90, "posicionada à mão")


def test_app_refuses_bad_input_with_a_plain_message(browser, tmp_path):
    import urllib.error

    photo = save_photo(tmp_path / "tank.png", 0, sediment=0.25)
    assert browser.post("/api/start", {"diameter": 20, "height": 10, "photos": []}) == (400, "Adicione pelo menos uma foto.")
    assert browser.post("/api/start", {"diameter": 0, "height": 10, "photos": [browser.upload(photo)]})[0] == 400
    notes = tmp_path / "notes.txt"
    notes.write_text("not a picture")
    code, text = browser.post("/api/start", {"diameter": 20, "height": 10, "photos": [browser.upload(notes)]})
    assert code == 400 and "notes.txt não é uma imagem" in text
    with pytest.raises(urllib.error.HTTPError):
        browser.get("/files/..%2Fsecret")
    assert browser.get("/result")[1] == "/"  # nothing analysed yet


# ---- self-update -----------------------------------------------------------

def git(cwd, *args):
    import subprocess

    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@example.com", "GIT_CONFIG_GLOBAL": "/dev/null", "PATH": __import__("os").environ["PATH"]}
    return subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True, env=env).stdout.strip()


@pytest.fixture
def repos(tmp_path):
    """A shared repository, the developer's clone and the user's clone."""
    origin, dev, user = tmp_path / "origin.git", tmp_path / "dev", tmp_path / "user"
    git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    git(tmp_path, "clone", "-q", str(origin), str(dev))
    (dev / "requirements.txt").write_text("numpy\n")
    (dev / "app.py").write_text("print(1)\n")
    git(dev, "add", "-A")
    git(dev, "commit", "-q", "-m", "first version")
    git(dev, "push", "-q", "-u", "origin", "HEAD:main")
    git(tmp_path, "clone", "-q", str(origin), str(user))
    return dev, user


def publish(dev, name, text, message):
    (dev / name).write_text(text)
    git(dev, "add", "-A")
    git(dev, "commit", "-q", "-m", message)
    git(dev, "push", "-q", "origin", "HEAD:main")


def test_update_pulls_new_commits(repos):
    dev, user = repos
    assert pull_updates(user)["status"] == "current"
    publish(dev, "app.py", "print(2)\n", "read thin gutters")
    publish(dev, "requirements.txt", "numpy\nplotly\n", "add plotly")
    result = pull_updates(user)
    assert result["status"] == "updated"
    assert result["summary"] == ["add plotly", "read thin gutters"]
    assert result["requirements_changed"]
    assert (user / "app.py").read_text() == "print(2)\n"
    assert pull_updates(user)["status"] == "current"


def test_update_leaves_local_edits_alone(repos):
    dev, user = repos
    (user / "app.py").write_text("print('my edit')\n")
    publish(dev, "app.py", "print(2)\n", "new version")
    result = pull_updates(user)
    assert result["status"] == "skipped" and result["warn"] and "editados" in result["reason"]
    assert (user / "app.py").read_text() == "print('my edit')\n"


def test_update_skips_a_plain_folder_and_an_unreachable_repository(repos, tmp_path):
    dev, user = repos
    assert pull_updates(tmp_path)["status"] == "skipped"  # not a clone
    git(user, "remote", "set-url", "origin", str(tmp_path / "gone.git"))
    assert pull_updates(user)["status"] == "skipped"  # remote gone: the app must still start


# ---- fill line of a tank that is not full -----------------------------------

@pytest.mark.parametrize("fill, sediment", [(0.7, 0.25), (0.85, 0.15), (0.5, 0.30)])
def test_fill_line_is_found_on_a_tank_that_is_not_full(fill, sediment):
    det = detect_wall(render_tank(sediment=sediment, fill=fill))
    assert det.liquid_level == pytest.approx(fill, abs=0.02)
    assert np.median(det.fraction[det.valid]) == pytest.approx(sediment, abs=0.02)
    assert "linha de nível encontrada acima da linha de sedimento" in det.notes


def test_fill_line_with_liquid_colder_than_the_wall_above():
    det = detect_wall(render_tank(sediment=0.2, fill=0.6, liquid_temp=0.35, sediment_temp=0.6, vapour_temp=0.62))
    assert det.liquid_level == pytest.approx(0.6, abs=0.02)
    assert np.median(det.fraction[det.valid]) == pytest.approx(0.2, abs=0.02)


@pytest.mark.parametrize("kw", [dict(sediment=0.25), dict(sediment=0.25, liquid_temp=0.55, sediment_temp=0.85),
                                dict(sediment=0.2, yaw_deg=14), dict(sediment=0.6)])
def test_full_tank_shows_no_fill_line(kw):
    assert detect_wall(render_tank(**kw)).liquid_level is None


def test_example_photos_show_no_fill_line():
    for name in ("tank_view1_montage.webp", "tank_view2_montage.webp"):
        assert analyse_photo(EXAMPLES / name).liquid_level is None


def test_model_of_a_tank_that_is_not_full(tmp_path):
    path = save_photo(tmp_path / "partial.png", 0, sediment=0.25, fill=0.7)
    photo = analyse_photo(path, diameter=20, height=10)
    assert photo.liquid_level == pytest.approx(0.7, abs=0.02)
    assert not needs_help(photo)
    s = build_model([photo], diameter=20, height=10).summary()
    assert s["fill_height_m"] == pytest.approx(7.0, abs=0.2)
    assert s["sediment_pct_of_contents"] == pytest.approx(100 * 0.25 / 0.7, abs=3)
    # a level typed by the person wins over the photo
    assert build_model([photo], diameter=20, height=10, fill_height=9).summary()["fill_height_m"] == 9


def test_a_high_single_line_is_flagged_as_a_possible_fill_line(tmp_path):
    """Liquid to 60% and no sediment: one line on the wall, and it is the fill line."""
    photo = analyse_photo(save_photo(tmp_path / "clean.png", 0, sediment=0.0, fill=0.6))
    assert any("linha de nível" in reason for reason in needs_help(photo))


def test_fill_line_marked_by_hand(tmp_path):
    thermal = render_tank(sediment=0.25, fill=0.7)
    det = detect_wall(thermal)
    path = tmp_path / "tank.png"
    cv2.imwrite(str(path), colourise(thermal))
    _, top_trim, _, _ = split_panels(cv2.imread(str(path)))[0]
    cols = det.x[[0, len(det.x) // 2, -1]]
    # marks from the page count from the corner of the grid cell, here the whole file
    line = lambda ys, shift=0.0: [(float(x), float(np.interp(x, det.x, ys)) + shift) for x in cols]
    marks = {"grid": (1, 1), "palette": "white-hot", "top": line(det.top), "base": line(det.bottom),
             "sediment": line(det.interface, 4.0), "fill": line(det.upper_lines[-1], -4.0)}
    photo = analyse_photo(path, apply_marks(PhotoOptions(), marks))
    assert "linha de nível marcada à mão, ajustada ao degrau de temperatura mais próximo" in photo.panels[0].detection.notes
    assert photo.liquid_level == pytest.approx(0.7, abs=0.02)
    assert photo.fraction == pytest.approx(0.25, abs=0.02)

    # only the fill line given: the app finds the sediment line below it
    trimmed = [(x, y - top_trim) for x, y in marks["fill"]]  # without a grid, points count from the trimmed frame
    only_fill = analyse_photo(path, PhotoOptions(palette="white-hot", fill_line=trimmed))
    assert only_fill.liquid_level == pytest.approx(0.7, abs=0.02)
    assert only_fill.fraction == pytest.approx(0.25, abs=0.02)


def test_marks_carry_the_fill_line():
    body = {"photos": [{"index": 0, "cols": 1, "rows": 1, "palette": "auto",
                        "lines": {"top": [], "fill": [[90, 40], [10, 41]], "sediment": [[10, 80], [90, 80]], "base": []}}]}
    parsed = parse_marks(body, {0})
    assert parsed[0]["fill"] == [(10.0, 41.0), (90.0, 40.0)]
    assert apply_marks(PhotoOptions(), parsed[0]).fill_line == [(10.0, 41.0), (90.0, 40.0)]
    assert "Linha de nível" in marking_page([], {})


def test_app_reports_how_full_the_tank_is(browser, tmp_path):
    import json

    photo = save_photo(tmp_path / "partial.png", 0, sediment=0.25, fill=0.7)
    code, reply = browser.post("/api/start", {"diameter": 20, "height": 10, "fill_height": "", "photos": [browser.upload(photo)]})
    assert (code, reply["next"]) == (200, "/result")
    assert "Tanque cheio até 70%".encode() in browser.get("/result")[2]
    tank = json.loads(browser.get("/files/" + RESULTS_FILE)[2])["tank"]
    assert tank["fill_pct_of_shell_height"] == pytest.approx(70, abs=2)
    assert "linha de nível lida nas fotos".encode() in browser.get("/files/" + REPORT_FILE)[2]
