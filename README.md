# Tank sediment analyzer

Reads infrared photos of a vertical cylindrical tank, traces the line between settled sediment and liquid on the tank wall, and reports the share of each. Give it the tank's diameter and shell height and it builds a 3D model of the tank with the sediment bed inside.

## Install

```bash
git clone https://github.com/dhwmyvk9tb-bit/tank-sediment.git
cd tank-sediment
pip install -r requirements.txt
```

Python 3.10 or newer. The three dependencies are NumPy, OpenCV and Plotly.

**Windows:** after the clone, double-click `install.bat` once. It sets the app up and puts a "Tank Sediment" shortcut on your desktop. (`create_shortcut.bat` makes the shortcut again if you lose it.)

## The app in your browser

Double-click the "Tank Sediment" shortcut, or `run.bat`. A black window opens and stays open while the app runs, and your browser shows the app:

1. Drop the photos on the page, or click to choose them. Use one file for each spot you photographed the tank from.
2. Type the tank diameter and shell height. The page remembers them for next time.
3. Press **Analisar** (Analyse).

If the app cannot read a photo, the next page asks how many pictures the file holds and where the rim, sediment line and base are. With several photos it asks where each was taken, unless it can match them itself. The last page shows the report, with buttons to start a new analysis, download the 3D model and open the folder with the files. Each analysis goes into its own folder under `resultados`.

Close the black window to stop the app. The photos stay on your computer: the page talks only to a server on this machine.

Without the shortcut, `python -m tank_sediment` with no arguments opens the same page, and so does `--gui`. Dragging photos onto `run.bat` skips the page and runs the command-line flow on those files.

## Updates

A copy made with `git clone` updates itself. Each start, the app asks the repository for newer commits, pulls them, installs new requirements if the list changed, and restarts on the new code. It skips the update, and starts as usual, if there is no network, if Git is missing, or if you edited files in the folder. `--no-update` turns the check off for one run.

A copy unpacked from a zip has no Git folder and cannot update itself.

## If the app cannot read a photo

The app asks. It opens a page in your browser with two questions for each photo it does not trust:

1. **How many pictures are in this file?** Thermal exports often place one scene side by side in several palettes. Set the count across and down until the yellow lines fall between the pictures.
2. **Where are the tank's limits?** On the first picture, click along the rim, along the sediment line and along the base. Drag a point to move it.

Press "Usar estas marcações" (Use these marks) and the analysis goes on with your answers. The app snaps your sediment line to the nearest temperature step. If no step lies near it, the app uses the line as you drew it, so you get a result either way.

The app asks on its own if a file gives no reading, if the pictures in a file disagree by more than 3 points, or if it is unsure where the rim or base is. `--mark always` opens the page for every photo, and `--mark never` turns it off.

## Run it

```bash
python -m tank_sediment examples/tank_view2_montage.webp --diameter 18 --height 9 --out output/view2
```

```
examples/tank_view2_montage.webp
  frame 1 [white-hot]: sediment  27.2% of shell height   line contrast 12x noise
  frame 2 [black-hot]: sediment  27.8% of shell height   line contrast 14x noise
      note: only 50% of columns agree on the tank base. Check the overlay and consider --bottom-line
  frame 3 [rainbow]: sediment  27.3% of shell height   line contrast 13x noise
  frame 4 [lava]: sediment  28.2% of shell height   line contrast 15x noise
  combined: sediment  27.3% of shell height (frames differ by ±0.4 points)

Tank contents
  liquid surface at 9.00 m (tank taken as full, set --fill-height to change)
  sediment   26.7%        610.9 m3
  liquid     73.3%       1679.3 m3
  sediment height at the wall: mean 2.40 m, range 1.56 to 3.28 m
  wall seen in photos: 122 of 360 degrees
```

The 18 m and 9 m in this example are placeholders. Use your tank's real dimensions.

The output folder holds:

| File | Content |
|---|---|
| `relatorio.html` | Percentages, volumes, the 3D model, the wall profile and the detection overlays, in one page that opens offline |
| `linhas_N_<photo>.png` | Each photo with the shell top (green), fill line (light blue), sediment line (red) and shell base (blue) drawn on it |
| `modelo_tanque.html` | The interactive 3D model on its own |
| `modelo_tanque.obj` + `.mtl` | The same model as a mesh for CAD or Blender, in metres |
| `resultados.json` | Every number, including the sediment height for each degree of wall |

## Several photos of one tank

One photo covers a third of the wall at best. Give the app several photos of the same tank and it merges them into one model:

```bash
python -m tank_sediment close_up.jpg distant.jpg --diameter 18 --height 9
```

The app has to know where each photo was taken. It gets that in three steps, and stops at the first one that works:

1. **You say so.** `--azimuth 0 -45` gives the camera positions in degrees. The angle is counter-clockwise seen from above, so a positive angle means you walked to your right as you face the tank. Pick any direction for 0.
2. **The app matches the photos.** Photos that share a stretch of wall show the same paint patches and plate marks there, and the same sediment line. The app slides one photo's strip of wall around the tank against the others and looks for the position where the shared stretch agrees. It accepts a match only if the agreement is strong, covers 40° of wall or more, and beats every other position by a clear margin.
3. **The app asks you.** If no match is clear, it opens a page in your browser with a top-down plan of the tank. Drag each numbered camera to the spot you stood on. A shaded strip inside the tank shows the sediment each photo sees, and a line under the plan reports how well overlapping photos agree. Press "Usar estas posições" (Use these positions) and the analysis finishes in the terminal.

```
Camera positions
  photo 2: no clear match. Best guess -26 degrees (wall pattern agreement 0.74 over 36 degrees of shared wall, ...)

  Place the cameras on the plan: http://127.0.0.1:8765/
  Waiting for you to press 'Use these positions'. Ctrl+C cancels. No browser here? Use --place terminal.
```

`--place browser` opens the plan even if the match is clear, so you can check it. `--place terminal` asks typed questions instead ("how far round the tank did you walk: 90, -45, 45 left, 180"). With no terminal attached, such as a scheduled job, the app stops with exit code 3 and tells you to pass `--azimuth`.

Each run prints the line to reuse its positions, for example `--azimuth 0 -45`, and the report shows the plan with every camera on it.

`--distance` is the distance from the camera to the nearest point of the wall, in metres. It takes one value for all photos or one per photo.

The example files are montages of one frame in four palettes. The app splits a montage into its frames, reads each, and takes the median, so the spread between palettes doubles as a repeatability check.

## Options

| Option | Purpose |
|---|---|
| `--diameter`, `--height` | Tank diameter and shell height in metres (required) |
| `--fill-height` | Liquid surface above the floor in metres. Default: read from the fill line in the photos, or a full tank if no fill line shows |
| `--azimuth` | Camera position around the tank, degrees, one per photo. Leave it out and the app matches the photos or asks you |
| `--place` | `auto` (match, ask only if unclear), `browser` (always ask on the plan page), `terminal` (always ask typed questions) |
| `--place-port` | Port for the placement page. Default: any free port |
| `--distance` | Camera to wall distance, metres. Sharpens the mapping of image columns to wall angle |
| `--pitch`, `--vfov` | Camera tilt (positive when aimed up) and vertical field of view. Turns on keystone correction |
| `--palette` | `auto`, `white-hot`, `black-hot`, `rainbow`, `jet`, `lava`, `magma`, `plasma`, `hot`, `ironbow` |
| `--panel` | Frame of a montage to use: `all` or an index from 0 |
| `--crop x0,y0,x1,y1` | Analyse one box of each file, to cut away scale bars or logos |
| `--min-contrast` | Smallest temperature step treated as a line, as a share of the image range. Default 0.08 |
| `--fill-line` | Rough liquid surface on the wall as `"x,y;x,y"`, for a tank that is not full. The app snaps it to the nearest temperature step and looks for the sediment line below it |
| `--skip-lines N` | Thermal lines above the sediment line to ignore, for walls with extra bands. The last skipped line counts as the fill line |
| `--gui`, `--port` | Open the app as a page in the browser, on the given port (default 8765) |
| `--mark` | `auto` (ask on a browser page only for photos the app cannot read), `always`, `never` |
| `--no-update` | Skip the check for a newer version |
| `--open-report` | Open the report in the browser at the end |
| `--sediment-line` | Rough sediment line, from one side of the wall to the other, as `"x,y;x,y"`. The app snaps it to the nearest temperature step. Use it when the wall shows several bands |
| `--top-line`, `--bottom-line` | Shell top or base as `"x,y;x,y;x,y"` for photos where detection misses them, for example when buildings and pipes sit behind the rim instead of sky |
| `--plotly-cdn` | Smaller HTML files that need a connection to open |

## Giving the limits on the command line

The detector looks for sky behind the rim, one clear temperature step on the wall, and the tank base. A tank in a plant, with pipes and buildings behind it and several bands on the wall, can defeat all three. The marking page above is the easy route. For scripts and scheduled jobs, pass the same lines as options. All coordinates are pixels of the frame, counted from its top-left corner. The run prints each frame's position in the file (`x 134-267, y 0-111`). In Paint, subtract that corner from the pixel position Paint shows. A montage's frames show one scene, so one set of points fits every frame.

```powershell
python -m tank_sediment caldo_clarificado.png --diameter 18 --height 9 `
    --top-line "32,17;70,12;108,15" `
    --bottom-line "32,80;70,82;108,80" `
    --sediment-line "32,74;108,74" `
    --out output\caldo
```

Check the overlay afterwards. The red line has to sit on the step you meant, and the green and blue lines on the rim and the foot of the wall. When the wall has a thin stripe above the main step, the first step below the rim is the stripe. `--sediment-line` tells the app to read the main step.

## Taking photos that measure well

- Keep the rim and the base of the tank in the frame, with sky behind the rim.
- Hold the camera level. A camera tilted up by 18° at close range reads a 30% bed as 40%. If you must tilt, pass `--pitch` and `--vfov`.
- Export white-hot greyscale if the camera allows it. Colour palettes work, with a little more noise.
- Keep scale bars, crosshairs and logos off the tank wall, or cut them away with `--crop`.
- Shoot a few hours after the tank has started to warm or cool. Sediment and liquid change temperature at different rates, and that difference draws the line.

## Tanks that are not full

The wall above the liquid holds no liquid behind it, so it sits at a different temperature and a second line shows: the fill line. The app looks for it on every photo.

- **Two lines on the wall.** The upper one is the fill line and the lower one the sediment line. The app confirms this with the tank's side outline, which carries on below a line on the wall and stops at the tank base. The overlay draws the fill line in light blue, and the report shows how full the tank is. Sediment and liquid shares then refer to the contents below the fill line.
- **Cannot tell.** If the outline cannot be checked, or the only line sits above half the shell height, the app asks. The marking page has a **Linha de nível** (fill line) tool next to rim, sediment line and base. Leave it empty for a full tank.
- **You know the level.** Type it in the "Nível do líquido" (liquid level) field of the browser app, or pass `--fill-height`. A typed level wins over the photos.

A tank that is not full and holds no sediment shows one line only, and so does a full tank with sediment. The app cannot tell these apart from one line, which is why a high single line triggers the question.

## Method

1. **Palette to heat.** `palette.py` matches every pixel to its place on the camera palette and returns one number per pixel, 0 cold to 1 hot. It picks the palette by trying each known one and keeping the best fit.
2. **Shell top.** The sky is the coldest region of an outdoor thermal image. Otsu thresholding separates it, a morphological opening removes railings and poles, and the upper edge of the remaining warm body is the shell top.
3. **Sediment line.** A step filter compares the mean temperature of a strip above each pixel with a strip below. Going down each column from the shell top, the first strong step is a candidate. Candidates that join into a smooth chain across the wall form the line, gaps behind pipes and ladders included. A dynamic-programming pass then traces the ridge of the filter response along that chain.
4. **Shell base.** The first clear edge under the sediment band in each column, fitted with a RANSAC quadratic, because the base of a cylinder projects to an arc.
5. **Share of height.** In each column, `(base − line) / (base − top)`. This ratio holds for a level camera at any distance. For a tilted camera, the keystone warp restores it.
6. **Wall angle.** The tank outlines, or the curve of the rim if an outline is out of frame, locate the tank axis in the image. Each column then maps to an angle around the tank. Photos merge into one profile of sediment height per degree of wall.
7. **Camera positions.** For several photos without `--azimuth`, `registration.py` compares the wall's brightness pattern in three height bands between photos, at every possible angle between them. The sediment line acts as a gate: an angle at which two photos disagree about the sediment height on the same wall is ruled out. An unclear result goes to the placement page.
8. **3D model.** Photos show the bed only at the wall. Inside the tank the model uses the smoothest surface that meets the wall heights, a soap film stretched over them. Its volume equals the tank floor area times the mean wall height.

## Accuracy

`synthetic.py` ray-traces tanks with a known bed, which gives the tests a ground truth:

- Level beds from 8% to 60% of shell height: recovered within 1.5 percentage points.
- Sediment hotter or colder than the liquid: same accuracy.
- Camera tilted 18° at close range: 39.6% without correction, 29.7% with `--pitch 18` (truth 30%).
- A tilted bed photographed from three sides: every measured degree of wall within 3 points of the truth.

- Photo matching, 102 runs with two to seven photos per tank: 78 photos placed on their own, each within 4° of the truth, and none placed wrong. The matcher declined on plain walls, on walls with only evenly spaced seams, and on photos of opposite sides.

On the two example photos, the four palettes agree within 1 point (21.5 to 21.7% and 27.2 to 28.2%). The matcher declines on this pair: the photos share about 36° of wall at best, and the agreement there is too weak to trust.

## Limits

- **Wall only.** A mound or pit in the middle of the tank leaves no trace on the wall, and the model cannot show it.
- **Photo matching.** The matcher is cautious by design. It needs a wall with visible patches and 40° of shared wall, so expect it to ask you for photos taken far apart. A wrong position puts the sediment on the wrong side of the model, which is worse than a question.
- **Unseen wall.** Wall that no photo covers takes the average of the measured wall. The report draws it as a dotted line.
- **Check the overlay.** The percentage holds only if the green line sits on the shell top and the blue line on the shell base. If the wall shows no sediment line, the detector can latch onto the base of the tank, and the overlay shows the red line where the wall meets the ground.
- **Fill line.** The fill line shows only if the empty wall above the liquid differs in temperature from the wetted wall. On a photo with a faint fill line the tank counts as full, and the sediment share of the contents comes out too low. Check the overlay for the light blue line, or type the level in.
- **Thin beds.** A band thinner than about 3% of the image height blends into the tank base. Move closer.
- **Tank shape.** Vertical cylinders with a flat floor. Cone or dished floors need a different volume formula.
- **Lens.** The app applies no lens distortion correction. Wide-angle thermal lenses bend the lines near the frame edges by a few pixels.
- **Insulation.** Cladding hides the wall temperature, and the line with it.

## Use from Python

```python
from tank_sediment import PhotoOptions, analyse_photo, build_model

photo = analyse_photo("tank.jpg", PhotoOptions(distance_m=15), diameter=18, height=9)
print(f"{100 * photo.fraction:.1f}% of shell height")

# several photos: set photo.azimuth_deg on each, or let register_views() match them
model = build_model([photo], diameter=18, height=9)
print(model.summary())
model.figure().show()
model.write_obj("tank.obj")
```

## Tests

```bash
pip install pytest
python -m pytest
```
