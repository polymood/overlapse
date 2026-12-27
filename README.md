<p align="center"><img src="docs/images/logo.svg" width="112" alt=""></p>
<h1 align="center">Overlapse</h1>
<p align="center">Stitch overlapping photos into one picture, with a window to check and correct every step.</p>

![A rough stitch of twelve photos in the window](docs/images/window-photos.png)

Overlapse handles two kinds of subject and works out by itself which one it has:

- **Flat things, camera moved along**: maps, posters, pages, paintings, circuit boards. The result is straight,
  corrected for perspective, and can be cut out from its background.
- **Scenery, camera turned on the spot**: panoramas up to a full circle, with a level horizon.

The heavy work runs on the graphics card through OpenCL. Without a usable card, the same code runs on the processor.

## Install

Needs Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). On Linux:

```sh
git clone https://github.com/polymood/overlapse
cd overlapse
./run.sh
```

The first start sets up its own Python environment. It has only been tested on Linux.

## Use

```sh
./run.sh                          # open the window
./run.sh photos/                  # open it with photos: a folder, a ZIP or files
./run.sh work.overlapse           # open a saved project
./run.sh photos/ --export out/    # no window: automatic settings, straight to files
```

## Examples

The subjects below are drawn and then "photographed" by [`tests/samples.py`](tests/samples.py), with tilted cameras,
uneven light and noise. Make the photos yourself with `.venv/bin/python tests/samples.py samples/`.

### A map, larger than one photo

Twelve photos, four of them stored on their side. `./run.sh samples/map`

| Photos | Result |
|---|---|
| ![Twelve photos of parts of a town map](docs/images/map-photos.jpg) | ![The whole map](docs/images/map-result.jpg) |

### A page on a table

The four edges are found, the table is removed and the page comes out straight. `./run.sh samples/page`, with the colour
step set to *As photographed*.

| Photos | Result |
|---|---|
| ![Twelve tilted photos of a page on a wooden table](docs/images/page-photos.jpg) | ![The straight page without the table](docs/images/page-result.jpg) |

### A full circle of scenery

Fifteen photos, turning on the spot. `./run.sh samples/panorama`

![Fifteen photos of hills](docs/images/panorama-photos.jpg)

![The full panorama](docs/images/panorama-result.jpg)

### Choosing where the seams run

Seams avoid places where photos differ. *Show seams* draws them; box a part and it comes whole from one photo.

![Seams drawn over the map, with one boxed part](docs/images/window-seams.png)

## The steps

1. **Photos**: add, turn or remove photos. A rough stitch appears by itself. The background is tinted; click it if the
   tint is wrong.
2. **Joins**: check how neighbouring photos fit. Try other matches, or drag a photo and let it snap into place.
3. **Outline**: find the object's straight edges, cut out its own shape, or crop. Turn and straighten the result. Something
   flat mounted on top can be boxed as a *raised area*, to be placed at its own height.
4. **Cut-outs**: click holes to remove them, and box parts that no seam may cross.
5. **Colour**: white balance, glare, evenness and the usual sliders, live.
6. **Export**: full size and a smaller copy, on a plain colour (JPG) or transparent (PNG).

Drag to pan, use the wheel to zoom, `F` to fit, `1` for actual pixels, `Ctrl+[` and `Ctrl+]` to turn.

## Taking the photos

- **Flat things**: straight down, same distance, about half overlap.
- **Scenery**: turn on the spot, a third to a half overlap.
- Do not zoom in between, and keep the camera's file names: the shooting order helps with patterns that repeat.

## Limits

- One flat surface or one viewpoint. Walking or flying through a scene with real depth needs 3D reconstruction instead.
- Identical repeating parts, such as a wall of the same tiles, can lock on one repeat too far. Check the *Joins* step.
- *Remove glare* suits dark objects. On white paper it leaves grey patches; choose *As photographed* there.
- Panoramas are unrolled on a cylinder, so things far above or below the horizon get stretched.
- Joins are not saved in a project, only the finished camera positions and the joins you set by hand.

## How it works

| Where | What |
|---|---|
| [`alignment/`](overlapse/alignment) | details in each photo, matching, choosing a layout, solving the cameras |
| [`draft.py`](overlapse/draft.py), [`outline.py`](overlapse/outline.py), [`edges.py`](overlapse/edges.py) | quick picture of the layout, and finding where the result ends |
| [`rendering/`](overlapse/rendering) | which photo shows what, matching light, seams, colour, cut-outs |
| [`kernels.cl`](overlapse/kernels.cl), [`gpu.py`](overlapse/gpu.py) | the code that runs on the graphics card |
| [`project.py`](overlapse/project.py) | the whole job without a window; start reading here |
| [`ui/`](overlapse/ui) | the window, with one file per step |

## Licence

[MIT](LICENSE)
