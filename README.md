<img src="docs/images/logo.svg" width="80" alt="">

# Overlapse

A photo stitcher. You give it a pile of overlapping photos and it puts them together.

It works for flat things you photographed bit by bit (a map, a page, a painting, a circuit board) and for normal
panoramas where you stand still and turn around. You don't have to tell it which one you have, it usually figures
that out.

![The window with twelve photos roughly stitched](docs/images/window-photos.png)

## Running it

You need [uv](https://docs.astral.sh/uv/). I've only run this on Linux.

```sh
git clone https://github.com/polymood/overlapse
cd overlapse
./run.sh
```

The first run takes a while because it downloads the Python packages. After that you can drop photos into the window, or
pass them on the command line:

```sh
./run.sh photos/
./run.sh photos/ --export out/    # skips the window and just writes the files
```

It uses OpenCL, so pretty much any graphics card will do. If you don't have one it runs on the CPU, slowly.

## Examples

These photos are fake: a script draws a picture, then cuts it into crooked, noisy, unevenly lit shots. To get the same
ones, run `.venv/bin/python tests/samples.py samples/`.

A map in twelve photos, some of them sideways:

![Photos of the map](docs/images/map-photos.jpg)
![The stitched map](docs/images/map-result.jpg)

A page lying on a table. It finds the edges of the paper and drops the table:

![Photos of the page](docs/images/page-photos.jpg)

<img src="docs/images/page-result.jpg" width="500" alt="The stitched page">

A 360° panorama from fifteen photos:

![Photos of the hills](docs/images/panorama-photos.jpg)
![The stitched panorama](docs/images/panorama-result.jpg)

## Using the window

The steps are listed on the left and you go through them from top to bottom. Often you can just click through to the
export.

When something is off, it's usually two photos that were joined in the wrong place. Go to *Joins*, pick the pair, and
either try the next match or drag the photo roughly where it belongs. It snaps to the details it recognises.

*Outline* is for cropping, straightening, or cutting an object out of its background. In *Cut-outs* you can cut to any
shape: corner by corner, by hand, as a rectangle or an ellipse, to keep only that part or to take it away. Pick a shape in
the list to drag its corners. The exported picture is only as large as what you keep. You can also click holes to make them transparent, and see where one photo ends and the next begins. If a seam runs through something
important, draw a box around it and that part will be taken from a single photo:

![Seams drawn over the map](docs/images/window-seams.png)

Ctrl+Z takes back anything since the photos were aligned. A single photo works too, for just cropping and cutting.

Colour changes show up right away. You can export a JPG on a plain background, a transparent PNG, or both.

## Taking the photos from the window

*Capture from camera* shows a live picture from a USB camera, a USB microscope or anything behind an HDMI capture card.
Press *Capture* (or Enter), move on to the next spot, and add everything to the project when you're done. The photos are
kept as PNGs in `Overlapse` in your pictures folder. This part only works on Linux.

A small map shows the photos so far and where the camera is now, and tells when the overlap is right. With *Capture by
itself at good spots* you only move the subject and hold still. *Colour what is sharp* helps with turning the focus.

Under a microscope there is often no single focus that gets everything sharp. Tick *Take focus stacks*, capture the same
spot a few times while turning the focus a little each time, and press *Merge*. You get one photo that is sharp all over,
and it gets stitched like any other. For photos you already have, select the shots of one spot in *Photos* and press
*Merge focus*.

## Taking photos that stitch well

Overlap them by about half for flat things, a third is enough for panoramas. Don't zoom between shots. For flat things,
point the camera straight down and stay at roughly the same height. Leave the file names alone, since the order you took
them in is used as a hint.

## Things that don't work well

- Walking or flying through a scene. The photos have to share one flat surface or one standing point.
- Walls of identical tiles and similar patterns. It can end up one tile off, or several.
- White paper with the automatic colours, which leaves grey smudges. Set the colour step to *As photographed*, like I
  did for the page above.

## The code

[`project.py`](overlapse/project.py) runs the whole thing from photos to files, so start there. Finding out where the
photos go is in [`alignment/`](overlapse/alignment), drawing the result is in [`rendering/`](overlapse/rendering), and
the window is in [`ui/`](overlapse/ui).

MIT licence.
