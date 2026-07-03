# scale3x3x3

A (vibecoded) spacetime generalisation of [scale3x](https://www.scale2x.it/)
used as a **supersampling antialiaser** for animated WebP.

Ordinary scale3x upscales a single image 3×, turning each pixel into a 3×3 block
and rounding off "staircase" edges by looking at its 8 neighbours. `scale3x3x3`
extends this to the time axis as well — each pixel becomes a 3×3×3 = 27-voxel
block, decided from its 26 spacetime neighbours (the 8 in the current frame plus
9 each in the previous and next frames) — and then **box-averages the block back
down**. The result has the *same dimensions and frame count* as the input; the
3× spatial + 3× temporal expansion is used purely for antialiasing, spatially
and temporally.

By default only the **transparency silhouette** is antialiased: alpha becomes
soft (fractional) at edges while the pixel-art RGB is left byte-for-byte
identical wherever the input pixel is not transparent. Pass `--rgb` to antialias
the colour channels too.

Pass `--upscale` to skip the downsampling entirely and use it as a plain
**3D-scale3x upscaler** instead: the output is then 3× the size and 3× the frame
count (`dt = 0` frames are exactly ordinary per-frame scale3x, with two
motion-interpolated frames inserted between each pair).

## Quick start

All it needs to run is Python with **Pillow** and **numpy**:

```sh
python3 scale3x3x3.py mushroom.webp mushroom_aa.webp
```

For Nix users, `nix develop` will set this up for you from `flake.nix`.

## Usage

```
python3 scale3x3x3.py INPUT OUTPUT [--edges loop|clamp] [--rgb] [--upscale]
python3 scale3x3x3.py --selftest
```

| Option        | Default | Meaning                                                                 |
|---------------|---------|-------------------------------------------------------------------------|
| `--edges`     | `loop`  | Temporal boundary handling. `loop`: frame −1 is the last frame (for looping animations). `clamp`: hold the first/last frame. |
| `--rgb`       | off     | Also antialias the RGB channels (average colour everywhere). By default RGB is kept verbatim where the input is opaque and only alpha is antialiased. Ignored with `--upscale`. |
| `--upscale`   | off     | Skip the downsampling and emit the raw upscale: 3× canvas size and 3× frame count, instead of antialiasing back to the original size. |
| `--selftest`  |         | Run the internal correctness check and exit.                            |

The output is always **lossless** WebP, preserving the input's loop count and
(unless `--upscale`) its canvas size, frame count and per-frame durations. With
`--upscale` the canvas and frame count are tripled and each frame's duration is
split three ways.

## What the output guarantees

- **Same dimensions and frame count** as the input.
- **Alpha is antialiased** — silhouette edges get fractional alpha (both from
  spatial staircases and from motion between frames).
- **RGB is preserved** wherever the input pixel is not transparent (default
  mode): only alpha changes there, so the pixel-art colours stay crisp.
- Averaging uses **premultiplied alpha**, so soft edges take their colour from
  the covered neighbours rather than showing dark/garbage fringes.
- A fully-opaque input (no transparency) is returned **unchanged** in the
  default mode — there is no alpha silhouette to antialias. Use `--rgb` if you
  want colour edges softened in that case.

## How it works

Index each output voxel by `(dx, dy, dt)` with each component in `{-1, 0, +1}`.
The 3×3×3 block is filled by running ordinary scale3x independently in the three
coordinate planes through the pixel:

- **xy-plane** (`dt = 0`) — ordinary spatial scale3x; this is the baseline.
- **xt-plane** (`dy = 0`) and **yt-plane** (`dx = 0`) — scale3x in spacetime.

The spatial (xy) value is the fallback for *every* voxel; the temporal planes
only **override** it where a genuine spacetime edge is detected. The 8
cube-corner voxels (extreme in all three axes) get an explicit 3D rule. Finally
the 27 voxels of each pixel are averaged (premultiplied alpha) to produce one
output pixel.

### Correctness properties (checked)

- **Reduction to plain scale3x.** If the previous and next frames are locally
  identical to the current frame (no motion), every temporal condition is false
  and the block reduces exactly to ordinary per-frame scale3x, with the three
  temporal copies identical — so static regions never gain temporal flicker.
  This is what `--selftest` verifies.
- **Loop invariance.** In `loop` mode the algorithm commutes with a cyclic
  permutation of the frames: rotating the input by *k* frames, processing, and
  rotating back yields the identical result. (In `clamp` mode it does not, by
  design, since the boundary frames are held.)

## License

MIT — see [LICENSE](LICENSE).
