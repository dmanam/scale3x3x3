#!/usr/bin/env python3
"""
3D-scale3x supersampling antialiaser for animated WebP.

Standard scale3x upscales a single image 3x, turning each pixel into a 3x3 block
and rounding off "staircase" edges by looking at the 8 neighbouring pixels.

Here it is generalised to space-time and used purely as an antialiaser.  Every
pixel is expanded into a 3x3x3 = 27-voxel block, decided from the pixel's 26
space-time neighbours (the 8 in the current frame plus 9 each in the previous
and next frames).  That block is then box-averaged back down, so the output has
the *same* dimensions and frame count as the input:

    output pixel (n, y, x) = mean of its 27 scale3x voxels
                           = 3x spatial + 3x temporal supersample, averaged

Averaging uses premultiplied alpha and includes the alpha channel, so silhouette
edges become soft (fractional) alpha.  Wherever the input pixel is not
transparent, the output RGB is copied verbatim from the input -- only alpha
changes -- so the pixel-art colours stay crisp and only the transparency
silhouette is antialiased (spatially and temporally).  Output is lossless.

How the 27 voxels are decided
------------------------------
Index a voxel by (dx, dy, dt) with each component in {-1, 0, +1}.  There are
three coordinate planes through the centre of the cube:

    xy-plane (dt = 0), xt-plane (dy = 0), yt-plane (dx = 0)

We run *ordinary* scale3x independently in each plane (each is a normal 2D
3x3 neighbourhood).  That directly and unambiguously fixes:

  * the centre voxel (0,0,0)              -> the pixel itself
  * the 12 in-plane "corner" voxels       -> each lies in exactly one plane
    e.g. (-1,-1, 0) is an xy corner, (-1, 0,-1) an xt corner, ...
  * the 6 face voxels (one extreme axis)  -> each lies in two planes; both
    planes can only round it toward the *same* face-neighbour colour, so we
    OR their decisions.

The 8 cube-corner voxels (all three axes extreme, e.g. (-1,-1,-1)) lie in no
single plane, so they get an explicit 3D rule: round toward a colour when two
of the three orthogonal face neighbours agree, with the spatial (xy) pair taking
precedence over the temporal pairs.  Each planar condition is gated by that
plane's scale3x guard.

Reduction property
------------------
If the previous and next frames are locally identical to the current frame
(no motion), every temporal condition is false, and the result is exactly
ordinary scale3x applied to each frame, with the three temporal copies
identical.  Static regions therefore never gain temporal flicker.  This is
checked by --selftest.
"""

import argparse

import numpy as np
from PIL import Image, ImageSequence


# ---------------------------------------------------------------------------
# neighbour extraction (arrays are stacked frames, shape (N, H, W, C))
# ---------------------------------------------------------------------------

def spshift(A, dy, dx):
    """Neighbour at spatial offset (dy, dx), with edge clamping at borders.

    Returns B such that B[n, y, x] = A[n, clamp(y+dy), clamp(x+dx)].
    """
    N, H, W = A.shape[:3]
    iy = np.clip(np.arange(H) + dy, 0, H - 1)
    ix = np.clip(np.arange(W) + dx, 0, W - 1)
    return A[:, iy][:, :, ix]


def tshift(A, dt, edges):
    """Neighbour frame at temporal offset dt.

    edges='loop' wraps around (frame -1 is the last frame); edges='clamp'
    holds the first/last frame.  Returns B with B[n] = A[n+dt].
    """
    N = A.shape[0]
    it = np.arange(N) + dt
    if edges == "loop":
        it = it % N
    else:  # clamp
        it = np.clip(it, 0, N - 1)
    return A[it]


# ---------------------------------------------------------------------------
# 2D scale3x core, vectorised over the whole frame stack
# ---------------------------------------------------------------------------

def _eq(P, Q):
    """Per-pixel exact colour equality over the channel axis -> (N, H, W)."""
    return np.all(P == Q, axis=-1)


def scale3x_core(E, D, F, B, H, A, C, G, I):
    """Ordinary scale3x on one plane.

    Plane axes: u is the "horizontal" axis (D = u-1, F = u+1) and v the
    "vertical" axis (B = v-1, H = v+1); A,C,G,I are the diagonals:
        A=(u-1,v-1) C=(u+1,v-1) G=(u-1,v+1) I=(u+1,v+1)

    Returns (targets, conds): dicts keyed by (uu, vv) in {-1,0,+1}^2.  targets
    holds the colour each output *rounds toward* (independent of the guard) and
    conds the boolean "did round" masks (already ANDed with the scale3x guard).
    The final pixel is  where(cond, target, fallback)  for whatever fallback the
    caller wants (E for plain scale3x); this lets us reuse the core with a
    non-E fallback in the temporal planes.
    """
    guard = (~_eq(B, H)) & (~_eq(D, F))

    targets, conds = {}, {}

    def put(key, cond, target):
        targets[key], conds[key] = target, cond & guard

    #            (uu, vv)      condition                                             rounds to
    put((-1, -1), _eq(D, B), D)                                                    # E0
    put((0, -1), (_eq(D, B) & ~_eq(E, C)) | (_eq(B, F) & ~_eq(E, A)), B)           # E1
    put((+1, -1), _eq(B, F), F)                                                    # E2
    put((-1, 0), (_eq(D, B) & ~_eq(E, G)) | (_eq(D, H) & ~_eq(E, A)), D)           # E3
    targets[(0, 0)], conds[(0, 0)] = E, np.zeros(guard.shape, bool)                # E4
    put((+1, 0), (_eq(B, F) & ~_eq(E, I)) | (_eq(H, F) & ~_eq(E, C)), F)           # E5
    put((-1, +1), _eq(D, H), D)                                                    # E6
    put((0, +1), (_eq(D, H) & ~_eq(E, I)) | (_eq(H, F) & ~_eq(E, G)), H)           # E7
    put((+1, +1), _eq(H, F), F)                                                    # E8
    return targets, conds


def _apply(targets, conds, key, fallback):
    """Resolve one scale3x output against a chosen fallback colour."""
    return np.where(conds[key][..., None], targets[key], fallback)


# ---------------------------------------------------------------------------
# the 3D assembly
# ---------------------------------------------------------------------------

def scale3x3x3_voxels(F, edges):
    """Compute all 27 voxel colour arrays. Returns dict keyed by (dx,dy,dt)."""
    # spatial neighbours in the current frame
    xL = spshift(F, 0, -1); xR = spshift(F, 0, +1)
    yU = spshift(F, -1, 0); yD = spshift(F, +1, 0)
    xLyU = spshift(F, -1, -1); xRyU = spshift(F, -1, +1)
    xLyD = spshift(F, +1, -1); xRyD = spshift(F, +1, +1)

    # temporal neighbours (same pixel, prev/next frame)
    tP = tshift(F, -1, edges); tN = tshift(F, +1, edges)

    # temporal x diagonals (for the xt plane)
    tP_xL = tshift(xL, -1, edges); tP_xR = tshift(xR, -1, edges)
    tN_xL = tshift(xL, +1, edges); tN_xR = tshift(xR, +1, edges)
    # temporal y diagonals (for the yt plane)
    tP_yU = tshift(yU, -1, edges); tP_yD = tshift(yD, -1, edges)
    tN_yU = tshift(yU, +1, edges); tN_yD = tshift(yD, +1, edges)

    # ---- run scale3x in the three planes ----
    # xy-plane: u=x, v=y  (governs the dt=0 layer)
    xy_t, xy_c = scale3x_core(F, xL, xR, yU, yD, xLyU, xRyU, xLyD, xRyD)
    # xt-plane: u=x, v=t  (temporal rounding for the dy=0 sheet)
    xt_t, xt_c = scale3x_core(F, xL, xR, tP, tN, tP_xL, tP_xR, tN_xL, tN_xR)
    # yt-plane: u=y, v=t  (temporal rounding for the dx=0 sheet)
    yt_t, yt_c = scale3x_core(F, yU, yD, tP, tN, tP_yU, tP_yD, tN_yU, tN_yD)

    V = {}

    # ---- dt = 0 layer: exactly per-frame scale3x (fallback = the pixel) ----
    # This is also the spatial baseline used as the fallback for the other
    # temporal layers, so static content reduces to plain scale3x everywhere.
    base = {}
    for dx in (-1, 0, +1):
        for dy in (-1, 0, +1):
            base[(dx, dy)] = _apply(xy_t, xy_c, (dx, dy), F)
            V[(dx, dy, 0)] = base[(dx, dy)]

    # cube-corner guards
    g_xt = (~_eq(tP, tN)) & (~_eq(xL, xR))
    g_yt = (~_eq(tP, tN)) & (~_eq(yU, yD))

    # ---- dt = +/-1 layers ----
    # Baseline is the spatial scale3x value; the temporal planes only override
    # it where a genuine space-time edge is detected (so no motion -> baseline).
    for dt in (-1, +1):
        vv = dt  # temporal plane's v index
        for dx in (-1, 0, +1):
            for dy in (-1, 0, +1):
                if dx == 0 and dy == 0:
                    # temporal-centre voxel: both temporal planes may pull in the
                    # neighbour frame; OR their decisions.
                    tcol = tP if dt < 0 else tN
                    rounded = xt_c[(0, vv)] | yt_c[(0, vv)]
                    V[(0, 0, dt)] = np.where(rounded[..., None], tcol, base[(0, 0)])
                elif dy == 0:
                    # dy=0 sheet -> xt-plane rounding, spatial baseline fallback
                    V[(dx, 0, dt)] = _apply(xt_t, xt_c, (dx, vv), base[(dx, 0)])
                elif dx == 0:
                    # dx=0 sheet -> yt-plane rounding, spatial baseline fallback
                    V[(0, dy, dt)] = _apply(yt_t, yt_c, (dy, vv), base[(0, dy)])
                else:
                    # cube corner: spatial corner baseline, temporal override
                    nx = xL if dx < 0 else xR
                    ny = yU if dy < 0 else yD
                    nt = tP if dt < 0 else tN
                    val = base[(dx, dy)]
                    val = np.where((g_yt & _eq(ny, nt))[..., None], nt, val)
                    val = np.where((g_xt & _eq(nx, nt))[..., None], nt, val)
                    V[(dx, dy, dt)] = val

    return V


def build_time_slice(V, dt, N, H, W, C):
    """Assemble the 3x-upscaled spatial image for one temporal slice dt."""
    out = np.empty((N, 3 * H, 3 * W, C), dtype=np.uint8)
    for dyy in range(3):
        for dxx in range(3):
            out[:, dyy::3, dxx::3, :] = V[(dxx - 1, dyy - 1, dt)]
    return out


def _split3(d):
    """Split one frame's duration into three (summing back to d)."""
    base = d // 3
    parts = [base, base, base]
    for k in range(d - 3 * base):
        parts[k] += 1
    return parts


def upscale_voxels(V, frames, durations):
    """Lay the 27-voxel blocks out at 3x in space and time (no downsampling).

    Returns 3N frames of size 3W x 3H: the raw 3D-scale3x upscale.  Each input
    frame n becomes the three temporal slices dt = -1, 0, +1 (dt = 0 is exactly
    ordinary per-frame scale3x); each frame's duration is split into three.
    """
    N, H, W, C = frames.shape
    slices = {dt: build_time_slice(V, dt, N, H, W, C) for dt in (-1, 0, +1)}
    out_frames, out_durations = [], []
    for n in range(N):
        parts = _split3(int(durations[n]))
        for k, dt in enumerate((-1, 0, +1)):
            out_frames.append(slices[dt][n])
            out_durations.append(parts[k])
    return out_frames, out_durations


def average_voxels(V, frames, antialias_rgb=False):
    """Box-downsample the 3x3x3 scale3x supersample back to the original size
    and frame count, and express the result as antialiased alpha (and, if
    antialias_rgb, antialiased colour too).

    Averaging the 27 voxels of a pixel *is* the 3x spatial + 3x temporal box
    downsample, so the output has the input's dimensions and frame count.

    Averaging uses premultiplied alpha (so soft edges take colour from the
    covered neighbours instead of dark/garbage fringes), and alpha is included.
    By default, wherever the input pixel is not transparent the output RGB is
    copied verbatim from the input and only the alpha changes (crisp pixel-art
    colours, antialiased silhouette).  With antialias_rgb=True the averaged
    colour is used everywhere, so interior colour edges are antialiased too.
    """
    N, H, W, C = frames.shape
    sum_pre = np.zeros((N, H, W, 3), np.float64)  # sum of premultiplied RGB
    sum_a = np.zeros((N, H, W), np.float64)        # sum of alpha
    for vox in V.values():
        vf = vox.astype(np.float64)
        a = vf[..., 3] / 255.0
        sum_pre += vf[..., :3] * a[..., None]
        sum_a += vf[..., 3]

    n = len(V)  # 27
    mean_pre = sum_pre / n
    mean_a = sum_a / n                             # 0..255, the antialiased alpha
    frac = mean_a / 255.0
    with np.errstate(divide="ignore", invalid="ignore"):
        rgb = np.where(frac[..., None] > 0, mean_pre / frac[..., None], 0.0)

    if antialias_rgb:
        out_rgb = rgb
    else:
        # keep input RGB wherever the input pixel is not transparent
        keep = (frames[..., 3] > 0)[..., None]
        out_rgb = np.where(keep, frames[..., :3].astype(np.float64), rgb)

    out = np.empty((N, H, W, 4), np.uint8)
    out[..., :3] = np.clip(np.round(out_rgb), 0, 255).astype(np.uint8)
    out[..., 3] = np.clip(np.round(mean_a), 0, 255).astype(np.uint8)
    return out


def scale3x3x3(frames, durations, edges, antialias_rgb=False, downsample=True):
    """frames: (N,H,W,4) uint8. Returns (out_frames list, out_durations list).

    With downsample=True (default) the 3x3x3 scale3x supersample is box-averaged
    back down, so the output keeps the input's size and frame count and acts as
    an antialiaser.  With downsample=False it is emitted at full 3x size and 3x
    frame count -- a plain 3D-scale3x upscaler (antialias_rgb has no effect).
    """
    V = scale3x3x3_voxels(frames, edges)
    if downsample:
        out = average_voxels(V, frames, antialias_rgb=antialias_rgb)
        return list(out), list(durations)
    return upscale_voxels(V, frames, durations)


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def parse_webp_container(path):
    """Read per-frame durations (ms) and loop count directly from the WebP
    container.  Pillow's WebP reader does not reliably expose per-frame
    durations, but they live in the ANMF chunks, so parse them ourselves.

    Returns (durations, loop) or (None, None) if the file is not an animated
    WebP in the expected extended format.
    """
    with open(path, "rb") as fh:
        data = fh.read()
    if data[0:4] != b"RIFF" or data[8:12] != b"WEBP":
        return None, None

    def u24(b):
        return b[0] | (b[1] << 8) | (b[2] << 16)

    def u32(b):
        return int.from_bytes(b, "little")

    durations, loop = [], 0
    pos = 12
    while pos + 8 <= len(data):
        fourcc = data[pos:pos + 4]
        size = u32(data[pos + 4:pos + 8])
        payload = data[pos + 8:pos + 8 + size]
        if fourcc == b"ANIM":
            loop = payload[4] | (payload[5] << 8)  # 16-bit loop count
        elif fourcc == b"ANMF":
            # frame header: X(3) Y(3) W-1(3) H-1(3) duration(3) flags(1)
            durations.append(u24(payload[12:15]))
        pos += 8 + size + (size & 1)  # chunks are padded to even size
    if not durations:
        return None, None
    return durations, loop


def load_animation(path):
    im = Image.open(path)
    frames = [np.array(f.convert("RGBA")) for f in ImageSequence.Iterator(im)]

    durations, loop = parse_webp_container(path)
    if durations is None or len(durations) != len(frames):
        # fall back to whatever Pillow exposes (with a sane default)
        durations = [int(f.info.get("duration") or 100)
                     for f in ImageSequence.Iterator(Image.open(path))]
        loop = im.info.get("loop", 0)
    return np.stack(frames), durations, loop


def save_animation(path, frames, durations, loop):
    imgs = [Image.fromarray(f, "RGBA") for f in frames]
    imgs[0].save(
        path, format="WEBP", save_all=True, append_images=imgs[1:],
        duration=durations, loop=loop, lossless=True, quality=100,
        method=6, exact=True,  # 'exact' keeps RGB in transparent areas intact
    )


# ---------------------------------------------------------------------------
# self-test: the no-motion reduction property
# ---------------------------------------------------------------------------

def selftest():
    rng = np.random.default_rng(0)
    H, W = 17, 23
    # a single random low-colour image (pixel-art-ish so edges actually trigger)
    img = rng.integers(0, 4, size=(H, W, 4), dtype=np.uint8) * 80
    img[..., 3] = 255

    # reference: ordinary 2D scale3x of that image
    stack1 = img[None]
    ref = build_time_slice(scale3x3x3_voxels(stack1, "loop"), 0, 1, H, W, 4)[0]

    # a static animation of several identical frames
    N = 5
    frames = np.repeat(img[None], N, axis=0)
    for edges in ("loop", "clamp"):
        V = scale3x3x3_voxels(frames, edges)
        for dt in (-1, 0, +1):
            sl = build_time_slice(V, dt, N, H, W, 4)
            for n in range(N):
                assert np.array_equal(sl[n], ref), \
                    f"reduction failed: edges={edges} dt={dt} n={n}"
    print("selftest OK: no-motion result reduces exactly to 2D scale3x "
          "in all temporal slices, for both loop and clamp edges.")


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="scale3x3x3: 3D-scale3x supersampling antialiaser for animated WebP.")
    ap.add_argument("input", nargs="?", help="input animated WebP")
    ap.add_argument("output", nargs="?", help="output animated WebP")
    ap.add_argument("--edges", choices=("loop", "clamp"), default="loop",
                    help="temporal boundary handling for first/last frames "
                         "(default: loop)")
    ap.add_argument("--rgb", action="store_true",
                    help="also antialias the RGB channels (average colour "
                         "everywhere); by default RGB is kept verbatim where "
                         "the input is not transparent and only alpha is "
                         "antialiased. Ignored with --upscale")
    ap.add_argument("--upscale", action="store_true",
                    help="skip the downsampling and emit the raw 3D-scale3x "
                         "upscale: 3x size and 3x frame count, instead of "
                         "antialiasing back to the original size")
    ap.add_argument("--selftest", action="store_true",
                    help="run the reduction-property self-test and exit")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return
    if not args.input or not args.output:
        ap.error("input and output are required (or pass --selftest)")

    frames, durations, loop = load_animation(args.input)
    print(f"loaded {frames.shape[0]} frames of {frames.shape[2]}x{frames.shape[1]}")
    out_frames, out_durations = scale3x3x3(frames, durations, args.edges,
                                           antialias_rgb=args.rgb,
                                           downsample=not args.upscale)
    h, w = out_frames[0].shape[:2]
    save_animation(args.output, out_frames, out_durations, loop)
    print(f"wrote {len(out_frames)} frames "
          f"({w}x{h}, lossless) -> {args.output}")


if __name__ == "__main__":
    main()
