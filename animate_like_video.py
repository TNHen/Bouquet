"""Grow, sketch, bloom, zoom and color-swap animation for silk_poppies.py.
Needs: pip install numpy pygame, plus ffmpeg installed."""
import os, subprocess, sys
from pathlib import Path
import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
import pygame
import silk_poppies as sp

W, H, FPS, SECONDS = 720, 1280, 24, 15.2
ZOOM, CREDIT = 0.85, True
SW, SH = sp.WIDTH, sp.HEIGHT
K = SW/sp.FRAME_WIDTH
ORIGINAL = sp.FLOWERS
SWAP = {sp.ICE: sp.COPPER, sp.CREAM: sp.APRICOT, sp.APRICOT: sp.ICE, sp.BLUSH: sp.ICE,
        sp.RUST: sp.ICE, sp.EMBER: sp.ICE, sp.PLUM: sp.IVORY}
SWAPPED = tuple((h, a, l, tuple((*p[:4], SWAP.get(p[4], p[4]), p[5]) for p in petals))
                for h, a, l, petals in ORIGINAL)

def smooth(a, b, x):
    t = np.clip((x - a)/(b - a), 0, 1)
    return t*t*(3 - 2*t)

def screen(x, y):
    return ((x - sp.CAMERA_CENTER[0])*K + SW/2, (y - sp.CAMERA_CENTER[1])*K + SH/2)

def stages():
    """Draw three stills: stems only, full bouquet, color-swapped bouquet."""
    painter = sp.Painter(SW, SH)
    painter._draw_hud = lambda n: None
    scene = painter.scene

    def grab():
        return pygame.surfarray.array3d(painter.draw()).transpose(1, 0, 2).astype(np.float32)

    full_render = scene.render
    def stems_only():
        scene.image = np.zeros((scene.width*scene.height, 3), np.float32)
        scene.kind = np.full(len(scene.image), sp.SMOKE_M, np.uint8)
        scene._stems(False); scene._stems(True)
        return (scene.image.reshape(scene.height, scene.width, 3),
                scene.kind.reshape(scene.height, scene.width))
    scene.render = stems_only
    stems = grab()
    scene.render = full_render
    full = grab()
    sp.FLOWERS = SWAPPED
    scene.flowers = [sp.Flower(i, sp.SPRITE_DETAIL*scene.k) for i in range(len(SWAPPED))]
    swapped = grab()
    sp.FLOWERS = ORIGINAL
    return stems, full, swapped

def setup():
    global STEMS, FULL, SWAPPED_IMG, SKETCH, T_STEM, T_LINE, T_FILL, T_SWAP, T_BACK
    STEMS, FULL, SWAPPED_IMG = stages()
    noise = np.random.default_rng(8).random((SH, SW)).astype(np.float32)
    yy, xx = np.mgrid[0:SH, 0:SW].astype(np.float32)
    bottom, top = screen(318, 962)[1], screen(318, 120)[1]
    height = np.clip((bottom - yy)/(bottom - top), 0, 1)
    tie = screen(318, 762)
    # thin outlines of the finished bouquet
    soft = sp.soft_blur((FULL @ sp.LUMA).astype(np.float32), 2)
    gy, gx = np.gradient(soft)
    SKETCH = np.clip((np.hypot(gx, gy) - 3)/9, 0, 1)[..., None]*np.array((190, 165, 135), np.float32)
    T_STEM = 1.1*height
    T_LINE = 0.9 + np.hypot(xx - tie[0], yy - tie[1])/900 + 0.15*noise
    # distance to the nearest flower heart drives the bloom and the color waves
    near = np.full((SH, SW), 1e9, np.float32)
    for f, s in zip(ORIGINAL, sp.FLOWER_SHIFTS):
        x, y = screen(f[0][0] + s[0], f[0][1] + s[1])
        near = np.minimum(near, np.hypot(xx - x, yy - y))
    T_FILL = 1.7 + near/330 + 0.12*noise
    T_FILL = np.minimum(T_FILL, 2.8 + 0.3*noise)
    ribbon = np.hypot(xx - tie[0], yy - tie[1]) < 190
    T_FILL[ribbon] = 2.3 + 0.3*noise[ribbon]
    T_SWAP = 6.2 + near/170 + 0.1*noise
    T_BACK = 10.6 + near/230 + 0.1*noise

def blend(base, new, born, t, edge=0.3):
    if t <= born.min():
        return base
    if t >= born.max() + edge:
        return new
    return base + (new - base)*smooth(born, born + edge, t)[..., None]

def frame(t):
    img = blend(np.zeros_like(FULL), STEMS, T_STEM, t, 0.2)
    if t > 0.9:
        sketch = np.maximum(STEMS, SKETCH)
        img = blend(img, sketch, T_LINE, t)
        img = blend(img, FULL, T_FILL, t, 0.45)
    if t > 6.2:
        img = blend(img, SWAPPED_IMG, T_SWAP, t, 0.5)
    if t > 10.6:
        img = blend(img, FULL, T_BACK, t, 0.5)
    surf = pygame.surfarray.make_surface(np.clip(img, 0, 255).astype(np.uint8).transpose(1, 0, 2))

    close = smooth(4.9, 6.2, t) - smooth(9.4, 11.0, t)     # camera in, then out
    zoom = 1 + ZOOM*close
    drift = smooth(6.0, 9.4, t)                            # slow pan while close
    fx, fy = screen(285 + 75*drift, 385)
    cx, cy = SW/2 + (fx - SW/2)*close, SH/2 + (fy - SH/2)*close
    cw, ch = SW/zoom, SH/zoom
    x = min(max(cx - cw/2, 0), SW - cw)
    y = min(max(cy - ch/2, 0), SH - ch)
    view = surf.subsurface((int(x), int(y), int(cw), int(ch)))
    out = pygame.transform.smoothscale(view, (W, H))
    if CREDIT:
        out.blit(FONT.render(sp.USERNAME, True, sp.HUD_COLOR), (36, H - 56))
    return out

def main():
    global FONT
    here = Path(__file__).resolve().parent
    pygame.init()
    pygame.display.set_mode((1, 1))
    FONT = sp.load_font(18)
    setup()
    if len(sys.argv) > 1:                                  # preview stills
        for s in sys.argv[1:]:
            pygame.image.save(frame(float(s)), str(here/f"preview_{s}.png"))
        return
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "20", str(here/"poppies_v2.mp4")], stdin=subprocess.PIPE)
    for i in range(int(FPS*SECONDS)):
        ff.stdin.write(pygame.image.tobytes(frame(i/FPS), "RGB"))
    ff.stdin.close()
    ff.wait()
    print("Saved poppies_v2.mp4")

if __name__ == "__main__":
    main()
