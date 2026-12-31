"""Natural breeze: each poppy and its stem move as solid objects.
Keep next to silk_poppies.py and animate_like_video.py."""
import subprocess, sys
from pathlib import Path
import numpy as np
import animate_like_video as alv
import pygame, silk_poppies as sp

SW, SH = sp.WIDTH, sp.HEIGHT
alv.ZOOM, alv.CREDIT = 0.0, False      # no camera zoom, no name
TIE_Y = alv.screen(318, 762)[1]
HEARTS = [alv.screen(f[0][0] + s[0], f[0][1] + s[1]) for f, s in zip(alv.ORIGINAL, sp.FLOWER_SHIFTS)]

# ---------- wind: a damped spring per flower, pushed by uneven gusts ----------
STEP, END = 1/120, 16.0
def simulate():
    rng = np.random.default_rng(21)
    time = np.arange(0, END, STEP)
    knots = np.arange(-2, END + 2, 1.3)
    push = rng.uniform(-0.35, 1.0, len(knots))               # mostly one direction
    out = []
    for i, (x, _) in enumerate(HEARTS):
        wind = np.interp(time - x/900, knots, push)          # gust crosses left to right
        freq, damp = 2*np.pi*(0.75 + 0.35*rng.random()), 0.22
        pos = vel = 0.0
        path = []
        for w, t in zip(wind, time):
            force = w*alv.smooth(3.6, 5.0, t)
            vel += (freq**2*(force - pos) - 2*damp*freq*vel)*STEP
            pos += vel*STEP
            path.append(pos)
        out.append(np.array(path))
    return time, out
TIME, SWAY = simulate()

def offset(i, t):
    s = float(np.interp(t, TIME, SWAY[i]))
    return 13*s, 2.5*s*s, -1.8*s            # sideways, slight dip, lean in degrees

# ---------- separate cut-out layers ----------
def make_layers(painter, flowers_data):
    scene = painter.scene
    sp.FLOWERS = flowers_data
    flowers = [sp.Flower(i, sp.SPRITE_DETAIL*scene.k) for i in range(6)]
    scene.flowers = flowers
    stems = scene.stems
    everything = (stems.place, stems.color, stems.share, stems.line, stems.area, stems.owner, stems.front)

    def layer(paint, mist=False):
        def render():
            if mist:
                m = scene.mist.light()
                m = np.repeat(np.repeat(m, sp.CELL_SAMPLES[1], 0)[:scene.height],
                              sp.CELL_SAMPLES[0], 1)[:, :scene.width]
                scene.image = m.reshape(-1, 3).copy()
            else:
                scene.image = np.zeros((scene.width*scene.height, 3), np.float32)
            scene.kind = np.full(len(scene.image), sp.SMOKE_M, np.uint8)
            paint()
            render.mask = scene.kind.reshape(scene.height, scene.width) != sp.SMOKE_M
            return (scene.image.reshape(scene.height, scene.width, 3),
                    scene.kind.reshape(scene.height, scene.width))
        scene.render = render
        rgb = pygame.surfarray.array3d(painter.draw())
        if mist:
            surf = pygame.surfarray.make_surface(rgb)
            return surf
        m = np.repeat((render.mask*255).astype(np.uint8)[..., None], 3, 2)
        m = pygame.transform.smoothscale(pygame.surfarray.make_surface(m.transpose(1, 0, 2)), painter.grid_size)
        alpha = np.zeros((SW, SH), np.uint8)
        alpha[:m.get_width(), :m.get_height()] = pygame.surfarray.array3d(m)[:, :, 0]
        surf = pygame.Surface((SW, SH), pygame.SRCALPHA)
        pygame.surfarray.pixels3d(surf)[:] = rgb
        pygame.surfarray.pixels_alpha(surf)[:] = alpha
        box = surf.get_bounding_rect()
        return surf.subsurface(box).copy(), box

    def stem_layer(n, front):
        def paint():
            keep = everything[5] == n
            if not (keep & (everything[6] == front)).any():
                return
            stems.place, stems.color, stems.share, stems.line, stems.area, stems.owner, stems.front = (a[keep] for a in everything)
            scene._stems(front)
            stems.place, stems.color, stems.share, stems.line, stems.area, stems.owner, stems.front = everything
        return layer(paint)

    result = dict(
        back=layer(lambda: scene._wrap(0), mist=True),
        stems=[stem_layer(n, False) for n in range(6)],
        paper=layer(lambda: (scene._wrap(1), scene._wrap(2))),
        necks=[stem_layer(n, True) for n in range(6)],
        heads=[layer(lambda n=n: scene._flower(n)) for n in range(6)])
    sp.FLOWERS = alv.ORIGINAL
    return result

def bend(screen, sprite, box, dx, heart_y):
    """Shift a stem in thin slices: fixed at the ribbon, moving most at the flower."""
    for row in range(0, box.h, 6):
        share = np.clip((TIE_Y - (box.y + row))/(TIE_Y - heart_y), 0, 1)
        screen.blit(sprite, (round(box.x + dx*share**2), box.y + row), (0, row, box.w, 6))

def compose(layers, t):
    screen = layers["back"].copy()
    moves = [offset(i, t) for i in range(6)]
    for i, (s, box) in enumerate(layers["stems"]):
        if box.w: bend(screen, s, box, moves[i][0], HEARTS[i][1])
    s, box = layers["paper"]
    screen.blit(s, box)
    for i in range(6):
        if i == 3:
            for j, (s2, b2) in enumerate(layers["necks"]):
                if b2.w: bend(screen, s2, b2, moves[j][0], HEARTS[j][1])
        sprite, box = layers["heads"][i]
        dx, dy, lean = moves[i]
        heart = pygame.math.Vector2(HEARTS[i])
        arm = pygame.math.Vector2(box.center) - heart
        if abs(lean) > 0.02:
            sprite = pygame.transform.rotozoom(sprite, lean, 1)
            arm = arm.rotate(-lean)
        screen.blit(sprite, sprite.get_rect(center=heart + arm + (dx, dy)))
    return pygame.surfarray.array3d(screen).transpose(1, 0, 2).astype(np.float32)

def main():
    here = Path(__file__).resolve().parent
    pygame.init()
    pygame.display.set_mode((1, 1))
    alv.FONT = sp.load_font(18)
    alv.setup()
    painter = sp.Painter(SW, SH)
    painter._draw_hud = lambda n: None
    plain = make_layers(painter, alv.ORIGINAL)
    swapped = make_layers(painter, alv.SWAPPED)
    alv.FULL = compose(plain, 0)

    def frame(t):
        if 2.0 < t < 8.5 or t > 10.4:
            alv.FULL = compose(plain, t)
        if 6.1 < t < 12.6:
            alv.SWAPPED_IMG = compose(swapped, t)
        return alv.frame(t)

    if len(sys.argv) > 1:
        for s in sys.argv[1:]:
            pygame.image.save(frame(float(s)), str(here/f"preview_{s}.png"))
        return
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{alv.W}x{alv.H}", "-r", str(alv.FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "20", str(here/"poppies_clean.mp4")], stdin=subprocess.PIPE)
    for i in range(int(alv.FPS*alv.SECONDS)):
        ff.stdin.write(pygame.image.tobytes(frame(i/alv.FPS), "RGB"))
    ff.stdin.close()
    ff.wait()

if __name__ == "__main__":
    main()
