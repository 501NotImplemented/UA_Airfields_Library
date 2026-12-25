"""Аеродромні плити ПАГ-14 / ПАГ-18 (6 x 2 м, ГОСТ 25912), draped-полігони: new - рівні, шви залиті бітумом;
old - вивітрений бетон, збиті кромки, тріщини, бітумні латки, трава у швах.
Довга сторона плити вздовж курсу полігона: у WED heading = напрям смуги чи доріжки. Поперечні шви суміщені (припущення:
на доступних супутникових знімках швів не видно). Тайл 18 x 18 м = 3 x 9 плит.
Запуск: python make_pag_slabs.py [тека виводу] -> objects/pavement/pag_slabs_{new,old}.pol + textures/pag_slabs_*.png"""
import numpy as np
from PIL import Image

from library_paths import object_path, texture_path
from tileable import noise, normal_map

S, M, LONG, WIDE = 2048, 18.0, 6.0, 2.0
PPM = S / M
y, x = np.mgrid[0:S, 0:S].astype(np.float32)
ROW, COL = (y / PPM // LONG).astype(int), (x / PPM // WIDE).astype(int)      # y картинки = вздовж курсу
DY, DX = y / PPM % LONG, x / PPM % WIDE
EDGE_Y, EDGE_X = np.minimum(DY, LONG - DY), np.minimum(DX, WIDE - DX)        # відстань до шва, м
EDGE = np.minimum(EDGE_X, EDGE_Y)


def build(name, old, seed, title):
    rng = np.random.default_rng(seed)
    grain, fine, blot, streak = noise(rng, S, S, .8), noise(rng, S, S, 4), noise(rng, S, S, 60), noise(rng, S, S, 90, 3)
    tone = rng.normal(0, 7 if old else 4, (3, 9))[ROW, COL]
    base = np.array((150, 146, 137) if old else (172, 170, 163), np.float32)
    c = base + (tone + grain * (5 if old else 3.5) + fine * (3.5 if old else 1.5) + blot * (6 if old else 3) + streak * 2.5)[..., None]
    h = fine * .05 + grain * .05
    wobble = fine * .006 + noise(rng, S, S, 10) * .010
    if old:
        chips = np.clip((noise(rng, S, S, 9) + noise(rng, S, S, 3) * .5 - 1.0), 0, 1) * np.clip(1 - EDGE / .22, 0, 1)
        corner = np.hypot(EDGE_X, EDGE_Y) < .10 + .16 * np.clip(noise(rng, S, S, 40), 0, 1.4)
        chips = np.clip(chips * 2.5 + corner * .7, 0, 1)
        c = c * (1 - chips[..., None] * .35) + np.array((118, 106, 90)) * chips[..., None] * .35; h -= chips * 1.6
        for _ in range(9):                                                   # тріщини: блукання впоперек плити
            r, k = rng.integers(3), rng.integers(9)
            py = (r * LONG + rng.uniform(1, LONG - 1)) * PPM; drift = rng.uniform(-.5, .5)
            for px in range(int(k * WIDE * PPM) + 3, int((k + 1) * WIDE * PPM) - 3):
                py += drift + rng.normal(0, .9); q = int(py) % S
                c[q, px] = (70, 64, 56); c[(q + 1) % S, px] *= .72; h[q, px] -= 1.2
        for _ in range(2):                                                   # бітумні латки
            cy, cx, ry, rx = rng.uniform(0, S), rng.uniform(0, S), rng.uniform(18, 36), rng.uniform(14, 28)
            ddy, ddx = (y - cy + S / 2) % S - S / 2, (x - cx + S / 2) % S - S / 2
            a = np.clip((1.1 - np.hypot(ddy / ry, ddx / rx) + fine * .16 + blot * .10) * 3, 0, 1)[..., None] * .55
            c = c * (1 - a) + (np.array((66, 65, 64)) + grain[..., None] * 5) * a
    for cy in (1.5, LONG - 1.5):                                             # монтажно-стикові скоби, 1.5 м від торця
        a = ((np.abs(DY - cy) < .05) & (EDGE_X < .035)).astype(np.float32)
        c = c * (1 - .7 * a[..., None]) + np.array((104, 72, 50)) * .7 * a[..., None]; h -= a * .6
        run = np.clip(1 - np.hypot((DY - cy) / .30, EDGE_X / .16), 0, 1) * (.35 if old else .12)
        c = c * (1 - run[..., None]) + np.array((128, 92, 62)) * run[..., None]
    joint = np.clip((.022 + (wobble if old else wobble * .4) - EDGE) / .010, 0, 1)
    c = c * (1 - joint[..., None]) + (np.array((74, 68, 58) if old else (48, 47, 47)) + grain[..., None] * 5) * joint[..., None]
    h -= joint * 1.5
    c *= (1 - .10 * np.clip(1 - EDGE / .12, 0, 1))[..., None]                # бруд уздовж шва
    if old:                                                                  # трава у швах, нерівномірно
        lush = np.clip(noise(rng, S, S, 55) * .7 + .35, 0, 1.3)
        a = np.clip((lush * .075 + noise(rng, S, S, 2.2) * .020 - EDGE) / .020, 0, 1) * (lush > .05)
        g = np.stack([98 + grain * 11 + fine * 7, 101 + grain * 11 + fine * 6, 66 + grain * 9], -1)
        c = c * (1 - a[..., None] * .92) + g * a[..., None] * .92; h += a * (1.2 + grain * .5)
    Image.fromarray(c.clip(0, 255).astype(np.uint8)).save(texture_path(name + '.png'), optimize=True)
    n = Image.fromarray(normal_map(h, 34 if old else 52), 'RGBA').resize((S // 2, S // 2), Image.BOX)
    n.save(texture_path(name + '_NML.png'), optimize=True)
    open(object_path('pavement/%s.pol' % name), 'w', encoding='utf-8', newline='\n').write(
        'A\n850\nDRAPED_POLYGON\n\n# %s; довга сторона плити вздовж курсу полігона\n'
        'TEXTURE ../../textures/%s.png\nTEXTURE_NORMAL 1.0 ../../textures/%s_NML.png\nNORMAL_METALNESS\n'
        'SCALE %.1f %.1f\nLAYER_GROUP taxiways 1\nSURFACE concrete\n' % (title, name, name, M, M))
    print(name)


build('pag_slabs_new', False, 141, 'Плити ПАГ 6 x 2 м, рівні')
build('pag_slabs_old', True, 142, 'Плити ПАГ 6 x 2 м, старі, трава у швах')
