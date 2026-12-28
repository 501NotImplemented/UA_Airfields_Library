"""Ан-12 на стоянці: aircraft/an12_grey (суцільно сірий), aircraft/an12_grey_26 (сірий із синім номером 26, червоними закінцівками й синіми коками), aircraft/an12_blue (білий верх, блакитна стрічка), усі три військові, і aircraft/an12_red (цивільний, червона стрічка).

Основа: «Antonov An 12» автора helijah (Emmanuel Baranger), CC BY 4.0, https://sketchfab.com/3d-models/antonov-an-12-707e22f6edc64871b8c02f556be03075
(на текстурі джерела підпис розфарбування EAGLE, 2015; тут його замінено).
Зміни: прибрано лівреї, знаки, написи й прилади кабіни, спрощено, текстури перепечено, нові лівреї, двері, шви, заклепки, знаки України.
Військові лівреї за фото машин зі Скнилова (spotters.net.ua: сірі 1992-2010; an12_grey_26 - за фото масштабної моделі борту 26 з miniliner.com.ua, рондель виправлено: жовте коло, синій центр, біло-блакитна 2001-2002), цивільна за UR-CAK (Commons), без номерів і реєстрацій. Осі: x праворуч, y ніс, z вгору; колеса на z = 0.
Запуск: 1) python make_an12.py prep робоча_тека модель.glb   2) blender ... prep_glb.py -- робоча_тека/prep.json
        3) blender ... aircraft_bake.py -- робоча_тека/cfg.json   4) python make_an12.py paint робоча_тека [тека виводу]   5) python an12_height.py (справжня висота)"""
import os
import sys

ARGS = sys.argv[1:]; sys.argv = [sys.argv[0]] + ARGS[3 if ARGS[0] == 'prep' else 2:]
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import sf_aircraft as A

TURN, SCALE = 270, 1.
KEEP = (3, 4, 5, 22, 23, 27, 28, 52, 53, 57, 88) + tuple(range(6, 22))                      # панелі, крісла, трап, салон, скло, планер із шасі; решта - прилади


def prep(work, glb):
    a = A.arr(A.images(glb, work)[0]); L = a.mean(2); sat = a.max(2) - a.min(2); clean = cv2.erode(((L > 88) & (sat < 34)).astype(np.uint8), np.ones((11, 11), np.uint8)).astype(np.float32)
    ref = A.M.blur(L * clean, 45) / np.maximum(A.M.blur(clean, 45), 1e-3); q = np.clip(L / np.maximum(ref, 1), .78, 1.18) * clean; fill = np.ones_like(L)
    for k in (61, 21, 7): m = A.M.blur(clean, k); fill = np.where(m > .02, A.M.blur(q, k) / np.maximum(m, 1e-3), fill)      # під старими смугами й написами рельєф береться від сусідів
    d = cv2.GaussianBlur(np.where(clean > 0, q, fill).astype(np.float32), (0, 0), 1.2)
    nac = np.zeros(L.shape, bool); nac[258:706, :650] = True; B = (d * 128)[..., None]; r = np.concatenate([B * np.where(nac, .1, 1)[..., None], B * .1, B], 2); r[:258, :1626] = a[:258, :1626]      # уся обшивка - рельєф, гондоли - друга фарба
    f = A.write(r, os.path.join(work, 'skin.png')); P = lambda *n: ['DefaultWhite_%s.png' % k for k in n]
    A.config(work, glb, {'DefaultWhite': f}, ['Object_%d' % k for k in range(2, 100) if k not in KEEP], turn=TURN, scale=SCALE, glass=[['TransparentExt', 900]], far=8000, cage=.03, ray=.08,
             parts=[['skin', ['DefaultWhite'], 27000, 1], ['cabin', P('interior', 'panel') + ['DefaultWhite_panel.png.00%d' % k for k in (1, 3, 4)], 6500, .2], ['small', P('Seat', 'aircraft_stairs'), 3500, .25]])


WIN = (11.01, 10.01, 8.74, 7.88, 1.08, .05, -.93, -1.79, -2.95)                              # осі ілюмінаторів, висота 2.89
def number(s, px=700):
    """бортовий номер: синій з вузькою білою обвідкою"""
    f = ImageFont.truetype('C:/Windows/Fonts/bahnschrift.ttf', px); f.set_variation_by_axes([600, 88]); im = Image.new('RGBA', (px * 2, px * 2), (255, 255, 255, 0)); d = ImageDraw.Draw(im)
    d.text((px, px), s, font=f, fill=(22, 48, 128, 255), stroke_width=px // 28, stroke_fill=(226, 228, 226, 255), anchor='mm'); d.text((px, px), s, font=f, fill=(22, 48, 128, 255), anchor='mm'); return im.crop(im.getbbox())


def soft(d, w=.008): return np.clip(d / w + .5, 0, 1)[..., None]


def paint(work):
    B = A.Baked(work); b = B.base; x, y, h = B.x, B.y, B.z; s = B.skin; nac = B.low; fin = s & (B.ax < .75) & (h > 6.0) & (y < -8); stab = s & (y < -11.5) & (B.ax > .9) & (h > 4.3) & (h < 6) & (B.ax > 1.7); wing = s & ~nac & ~stab & (B.ax > 1.95) & (h > 3.9) & (y > -5); fus = s & ~nac & ~fin & ~stab & ~wing
    rise = .255 * np.maximum(0, -3.9 - y); u = h - rise; side = fus & (np.abs(B.nx) > .2) & (np.abs(B.ny) < .85) & (B.ax < 2.1); arc = np.arctan2(x, h - 2.85) * 1.95; fr = np.arange(-15, 15.5, .66)
    B.seams(side, y, [14.2, 12.3, 9.35, 6.6, 3.1, -.45, -4.0, -7.4, -10.8], .006, .8); B.seams(side, u, [1.75, 3.85], .005, .5); B.rivets(side, y, [v + d for v in fr for d in (-.03, .03)], arc, .075, .0065, .28); B.rivets(side, u, [1.8, 3.8, 2.3, 4.4], y, .075, .0065, .22)
    for cy in (8.74, -1.79): q = np.hypot(np.maximum(np.abs(y - cy) - .22, 0), np.maximum(np.abs(h - 2.89) - .28, 0)) - .10; B.seam(fus & (np.abs(B.nx) > .6), np.abs(q), .010, 1.2)
    ring = np.min([np.hypot(y - c, h - 2.89) for c in WIN], 0); B.seam(fus, np.abs(ring - .25), .007, .7)
    B.rivets(wing & (np.abs(B.nz) > .7), B.ax, np.arange(2.3, 18.6, .6), y, .075, .0065, .28); B.seams(wing & (np.abs(B.nz) > .5), B.ax, [3.4, 6.9, 11.6, 15.2], .0055, .7); B.seams(nac, y, [5.35, 4.6, 3.4], .005, .7); B.rivets(nac, y, [5.28, 4.53, 3.33], h, .06, .0055, .3)
    B.rivets(fin, h, np.arange(6.6, 10.2, .5), y, .075, .0065, .28); B.rivets(stab, B.ax, np.arange(1.3, 6, .5), y, .075, .0065, .28); glare = fus & (y > 13.9 - B.ax * .15) & (y < 15.5) & (h < 3.9) & (h > 3.06 + (15.5 - y) * .12); A.save_nml(B, 'an12', np.where(glare, 30, 118))
    blade = B.cover & ~s & (b[..., 2] > b[..., 0] + 22) & (y > 3) & (B.ax > 2.3); wy = np.median(y[wing & (np.abs(B.ax - 13.4) < .15)]); print('крило', wy)
    tip = np.zeros(s.shape, bool)
    for c in (4.65, 9.57): e = s & (np.hypot(B.ax - c, h - 4.2) < .62) & (y > 4.5); print('кок', y[e].max()); tip |= e & (y > y[e].max() - .40)                                                                                              # носики коків
    rng = fin & (np.abs(h - 7.76) < .06); mid = (y[rng].min() + y[rng].max()) / 2; hb = np.arange(6.5, 10.2, .1); top = np.array([y[fin & (np.abs(h - v) < .06)].max() if (fin & (np.abs(h - v) < .06)).any() else np.nan for v in hb]); ok = np.isfinite(top); lead = fin & (h > 6.95) & (y > np.interp(h, hb[ok], top[ok]) - .30); print('кромка', top.round(2)); edge = (wing | fin | stab) & (B.ny > .6)
    for v in ('grey', 'blue', 'red', 'grey_26'):
        mil = v != 'red'; gr = v[:4] == 'grey'; n26 = v == 'grey_26'; t = np.broadcast_to(np.array((124, 126, 125) if n26 else (126, 132, 133) if gr else (222, 225, 224), np.float32), b.shape).copy()
        def lay(m, a, c): t[:] = np.where(m[..., None], t * (1 - a) + np.array(c, np.float32) * a, t)
        red, blue, end = (176, 44, 32), (52, 112, 168), soft(y + 13.6, .04); nose = np.interp(y, [13.6, 16.2], [0, -.12]); w = u - nose - (0 if mil else np.interp(y, [-12.2, -8], [.29, 0])); band = lambda lo, hi, c: lay(fus, soft(np.minimum(w - lo, hi - w)) * end, c)
        if n26:
            t[edge] = (166, 170, 171); t[lead] = (150, 153, 153); t[(wing | stab) & (B.nz < -.3)] = (116, 118, 118); t[(wing & (B.ax > 18.35)) | (stab & (B.ax > 5.85)) | (fin & (h > hb[ok].max() - .02))] = (158, 38, 30); lay(tip, 1., (30, 62, 148))
        elif gr: t[fin & (h > 6.3)] = (103, 109, 111); t[edge] = (116, 121, 123); t[lead] = (190, 194, 195); t[(wing | stab) & (B.nz < -.3)] = (114, 120, 121); lay(tip, 1., (46, 48, 52))
        else:
            lay(fus, soft((2.74 if mil else 2.45) - w), (134, 140, 143) if mil else (122, 128, 132)); t[wing] = (196, 199, 200); t[(wing | stab) & (B.nz < -.3)] = (112, 117, 121); t[edge] = (140, 145, 149); t[(wing & (B.ax > 18.25)) | (stab & (B.ax > 5.75))] = (140, 34, 30) if mil else red; t[nac] = (170, 174, 176) if mil else (186, 190, 192)
            if mil: band(2.88, 3.23, blue); band(2.79, 2.83, blue); band(3.28, 3.32, blue); lay(tip, 1., (44, 104, 160))
            else: band(2.62, 3.14, red); band(2.50, 2.56, red); lay(nac, soft(np.minimum(h - 4.20, 4.27 - h)), red)
        lay(fus & (y > 13.4) & (y < 15.5), soft(np.minimum(h - 3.06 - (15.5 - y) * .12, 3.9 - h)) * soft(y - 13.9 + np.abs(x) * .15, .05), (34, 36, 40)); rgb = B.skin_rgb(t, .8, .035)
        old = rgb.copy()
        if mil: A.side_decal(B, rgb, A.M.shield(), mid, 7.76, 1.65, fin & (np.abs(B.nx) > .5)); rgb[fin] = (rgb + (old - rgb) * (.3 if gr else 0))[fin]; A.M.decal(rgb, None, wing & (np.abs(B.nz) > .6), np.sign(x) * np.sign(B.nz) * (B.ax - 13.4) / 1.3 + .5, (wy - y) / 1.3 + .5, A.M.roundel(), True)
        if n26: print('номер', A.side_decal(B, rgb, number('26').transpose(Image.Transpose.FLIP_LEFT_RIGHT), -5.2, 3.25, 1.0, fus & (np.abs(B.nx) > .3)))
        if not mil: A.side_decal(B, rgb, A.flag(), -12.7, 8.35, .85, fin & (np.abs(B.nx) > .5))
        if v != 'blue': rgb[blade] = (50, 52, 56)
        if gr: e = B.cover & ~s & (y > 3) & (B.ax > 2.3) & (b[..., 0] > 150) & (b[..., 2] < 120); rgb[e] = (206, 168, 30) if n26 else (186, 186, 176)                                                  # кінці лопатей світлі
        hub = B.cover & ~s & (h < 1.1) & (b[..., 1] > b[..., 0] * 1.35 + 6); g = b[..., 1:2]; rgb[hub] = ((g * np.array((.45, .8, .5)) if mil else g * 1.25 + 30) + 0 * b)[hub]
        A.save(B, 'an12_' + v, rgb, 4096, .35)
    z = A.level(dict(np.load(os.path.join(work, 'bake', 'mesh.npz'))), 6.); A.mesh_out(z, B.N, [('an12_' + v,) * 2 for v in ('grey', 'blue', 'red', 'grey_26')], 'an12_NML', 450, 6000)


if __name__ == '__main__': prep(*ARGS[1:3]) if ARGS[0] == 'prep' else paint(ARGS[1])
