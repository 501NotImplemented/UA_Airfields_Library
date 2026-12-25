"""Су-24М на стоянці: aircraft/su24m_grey (сірий, світлий низ і ніс) і aircraft/su24m_pixel (цифровий камуфляж).

Основа: «Sukhoi Su-24M ‘Fencer-D’ — Red 44» автора mgg8, CC0 1.0, https://sketchfab.com/3d-models/sukhoi-su-24m-fencer-d-red-44-e1869b6dfffc4014b6a9547c2940644f
Зміни: без зірок, номерів і емблем; доріблено шасі (prep_su24.py); сітку спрощено й розгорнуто в один атлас (aircraft_bake.py); фарбу, шви, лючки, заклепки,
бруд і знаки України намальовано тут за фото літаків 7-ї бригади з Commons (категорія Sukhoi Su-24 in Ukrainian service). На повітрозабірниках і соплах червоні заглушки.
Осі: x праворуч, y ніс, z вгору; центр довжини й розмаху в нулі, колеса на z = 0.
Запуск: 1) blender -b --factory-startup --python prep_su24.py -- робоча_тека модель.glb
        2) blender -b --factory-startup --python aircraft_bake.py -- робоча_тека/cfg.json
        3) python make_su24.py paint робоча_тека [тека виводу]   (mesh замість paint: лише геометрія)
Су-24МР (розвідник): paintmr або meshmr замість paint чи mesh, пише aircraft/su24mr_grey і su24mr_pixel з тієї самої запечки. Відмінності в su24mr_parts.py."""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ARGS = sys.argv[1:]; sys.argv = [sys.argv[0]] + ARGS[2:]
import su24mr_parts as RECON
import make_mig29 as M                                                                                # знаки, шум, розмиття, поля островів
from library_paths import object_path, texture_path

MR = ARGS[0].endswith('mr'); NAME = 'su24mr_' if MR else 'su24m_'
K = 300                                                                                               # пікселів на метр у кресленнях швів


# ---------------------------------------------------------------- креслення швів: бік (y, z), верх і низ (|x|, y)
class Sheet:
    """три шари: line (шви), rivet (заклепки), tone (панелі трохи різного тону)"""
    def __init__(s, w, h, o):
        s.o = o; s.size = (int(w * K), int(h * K)); s.line, s.rivet, s.tone = (Image.new('L', s.size, v) for v in (0, 0, 128)); s.l, s.r, s.t = (ImageDraw.Draw(i) for i in (s.line, s.rivet, s.tone)); s.rng = np.random.default_rng(int(w * 10 + h))
    def p(s, q): return ((q[0] - s.o[0]) * K, s.size[1] - (q[1] - s.o[1]) * K)
    def seam(s, *pts, w=.009, rivets=.075, off=.028, v=255):
        s.l.line([s.p(q) for q in pts], fill=v, width=max(1, round(w * K)), joint='curve')
        if rivets:
            for a, b in zip(pts, pts[1:]):
                a, b = np.array(a, float), np.array(b, float); d = b - a; L = np.hypot(*d); e = d / max(L, 1e-6); n = np.array([-e[1], e[0]])
                for t in np.arange(rivets / 2, L, rivets):
                    for k in (-1, 1): s.dot(a + e * t + n * off * k)
    def dot(s, q, r=.0048, v=255): x, y = s.p(q); r *= K; s.r.ellipse([x - r, y - r, x + r, y + r], fill=v)
    def hatch(s, c, w, h, r=.04, step=.07, skew=0):
        """лючок: контур, гвинти по краю, свій тон"""
        x0, y0, x1, y1 = c[0] - w / 2, c[1] - h / 2, c[0] + w / 2, c[1] + h / 2; a, b = s.p((x0, y1)), s.p((x1, y0)); s.t.rounded_rectangle([*a, *b], r * K, fill=int(128 + s.rng.normal(0, 22))); s.l.rounded_rectangle([*a, *b], r * K, outline=255, width=max(1, round(.008 * K)))
        g = .024
        for t in np.arange(x0 + r, x1 - r + .001, step):
            for y in (y0 + g, y1 - g): s.dot((t, y), .0062)
        for t in np.arange(y0 + r, y1 - r + .001, step):
            for x in (x0 + g, x1 - g): s.dot((x, t), .0062)
    def ring(s, c, r, v=255):
        x, y = s.p(c); q = r * K; s.l.ellipse([x - q, y - q, x + q, y + q], outline=v, width=3)
        for a in np.linspace(0, 2 * np.pi, max(6, int(r * 70)), endpoint=False): s.dot((c[0] + (r - .015) * np.cos(a), c[1] + (r - .015) * np.sin(a)), .005)
    def patch(s, pts): s.t.polygon([s.p(q) for q in pts], fill=int(128 + s.rng.normal(0, 13)))
    def done(s): return [np.asarray(i.filter(ImageFilter.GaussianBlur(.8))).astype(np.float32) / 255 for i in (s.line, s.rivet, s.tone)]
    def at(s, a, u, v):
        x = np.clip(((u - s.o[0]) * K).astype(int), 0, s.size[0] - 1); y = np.clip((s.size[1] - (v - s.o[1]) * K).astype(int), 0, s.size[1] - 1); return a[y, x]


FR = [9.2, 8.1, 7.02, 6.35, 5.75, 5.05, 4.3, 3.62, 2.9, 2.1, 1.35, .6, -.25, -1.1, -1.95, -2.8, -3.65, -4.5, -5.35, -6.2, -7.05, -7.9, -8.75, -9.6, -10.25]      # шпангоути
def lerp(a, b, t): return tuple(a[i] + (b[i] - a[i]) * t for i in range(2))


def side():
    s = Sheet(25, 6.5, (-12.5, 0))
    for a, b in zip(FR[3:], FR[4:]):
        for z0, z1 in ((1.25, 1.72), (1.72, 2.36), (2.36, 3.4)): s.patch([(a, z0), (b, z0), (b, z1), (a, z1)])
    for y in FR[3 if MR else 2:]: s.seam((y, 1.2), (y, 2.84 if y < 2.9 else 3.5), rivets=.07)
    s.seam((7.02, 1.72), (2.9, 1.70), (-5.35, 1.74), (-10.6, 1.86)); s.seam((7.02, 2.36), (2.9, 2.40), (-5.35, 2.36), (-10.6, 2.38)); s.seam((6.2, 2.86), (2.9, 2.84)); s.seam((3.9, 3.12), (-5.3, 2.98), rivets=.09)
    for c, w, h in (((6.0, 2.06), .34, .46), ((5.36, 2.10), .42, .42), ((4.66, 2.08), .62, .44), ((4.64, 1.46), .7, .30), ((5.36, 1.50), .40, .26), ((3.95, 2.12), .40, .50), ((3.95, 2.62), .46, .24), ((3.22, 2.06), .50, .44), ((3.2, 1.5), .42, .26), ((6.0, 2.62), .30, .18), *(() if MR else (((6.7, 1.95), .36, .5),)),
                    ((1.7, 2.08), .46, .42), ((1.0, 2.5), .44, .24), ((.95, 1.52), .52, .26), ((.15, 2.06), .58, .42), ((-.7, 1.54), .5, .24), ((-.68, 2.6), .42, .26), ((-1.5, 2.06), .56, .44), ((-2.35, 2.5), .48, .24), ((-3.2, 2.06), .60, .44), ((-4.05, 1.56), .50, .22), ((-4.9, 2.06), .58, .42), ((-5.8, 2.08), .56, .40),
                    ((-6.6, 2.60), .50, .24), ((-7.45, 2.08), .62, .40), ((-8.3, 2.08), .56, .40), ((-9.15, 2.10), .54, .38), ((-8.3, 2.60), .46, .20)): s.hatch(c, w, h)
    for c, r in (((4.98, 2.62), .07), ((2.5, 1.55), .075), ((.5, 2.62), .07), ((-2.0, 1.52), .07), ((-5.0, 2.62), .075), ((-7.0, 1.58), .07), ((3.4, 2.7), .06)): s.ring(c, r)
    for q in ((4.2, 2.5), (1.4, 1.9), (-3.9, 2.2), (-6.4, 1.95)): s.l.rectangle([*s.p((q[0] - .09, q[1] + .03)), *s.p((q[0] + .09, q[1] - .03))], fill=230)
    # кіль: передня кромка (-5.5, 3.0) - (-7.35, 3.8) - (-11.4, 6.1), задня (-11.1, 3.4) - (-12.2, 6.0)
    LE = lambda z: np.interp(z, [3.0, 3.8, 6.1], [-5.5, -7.35, -11.4]); TE = lambda z: np.interp(z, [3.4, 6.0], [-11.1, -12.2]); s.seam((LE(3.2) - .22, 3.2), (LE(3.8) - .22, 3.8), (LE(5.8) - .16, 5.8), rivets=.08)
    for z in (3.45, 3.95, 4.4, 4.85, 5.3, 5.62): s.seam((LE(z), z), (TE(z), z), rivets=.075)
    for f in (.22, .40, .58): s.seam(*[(LE(z) + (TE(z) - LE(z)) * f, z) for z in (3.5, 4.5, 5.62)], rivets=.085)
    s.seam((-10.12, 3.45), (-11.46, 5.62), w=.018, rivets=.06, off=.04); s.seam((-11.46, 5.62), (TE(5.62), 5.62), w=.018, rivets=0); s.seam((-5.6, 3.12), (-9.7, 3.22), rivets=.08)
    for c, w, h in (((-8.6, 3.68), .5, .26), ((-9.55, 3.68), .42, .24), ((-9.3, 4.62), .3, .2), ((-10.5, 5.46), .34, .18)): s.hatch(c, w, h)
    if MR: RECON.nose_side(s)
    for z in (3.9, 4.7, 5.25): y = -10.12 - (z - 3.45) / 2.17 * 1.34; s.l.rectangle([*s.p((y - .05, z + .035)), *s.p((y + .05, z - .035))], fill=255)
    return s


def plan(top):
    s = Sheet(9, 25, (0, -12.5))                                                                      # |x| вправо, y вгору
    for a, b in zip(FR[3:], FR[4:]): s.patch([(0, a), (.45, a), (.45, b), (0, b)]); s.patch([(.45, a), (1.3, a), (1.3, b), (.45, b)])
    for y in FR[2:]: s.seam((0, y), (.9 if y > 2.9 else 1.45, y), rivets=.07)
    s.seam((.30, 7.0), (.36, 3.9)) if not top else None; s.seam((.36, 3.7), (.36, -5.4), (.30, -7.0), (.34, -10.6)); s.seam((.82, -5.4), (.80, -10.5))
    # центроплан: від (0.9, 2.9) до (2.55, -1.5)
    G = lambda y: np.interp(y, [-1.5, 2.9], [2.55, .9]); s.seam(*[(G(y) - .13, y) for y in (2.4, -1.4)], rivets=.08)
    for y in (1.35, .6, -.25, -1.1, -1.95, -2.8, -3.65, -4.5): s.seam((.85, y), (min(G(max(y, -1.5)), 2.55) if y > -1.95 else 1.9, y), rivets=.075)
    s.seam((1.28, 1.6), (1.28, -5.4)); s.seam((1.75, .1), (1.75, -4.5))
    # консоль: передня (2.6, -2.0) - (8.4, -3.7), задня (1.9, -5.05) - (8.4, -4.95)
    LE = lambda x: -2.0 - (x - 2.6) / 5.8 * 1.7; TE = lambda x: -5.05 + (x - 1.9) / 6.5 * .1; C = lambda x, f: (x, LE(x) + (TE(x) - LE(x)) * f)
    for x in np.arange(2.75, 8.7, .62): s.seam(C(x, 0), C(x, 1), rivets=.07)
    for a, b in zip(np.arange(2.75, 8.2, .62), np.arange(3.37, 8.8, .62)):
        for f0, f1 in ((.13, .4), (.4, .66)): s.patch([C(a, f0), C(b, f0), C(b, f1), C(a, f1)])
    for f, w, r in ((.13, .016, .06), (.4, .009, .07), (.66, .009, .07)): s.seam(C(2.65, f), C(8.55, f), w=w, rivets=r)
    if top: s.seam(C(2.75, .60), C(6.6, .60), w=.014, rivets=0); [s.seam(C(x, .60), C(x, .70), w=.014, rivets=0) for x in (2.75, 4.65, 4.72, 6.6)]
    s.seam((2.74, -4.04), (5.29, -4.14), (8.08, -4.25), w=.022, rivets=.06, off=.045); [s.seam((x, -4.04 - (x - 2.74) * .04), (x, TE(x)), w=.02, rivets=0) for x in (2.74, 5.29, 8.08)]
    for x in (3.5, 4.4, 5.9, 7.2): s.hatch((x, (C(x, .28)[1])), .30, .20)
    # стабілізатор: (1.25, -7.0) - (4.1, -10.0), задня y -10.65
    L2 = lambda x: -7.0 - (x - 1.25) / 2.85 * 3.0; D = lambda x, f: (x, L2(x) + (-10.65 - L2(x)) * f)
    for x in (1.7, 2.2, 2.7, 3.2, 3.7): s.seam(D(x, 0), D(x, 1), rivets=.07)
    for f in (.16, .5, .78): s.seam(D(1.3, f), D(4.05, f), rivets=.075)
    if MR: RECON.nose_plan(s, top)
    if top:
        for c, w, h in (((.0, 3.2), .5, .5), ((0, 1.0), .56, .5), ((0, -.7), .5, .46), ((0, -2.4), .54, .5), ((0, -4.1), .5, .5), ((.62, 1.0), .3, .4), ((.62, -1.5), .3, .5), ((.62, -3.2), .3, .5), ((.62, -6.6), .36, .5), ((.62, -8.3), .36, .5), ((1.5, -.7), .3, .36), ((1.55, -3.2), .24, .4)): s.hatch(c, w, h)
    else:
        for c, w, h in (((0, 6.7), .4, .4), *(() if MR else (((0, 3.2), .5, .5), ((0, 2.5), .42, .4))), ((.6, 1.75), .36, .46), ((0, .2), .46, .5), ((.62, -4.0), .44, .5), ((.62, -5.8), .46, .56), ((.62, -7.5), .46, .56), ((.62, -9.2), .46, .5), ((0, -6.6), .3, .5), ((0, -8.3), .3, .5)): s.hatch(c, w, h)
        for a in ((.32, 5.95), (1.22, -.35)): w = a[0] - (0 if a[0] < 1 else .86); s.l.rectangle([*s.p((a[0] - w, a[1])), *s.p((a[0], a[1] - (1.5 if a[0] < 1 else 2.2)))], outline=255, width=5)
        for c in ((.2, 1.1), (.75, -5.0), (.2, -4.6)): s.ring(c, .075)
    return s


def sample(pos, nor):
    """шви, заклепки й тон панелей у пікселях атласу: проєкцію вибирає нормаль"""
    out = np.zeros(pos.shape[:2] + (3,), np.float32); x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]; lat = np.abs(nor[..., 0]) > .72; fin = (z > 3.02) & (y < -5.4) & (np.abs(x) < .3) & (np.abs(nor[..., 0]) > .3)
    for k, s in ((lat | fin, side()), (~(lat | fin) & (nor[..., 2] > 0), plan(True)), (~(lat | fin) & (nor[..., 2] <= 0), plan(False))):
        u, v = (y[k], z[k]) if s.o[1] == 0 else (np.abs(x[k]), y[k])
        for i, a in enumerate(s.done()): out[k, i] = s.at(a, u, v)
    return out


# ---------------------------------------------------------------- фарба
def warning(px=500):
    """жовтий трикутник із чорними смугами й червоним краєм: небезпека повітрозабірника, вершиною до носа"""
    im = Image.new('RGBA', (px, px), (0, 0, 0, 0)); d = ImageDraw.Draw(im); T = [(px * .98, px / 2), (px * .04, px * .04), (px * .04, px * .96)]; d.polygon(T, fill=(176, 44, 38, 255)); c = np.mean(T, 0); t = [tuple(c + (np.array(q) - c) * .74) for q in T]; m = Image.new('L', im.size, 0); ImageDraw.Draw(m).polygon(t, fill=255)
    f = Image.new('RGBA', im.size, (222, 176, 40, 255)); e = ImageDraw.Draw(f); [e.rectangle([px * a, 0, px * (a + .075), px], fill=(26, 26, 26, 255)) for a in (.16, .32, .48, .64)]; im.paste(f, mask=m); return im


def paint(work):
    B = os.path.join(work, 'bake'); load = lambda f: np.asarray(Image.open(os.path.join(B, f)).convert('RGB')).astype(np.float32)
    base, mr, nrm = load('base.png'), load('mr.png'), load('nrm.png'); ao = load('ao.png')[..., 0] / 255; pos = np.load(os.path.join(B, 'pos.npy')).astype(np.float32); nor = np.load(os.path.join(B, 'nor.npy')).astype(np.float32); N = len(base)
    cover = np.abs(nor).sum(2) > .2; x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]; ax = np.abs(x); L = base.mean(2); sat = base.max(2) - base.min(2); nz = nor[..., 2]
    gear = ((z < 1.34) & (ax > .9) & (y < -1.25) & (y > -3.6)) | ((z < .86) & (y > 4.5) & (y < 6.1)) | ((z < 1.28) & (ax < .27) & (y > 4.5) & (y < 6.1))
    cabin = cover & (y > 3.85) & (y < 6.0) & (ax < .56) & (z > 2.03) & ((L < 95) | (sat > 45)); probe = (y > 10.28)
    skin = cover & (L > 95) & (sat < 45) & ~gear & ~probe & ~((y < -10.78) & (z < 2.95))
    S = sample(pos, nor) * skin[..., None]; line, riv, tone = S[..., 0], S[..., 1], np.where(skin, S[..., 2], .5)
    p = pos[skin]; n = nor[skin]; rnd = lambda cell, sc, seed: M.noise3(p, cell, sc, seed)
    dirt = np.zeros((N, N), np.float32); dirt[skin] = .6 * rnd(.02, (.10, .9, .10), 3) + .5 * rnd(.02, (.35, .5, .35), 4) + .25 * rnd(.012, (.03, .12, .03), 6)      # смуги вздовж потоку, плями, дрібне
    grime = M.blur(line, 5) * 1.6 + M.blur(line + riv * .5, 14) * 1.2
    soot = np.clip((-8.2 - y) / 2.4, 0, 1) * np.clip((3.0 - z) / .8, 0, 1) + .5 * np.clip(-nz, 0, 1) * np.clip((-2 - y) / 7, 0, 1); walk = np.clip(nz, 0, 1) * (ax > .8) * (ax < 2.5) * (y < 2.2) * (y > -4.8)
    metal = skin & (y < -9.62) & (z < 2.93) & (ax < 1.42); wheels = {}
    for nm, cy, cz, R, rh, mx in (('m', -2.995, .465, .465, .262, (1.25, 2.02)), ('n', 5.455, .325, .325, .183, (.03, .27))):
        r = np.hypot(y - cy, z - cz); k = cover & (r < R + .012) & (ax > mx[0]) & (ax < mx[1]) & ((L < 45) & (r > rh - .02) | (sat > 40)); wheels[nm] = (k, r, np.arctan2(z - cz, y - cy), R, rh, ((1.455, 1.86) if nm == 'm' else (.155,)))
    sw = M.swatches(N); h = -.9 * line + .35 * riv                                                     # висота: шви втиснуті, головки заклепок виступають
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * .5; gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * .5
    for a, d in ((0, 1), (0, -1), (1, 1), (1, -1)): e = ~np.roll(skin, d, a); gx[e] = 0; gy[e] = 0
    for v in ('grey', 'pixel'):
        rgb = base.copy(); light = np.array([190, 193, 192], np.float32); col = np.empty((len(p), 3), np.float32); low = (n[:, 2] < -.42) | (p[:, 2] < 1.5); pz, py, pa = p[:, 2], p[:, 1], np.abs(p[:, 0]); fin = (pz > 3.1) & (py < -5.3) & (pa < .16); lead = np.interp(pz, [3.0, 3.8, 6.1], [-5.5, -7.35, -11.4]) - py
        if v == 'grey':
            col[:] = (106, 114, 123); col[low] = light; col[py > 6.35] = (200, 202, 199); col[py > 7.03] = (186, 187, 182); col[fin & (lead < .20)] = (194, 197, 196); col[fin & (pz > 5.8)] = (194, 197, 196); col[fin & (pz > 6.05)] = (72, 77, 81)
            if MR: col[py > 5.62] = (203, 204, 200); col[py > RECON.CONE] = (190, 190, 184)
            w = (pa > 2.6) & (py < -1.8) & (py > -5.2) & ((-2.0 - (pa - 2.6) / 5.8 * 1.7 - py) < .16); col[w] = (186, 189, 189)
        else:
            f = rnd(.17, (1.5, 1.9, 1.0), 15) + .42 * rnd(.17, (.5, .6, .4), 19); q = np.quantile(f, (.13, .32, .47) if MR else (.24, .48, .64)); col[:] = np.select([(f < q[0])[:, None], (f < q[1])[:, None], (f < q[2])[:, None]], [np.array(c, np.float32) for c in (RECON.PIXEL if MR else ((54, 63, 73), (104, 117, 131), (146, 156, 165)))], np.array((206, 209, 208) if MR else (192, 196, 195), np.float32))
            col[low] = (176, 181, 182); col[py > (RECON.CONE if MR else 7.03)] = (84, 88, 90) if MR else (70, 75, 78); col[fin & (pz > 6.0)] = (66, 72, 76); col[(py > 6.2) & (py < (RECON.CONE if MR else 7.03)) & (n[:, 2] > (.74 if MR else .5)) & (pa < .42)] = (46, 49, 52) if MR else (34, 36, 37)
        t = 1 + (tone[skin] - .5) * .36 + dirt[skin] * .06 - np.clip(grime[skin], 0, 1) * .22 - walk[skin] * np.clip(.10 + .10 * dirt[skin], 0, .3) - np.clip(soot[skin], 0, 1) * (.30 + .10 * dirt[skin]); col *= np.clip(t, .4, 1.2)[:, None]; col += (np.array([112, 104, 92], np.float32) - col) * np.clip(dirt[skin] * .09, 0, .22)[:, None]
        rgb[skin] = col; shade = np.ones((N, N), np.float32); shade[skin] = t; rgb[cabin] *= .72
        deck = skin & (y > 5.55) & (y < 6.17) & (ax < np.interp(y, [5.55, 6.17], [.42, .26])) & (nz > .5) & (z < 2.95); rgb[deck] = (34, 36, 37)                # палуба під лобовим склом

        def put(k, u, v, im):
            ok = k & (u >= 0) & (u < 1) & (v >= 0) & (v < 1); al = np.asarray(im)[..., 3]; ok[ok] = al[(v[ok] * al.shape[0]).astype(int), (u[ok] * al.shape[1]).astype(int)] > 128; rgb[ok] = 128 * shade[ok][:, None]      # рівний тон, щоб камуфляж не проступав крізь знак
            return M.decal(rgb, None, k, u, v, im)
        k = metal; heat = np.clip((-9.62 - y[k]) / 1.1, 0, 1)[:, None]; c = np.array([118, 118, 116], np.float32) * (1 - heat) + np.array([92, 84, 78], np.float32) * heat; rgb[k] = c * np.clip(1 + (tone[k] - .5) * .9 + dirt[k] * .09, .5, 1.3)[:, None]
        # написи й знаки обслуговування: маленькі плашки без тексту, червоні штрихи «не ставати»
        lat = skin & (np.abs(nor[..., 0]) > .6); orange = (206, 132, 44) if v == 'pixel' else (172, 58, 48)
        for cy, cz, a, b in ((5.52, 2.50, .15, .05), (4.02, 1.86, .12, .045), (4.75, 1.74, .16, .04), (3.5, 2.5, .10, .06), (1.5, 1.78, .16, .05), (.55, 1.78, .12, .04), (-.3, 2.52, .12, .05), (-1.9, 1.80, .16, .045), (-4.3, 2.46, .14, .05), (-5.3, 1.80, .16, .05), (-6.9, 2.46, .12, .04), (-8.0, 1.78, .14, .045), (-8.0, 3.45, .12, .04), (-9.9, 3.62, .10, .04)):
            k = lat & (np.abs(y - cy) < a / 2) & (np.abs(z - cz) < b / 2); e = k & ((np.abs(np.abs(y - cy) - a / 2) < .008) | (np.abs(np.abs(z - cz) - b / 2) < .008)); rgb[k] = np.array(orange) * .95; rgb[e] = rgb[e] * .55
        up = skin & (nz > .6); d = np.abs(y - (-2.0 - (ax - 2.6) / 5.8 * 1.7 - .42)); k = up & (ax > 2.9) & (ax < 8.2) & (d < .009) & (np.mod(ax, .24) < .15); rgb[k] = (150, 52, 46)
        d = np.abs(y - (-4.04 - (ax - 2.74) * .04 + .10)); k = up & (ax > 2.8) & (ax < 8.0) & (d < .009) & (np.mod(ax, .24) < .15); rgb[k] = (150, 52, 46)
        wing = skin & (np.abs(ax - 6.3) < .6) & (np.abs(y + 3.9) < .6) & (np.abs(nz) > .7); c = [put(wing, (ax - 6.3) / 1.0 + .5, (y + 3.9) / 1.0 + .5, M.roundel())]
        keep = M.BLUE, M.YELLOW; M.BLUE, M.YELLOW = (22, 46, 92), (206, 154, 46); sh = M.shield(); M.BLUE, M.YELLOW = keep                                      # на кілях Су-24 щит темно-синій із золотом
        k = skin & (z > 3.5) & (ax < .2) & (np.abs(nor[..., 0]) > .6); c.append(put(k, (y + 9.5) / (1.1 * .716) + .5, -(z - 4.3) / 1.1 + .5, sh))
        k = skin & (ax > 1.40) & (np.abs(nor[..., 0]) > .6); c.append(put(k, (y - 1.96) / .44 + .5, -(z - 2.06) / .44 + .5, warning())); print(v, 'знаки, px', c)
        rgb *= (1 - np.clip(line * .50 + riv * .26, 0, .7))[..., None]
        if MR: RECON.windows(rgb, skin, pos, nor)
        # колеса
        for nm, (k, r, a, R, rh, xc) in wheels.items():
            hub = k & (sat > 40); tyre = k & ~hub; q = r[hub] / rh; c = np.where((q > .9)[:, None], (104, 108, 98), (66, 78, 66)).astype(np.float32); c[(q > .86) & (q < .9)] = (30, 32, 30)
            hole = np.abs(np.mod(a[hub] * 10 / (2 * np.pi), 1) - .5); c[(np.abs(q - .70) < .085) & (hole < .22)] = (24, 25, 24); bolt = np.abs(np.mod(a[hub] * 12 / (2 * np.pi) + .5, 1) - .5); c[(np.abs(q - .45) < .035) & (bolt < .12)] = (150, 152, 148); c[q < .24] = (128, 131, 128); c[(q > .24) & (q < .28)] = (32, 34, 32); rgb[hub] = c * (1 + .12 * np.sin(a[hub] * 3 + 1))[:, None]
            s = (R - r[tyre]) / (R - rh); c = np.full((tyre.sum(), 3), 40, np.float32); c[s > .22] = (47, 46, 44); c[(np.abs(s - .36) < .02) | (np.abs(s - .82) < .03)] = (28, 28, 28); g = np.min([np.abs(np.abs(ax[tyre] - m) - o) for m in xc for o in (.012, .05)], 0); c[(s < .12) & (g < .006)] = (16, 16, 16); dust = np.clip(.25 - s, 0, .25) * 1.4; c += (np.array([112, 104, 90]) - c) * dust[:, None]; rgb[tyre] = c
        k = cover & gear & ~wheels['m'][0] & ~wheels['n'][0] & (L > 95); rgb[k] *= .86
        rgb = M.extend(rgb * (.45 + .55 * ao[..., None]), cover); im = np.concatenate([rgb, np.full((N, N, 1), 255, np.float32)], 2).clip(0, 255).astype(np.uint8)
        for sx, sy, c in sw.values(): im[sy:sy + 48, sx:sx + 48] = c
        if MR: RECON.strip(im, v)
        Image.fromarray(im, 'RGBA').save(texture_path(NAME + v + '.png'), compress_level=7)
    gl = np.clip(255 - mr[..., 1], 12, 215); me = mr[..., 0] * .85; gl[skin] = np.clip(88 + dirt[skin] * 12 - grime[skin] * 30, 30, 130); me[skin] = 0; gl[metal] = 130; me[metal] = 120
    for k, r, a, R, rh, xc in wheels.values(): gl[k] = np.where(sat[k] > 40, 90, 24); me[k] = 0
    nx, ny = nrm[..., 0].copy(), nrm[..., 1].copy(); nx[skin] = (nx - gx * 120)[skin]; ny[skin] = (ny + gy * 120)[skin]; nm = M.extend(np.stack([nx, ny, me, gl], 2), cover)
    for sx, sy, c in sw.values(): nm[sy:sy + 48, sx:sx + 48] = (128, 128, 0, 240)
    if MR: RECON.strip_nml(nm)
    Image.fromarray(nm.clip(0, 255).astype(np.uint8), 'RGBA').resize((N // 2, N // 2), Image.BOX).save(texture_path(NAME + 'NML.png'), compress_level=7); mesh_out(work, N)


def cockpit(a, N):
    """після запікання: козирок дошки вужчий за обшивку, за кріслами й уздовж порогів темні заглушки замість щілин"""
    t = a[..., :3]; lo, hi = t.min(1), t.max(1); k = (lo[:, 1] > 5.59) & (hi[:, 1] < 5.82) & (lo[:, 2] > 2.2) & (hi[:, 2] < 2.915) & (np.abs(t[..., 0]).max(1) < .45); a[k, :, 0] *= .80; print('козирок, граней', k.sum())
    w = np.abs(t[..., 0]).max(1); b = ((lo[:, 1] > 3.9) & (hi[:, 1] < 5.9) & (lo[:, 2] > 2) & (hi[:, 2] < 2.83) & (w > .44) & (w < .475))[:, None] & (t[..., 1] > 5.4) & (t[..., 2] > 2.5); a[..., 0][b] *= .70; print('борти кабіни, вершин', b.sum())
    h = (lo[:, 1] > 4.32) & (hi[:, 1] < 4.55) & (lo[:, 2] > 2.89) & (hi[:, 2] < 3.17) & (w > .12) & (w < .47); q = a[h, :, 0]; a[h, :, 0] = np.sign(q) * (.14 + (np.abs(q) - .13) * .68); print('підголівники, граней', h.sum())      # кути виступали крізь скло
    x, y, _ = M.swatches(N)['frame']; uv = ((x + 24) / N, 1 - (y + 24) / N); out = []
    def tri(p, q, r, toward):
        n = np.cross(np.subtract(q, p), np.subtract(r, p)); n = n / np.linalg.norm(n)
        if n @ (np.array(toward) - p) < 0: q, r, n = r, q, -n
        out.append(tuple((tuple(map(float, v)), tuple(map(float, n)), uv) for v in (p, q, r)))
    eye = (0, 5.0, 3.0); arch = [(.585 * np.cos(b), 3.975, 2.96 + .42 * np.sin(b)) for b in np.linspace(0, np.pi, 17)]; ring = [(.585, 3.975, 2.3)] + arch + [(-.585, 3.975, 2.3)]
    for p, q in zip(ring, ring[1:]): tri((0, 3.975, 2.7), p, q, eye)
    ys = [3.975, 4.25, 4.6, 5.0, 5.45, 5.85]; top = [(.585, 2.95), (.50, 2.90), (.47, 2.875), (.45, 2.855), (.40, 2.835), (.33, 2.815)]
    for s in (1, -1):
        for (y0, (x0, z0)), (y1, (x1, z1)) in zip(zip(ys, top), zip(ys[1:], top[1:])): p, q, u, v = (s * x0, y0, z0), (s * x1, y1, z1), (s * min(x0, .46), y0, 2.55), (s * min(x1, .46), y1, 2.55); tri(p, q, v, eye); tri(p, v, u, eye)
    return out


def mesh_out(work, N=4096):
    from xpobj import Mesh, write_obj8
    z = np.load(os.path.join(work, 'bake', 'mesh.npz')); x, y, _ = M.swatches(N)['glass']; guv = ((x + 24) / N, 1 - (y + 24) / N)
    def mesh(a, uv=None):
        m = Mesh(); m.tris += [tuple((q[:3], q[3:6], uv or (float(q[6]), float(q[7]))) for q in t) for t in a]; return m
    nr = z['near'].copy(); plug = cockpit(nr, N); near, far, g = mesh(nr), mesh(z['far']), mesh(z['glass'], guv); near.tris += plug; E = {v: (RECON.parts(v, 40, N), RECON.parts(v, 12, N)) if MR else ([], []) for v in ('grey', 'pixel')}
    def plus(m, t): q = Mesh(); q.tris += m.tris + t; return q
    for v in ('grey', 'pixel'): write_obj8(object_path('aircraft/' + NAME + v + '.obj'), [(a, b, [(plus(o, E[v][a > 0]), ['ATTR_no_blend\t0.5']), (g, ['ATTR_blend'])]) for a, b, o in ((0, 400, near), (400, 4000, far))], '../../textures/' + NAME + v + '.png', '../../textures/' + NAME + 'NML.png')
    print('трикутників', len(near.tris) + len(g.tris), len(far.tris) + len(g.tris), 'межі', z['near'][..., :3].min((0, 1)).round(2), z['near'][..., :3].max((0, 1)).round(2))


if __name__ == '__main__': (mesh_out if ARGS[0].startswith('mesh') else paint)(ARGS[1])
