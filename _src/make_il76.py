"""Іл-76 на стоянці: aircraft/il76_yellow (військовий, синьо-жовта стрічка), aircraft/il76_blue (військовий, синя стрічка), aircraft/il76_white (цивільний, синя стрічка, без кормової кабіни),
aircraft/il78_blue (заправник Іл-78: три підвісні заправні агрегати, корма без гармат).

Основа: «Ilyushin Il-76» автора helijah (Emmanuel Baranger), CC BY 4.0, https://sketchfab.com/3d-models/ilyushin-il-76-ab71a5f790f940798cc755246a7a8a7f
Зміни: прибрано лівреї, знаки, написи й прилади кабіни, спрощено, текстури перепечено, нові лівреї, двері, шви, заклепки, знаки України; військовим добудовано кормову кабіну стрільця, заправнику - агрегати УПАЗ на пілонах.
Лівреї за фото українських машин (spotters.net.ua: 76413, 76777, 76699, UR-78786; Іл-78 - 76760, 76744, 76689), без номерів, назв і реєстрацій. Осі: x праворуч, y ніс, z вгору; колеса на z = 0.
Запуск: 1) python make_il76.py prep робоча_тека модель.glb   2) blender ... prep_glb.py -- робоча_тека/prep.json
        3) blender ... aircraft_bake.py -- робоча_тека/cfg.json   4) python make_il76.py paint робоча_тека [тека виводу]"""
import os
import sys

ARGS = sys.argv[1:]; sys.argv = [sys.argv[0]] + ARGS[3 if ARGS[0] == 'prep' else 2:]
import cv2
import numpy as np

import sf_aircraft as A

TURN, SCALE = 270, 1.
KEEP = (2, 3, 4, 5, 6, 26, 27, 29, 31) + tuple(range(7, 21))                                 # пульти, крісла, салон, скло, планер із шасі; решта - прилади


def prep(work, glb):
    a = A.arr(A.images(glb, work)[0]); L = a.mean(2); sat = a.max(2) - a.min(2); clean = cv2.erode(((L > 88) & (sat < 34)).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(np.float32)
    ref = A.M.blur(L * clean, 25) / np.maximum(A.M.blur(clean, 25), 1e-3); q = np.clip(L / np.maximum(ref, 1), .78, 1.18) * clean; fill = np.ones_like(L)
    for k in (61, 21, 7): m = A.M.blur(clean, k); fill = np.where(m > .02, A.M.blur(q, k) / np.maximum(m, 1e-3), fill)      # під старими смугами й написами рельєф береться від сусідів
    d = cv2.GaussianBlur(np.where(clean > 0, q, fill).astype(np.float32), (0, 0), 1.2)
    nac = np.zeros(L.shape, bool); nac[426:620, 733:] = True; B = (d * 128)[..., None]; r = np.concatenate([B * np.where(nac, .1, 1)[..., None], B * .1, B], 2); r[:128, :640] = a[:128, :640]      # уся обшивка - рельєф, гондоли - друга фарба
    f = A.write(r, os.path.join(work, 'skin.png')); P = lambda *n: ['DefaultWhite_%s.png' % k for k in n]
    A.config(work, glb, {'DefaultWhite': f}, ['Object_%d' % k for k in range(2, 41) if k not in KEEP], turn=TURN, scale=SCALE, glass=[['TransparentExt', 118]], far=8500, cage=.03, ray=.08,
             parts=[['skin', ['DefaultWhite'], 30000, 1], ['cabin', P('interior', 'overhead', 'panel', 'engineer', 'left', 'pedestal') + ['DefaultWhite_panel.png.001'], 4300, .25], ['small', P('seat'), 1900, .25]])


def soft(d, w=.028): return np.clip(d / w + .5, 0, 1)[..., None]


def tail_gun(B, z, guns):
    """корма Іл-76МД: куля установки під кабіною стрільця і дві гармати"""
    k = np.linspace(-1.1, np.pi / 2, 10); ball = A.patch(B, z, A.tube([(-20.36 - .33 * np.sin(q), .33 * np.cos(q) + .002) for q in k], (0, 5.95), 22), 78); gun = np.zeros(B.cover.shape, bool)
    for x in (-.14, .14) if guns else (): gun |= A.patch(B, z, A.tube([(-20.55, .045), (-20.9, .045), (-20.92, .03), (-21.2, .03), (-21.22, .04), (-21.33, .04), (-21.33, .002)], (x, 5.95), 8), 80)
    return ball, gun


def pods(B, z):
    """підвісні заправні агрегати: два під крилами й один зліва на кормі; повертає маски корпусів, повітрозабірників і конусів-датчиків"""
    body, dark, cone = (np.zeros(B.cover.shape, bool) for _ in range(3))
    for x, h, y0 in ((-16.4, 4.72, 2.75), (16.4, 4.72, 2.75), (-2.72, 5.42, -12.9)):
        T = lambda a, seg, px=52: A.patch(B, z, A.tube([(y0 - q, w) for q, w in a], (x, h), seg), px)
        body |= T([(0, .03), (.05, .12), (.18, .19), (.40, .235), (.66, .255), (.67, .31), (.82, .335), (1.3, .345), (2.2, .345)], 20) | T([(2.2, .345), (3.1, .345), (3.7, .325), (4.25, .28), (4.6, .25)], 20); dark |= T([(4.6, .25), (4.45, .215), (4.44, .02)], 16); cone |= T([(4.46, .05), (4.62, .07), (4.86, .20), (4.87, .17)], 14)
        for k in range(4):      # лопаті вітрянки за носовим коком
            c, d = np.cos(k * np.pi / 2 + .5), np.sin(k * np.pi / 2 + .5); sec = ((-.07, .05), (.012, .012), (.07, -.05), (-.012, -.012), (-.07, .05))
            dark |= A.patch(B, z, [[(x + c * q - d * p, y0 - .42 + w, h + d * q + c * p) for p, w in sec] for q in (.20, .48)], 60)
        ring = lambda y1, y2, w: [(w * np.sin(a) * (1 - .35 * max(0, -np.cos(a))), (y1 + y2) / 2 + (y1 - y2) / 2 * np.cos(a)) for a in np.linspace(0, 2 * np.pi, 15)]
        if x < -10 or x > 10: g = [[(x + p, y, q) for p, y in ring(y0 - .95 + e, y0 - 2.75 + e, .085)] for q, e in ((h + .30, 0), (5.15, .02), (5.62, .05))]
        else: g = [[(q, y, h + .02 + p) for p, y in ring(y0 - .95 + e, y0 - 3.55 + e, .10)] for q, e in ((x + .30, 0), (-1.9, .05), (-1.25, .12))]
        body |= A.patch(B, z, g, 45)
    return body, dark, cone


def paint(work):
    z0 = dict(np.load(os.path.join(work, 'bake', 'mesh.npz')))
    for kind in ('md', '78', ''):
        mil = kind != ''; tank = kind == '78'
        B = A.Baked(work); z = {k: v.copy() for k, v in z0.items()}; none = np.zeros(B.cover.shape, bool); ball, gun = tail_gun(B, z, not tank) if mil else (none, none); pb, pd, pc = pods(B, z) if tank else (none, none, none); own = pb | pd | pc
        x, y, h = (B.pos[..., i] for i in range(3)); nx, ny, nz = (B.nor[..., i] for i in range(3)); B.x, B.y, B.z, B.nx, B.ny, B.nz = x, y, h, nx, ny, nz; b, s, ax = B.base, B.skin & ~own, B.ax
        nac = B.low & s; stab = s & ~nac & (h > 13.45) & (y < -10); fin = s & ~stab & (ax < .62) & (h > 7.35) & (y < -8.5) & ~ball & ~gun; wing = s & ~nac & ~stab & (ax > 2.45) & (h > 3.4) & (y > -13); pod = s & (ax > 1.9) & (h < 3.4) & ~nac & (y < 12); fus = s & ~nac & ~stab & ~fin & ~wing & ~ball & ~gun & ~pod
        side = fus & (np.abs(nx) > .2) & (np.abs(ny) < .85); rise = .0925 * np.logaddexp(0, (-2.5 - y) * 1.1) / 1.1; u = h - rise; arc = np.arctan2(x, h - 4.0) * 2.4; fr = np.arange(-20, 21, .68)
        B.seams(side, y, [21.35, 17.2, 12.6, 9.6, 6.3, 2.2, -2.1, -6.5, -10.9, -15.2], .006, .8); B.seams(side, u, [2.45, 5.35], .005, .5); B.rivets(side, y, [v + d for v in fr for d in (-.035, .035)], arc, .08, .0065, .26); B.rivets(side, u, [2.5, 5.3, 3.2, 5.9], y, .08, .0065, .2)
        door = np.hypot(np.maximum(np.abs(y - 15.0) - .36, 0), np.maximum(np.abs(h - 3.52) - .87, 0)) - .16; dm = fus & (np.abs(nx) > .5); B.seam(dm, np.abs(door), .010, 1.2)
        B.rivets(wing & (np.abs(nz) > .7), ax, np.arange(2.9, 25, .7), y, .08, .0065, .26); B.seams(wing & (np.abs(nz) > .5), ax, [4.6, 8.4, 12.5, 16.5, 20.6], .0055, .7); B.seams(nac, y, [9.4, 8.2, 6.6, 5.2], .005, .7); B.rivets(nac, y, [9.3, 8.1, 6.5], h, .06, .0055, .3); B.rivets(fin, h, np.arange(7.9, 13.4, .55), y, .08, .0065, .26); B.rivets(stab, ax, np.arange(.9, 8.6, .55), y, .08, .0065, .26)
        wind = none.copy()
        if mil: wind = s & (np.abs(nx) > .8) & (np.abs(y + 18.78) < .24) & (np.abs(h - 7.48) < .19) | (fus | fin) & (ny < -.2) & (y < -19.3) & (h > 6.62) & (h < 7.36) & (np.abs(ax - .27) < .21)      # скло кабіни стрільця
        gd = np.minimum(h - 4.22 - (21.35 - y) * .32, 5.12 + np.maximum(0, y - 19.5) * .12 - h); gm = fus & (y > 18.4) & (y < 21.35) & (nz > -.2); glare = gm & (gd > 0); nml = dict({'md': 'il76_md', '78': 'il78', '': 'il76'})[kind]; A.save_nml(B, nml, np.where(wind, 235, np.where(glare, 30, 120)))
        edge = (wing | fin | stab) & (ny > .6); red = (wing & (ax > 23.95)) | (stab & (ax > 7.75))
        names = {'md': ('il76_yellow', 'il76_blue'), '78': ('il78_blue',), '': ('il76_white',)}[kind]
        for name in names:
            v = 'tank' if tank else name[5:]
            t = np.broadcast_to(np.array((226, 229, 229), np.float32), b.shape).copy()
            def lay(m, a, c): t[:] = np.where(m[..., None], t * (1 - a) + np.array(c, np.float32) * a, t)
            blue = dict(tank=(34, 112, 172), yellow=(26, 84, 146), blue=(34, 62, 140), white=(34, 62, 140))[v]; yel, grey = (238, 178, 34), (157, 163, 165); nar = np.interp(y, [-20.5, -7, 17.2, 21.35], [.45, 1, 1, .55]); top = np.interp(y, [17.6, 21.35], [4.57, 4.22]); w = u - top; f = fus & (y < 21.35)
            def band(lo, hi, c): lay(f, soft(np.minimum(w - lo * nar, hi * nar - w)), c)
            if v == 'yellow': lay(fus, soft(-.93 * nar - w), grey); band(-.47, 0, blue); lay(f, soft(np.minimum(w + .93 * nar, -.47 * nar - w)), yel)
            else:
                if mil: lay(fus, soft(-.92 * nar - w), grey)
                band(-.50, 0, blue); band(-.76, -.65, blue)
            t[pod] = grey if mil else t[pod]; t[wing] = (183, 187, 189); t[(wing | stab) & (nz < -.3)] = (163, 168, 170); t[edge] = (150, 154, 157); t[nac] = (158, 162, 165); t[red] = (188, 40, 28)
            lay(fus, soft(y - 21.35), (136, 141, 145)); lay(gm, soft(gd), (34, 36, 40)); t[fus & (y > 16.9) & (h < 2.35) & (nz < .3)] = (140, 145, 147) if mil else (205, 208, 208); t[ball] = (92, 96, 99); t[gun] = (44, 45, 48)
            if v != 'yellow': lay(dm, soft(.022 - np.abs(door)), blue)
            t[pb] = (206, 210, 211); t[pd] = (46, 48, 51); t[pc] = (172, 62, 34); rgb = B.skin_rgb(t, .8, .035); rgb[wind] = (28, 34, 40); rgb[B.cover & ~s & (ax < .62) & (h > 7.9) & (h < 13.4) & (y < -13)] = (112, 116, 118); rgb[dm & (np.hypot(y - 15.0, h - 4.12) < .13)] = (30, 36, 42)
            if mil: print('щит', A.side_decal(B, rgb, A.M.shield(), -16.4, 10.4, 2.5, fin & (np.abs(nx) > .5))); wy = np.median(y[wing & (np.abs(ax - 17.5) < .2)]); A.M.decal(rgb, None, wing & (np.abs(nz) > .6) & (h > 5.3), np.sign(x) * np.sign(nz) * (ax - 17.5) / 2.0 + .5, (wy - y) / 2.0 + .5, A.M.roundel(), True)
            else: A.side_decal(B, rgb, A.flag(), 16.7, 5.0, .42, fus)
            for cx, cz, y0 in ((6.42, 4.2, 9.4), (10.77, 3.9, 7.4)): rgb[B.cover & ~s & (np.hypot(ax - cx, h - cz) < .24) & (ny > .05) & (y > y0)] = (214, 160, 30)      # жовті коки вентиляторів
            hub = B.cover & ~s & (h < 1.4) & (b[..., 0] > b[..., 2] + 18); g = b.mean(2, keepdims=True); rgb[hub] = (g * np.array((.35, .62, .46)) + 0 * b)[hub]; A.save(B, name, rgb, 4096, .35)
        z = A.level(z, 8.); A.mesh_out(z, B.N, [(n,) * 2 for n in names], nml + '_NML', 500, 7000)


if __name__ == '__main__': prep(*ARGS[1:3]) if ARGS[0] == 'prep' else paint(ARGS[1])
