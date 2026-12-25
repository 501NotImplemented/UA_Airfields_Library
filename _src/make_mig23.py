"""МіГ-23МЛД на стоянці: aircraft/mig23mld_green (зелено-пісочно-коричневий, блакитний низ) і aircraft/mig23mld_brown (коричнево-пісочний).

Основа: «Mig-23 MLD» автора Tim Samedov (citizensnip), CC BY 4.0, https://sketchfab.com/3d-models/mig-23-mld-7a13c91f07e042a685b4d265644fdc06
Зміни: без ракет, зірок, номерів, емблем і акулячої пащі; колеса, бак і сопло згладжено (prep_mig23.py); усе перепечено в один атлас (aircraft_bake.py);
знаки України: круги на крилах зверху й знизу, щит із тризубом на кілі. Забарвлення за фото Commons: борт 54 (музей у Жулянах) і борт 05.
Осі: x праворуч, y ніс, z вгору; центр довжини й розмаху в нулі, колеса на z = 0.
Запуск: 1) python make_mig23.py prep робоча_тека модель.glb   (чистить знаки на текстурах)
        2) blender -b --factory-startup --python prep_mig23.py -- робоча_тека модель.glb
        3) blender -b --factory-startup --python aircraft_bake.py -- робоча_тека/cfg.json
        4) python make_mig23.py paint робоча_тека [тека виводу]   (mesh замість paint: лише геометрія)"""
import io
import json
import os
import struct
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ARGS = sys.argv[1:]; sys.argv = [sys.argv[0]] + ARGS[3 if ARGS[0] == 'prep' else 2:]
import make_mig29 as M                                                                                # знаки, розмиття, поля островів

# картинка 0 (2048): прямокутники навколо зірок, номерів, емблем і пащі; малюнок у них береться з сусідньої обшивки
SIGNS = [(138, 212, 244, 322), (138, 872, 248, 988), (933, 329, 1010, 407), (933, 1143, 1010, 1222), (1698, 329, 1775, 407), (1698, 1143, 1775, 1222), (576, 109, 672, 198), (576, 1344, 672, 1431),
         (240, 189, 282, 235), (106, 984, 148, 1030), (785, 109, 884, 217), (785, 1319, 884, 1431), (430, 70, 564, 140), (430, 1399, 564, 1472)]


def islands(cl, m, size, to):
    """клапті маски m, менші за size пікселів, переходять до плями to (None: до світлого низу або камуфляжу, дивлячись що навколо)"""
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8); small = np.zeros(n, bool); small[1:] = st[1:, cv2.CC_STAT_AREA] < size; k = small[lab]
    if to is None: near = cv2.blur((cl == 5).astype(np.float32), (41, 41)) > cv2.blur((cl < 5).astype(np.float32), (41, 41)); cl[k] = np.where(near, 5, 1)[k]
    else: cl[k] = to


def relief(a):
    """з фарби лишається рельєф: B = яскравість відносно своєї плями, R: 1 - камуфляж, .1 - світлий низ, G = .1 B. Решта (отвори, радіопрозорі кінці) як була"""
    md = np.asarray(Image.fromarray(a.astype(np.uint8)).filter(ImageFilter.MedianFilter(9))).astype(np.float32); L = a.mean(2); lm = md.mean(2)
    cen = np.array([(152, 137, 110), (104, 94, 80), (82, 60, 58), (74, 64, 65), (128, 130, 108)], np.float32); cl = np.argmin(((md[:, :, None] - cen) ** 2).sum(3), 2)
    pale = (lm > 150) & (md[..., 2] > md[..., 0] - 12); cl[pale] = 5; other = (lm < 42) | ((md.max(2) - md.min(2) < 7) & (lm < 66)) | ((md[..., 2] > md[..., 0] + 3) & (md[..., 1] > md[..., 0]) & (lm < 135)) | ((md[..., 2] > md[..., 0] + 30) & (lm < 225)); cl[other] = 6
    islands(cl, cl == 6, 250, None); islands(cl, cl < 5, 6000, 5); islands(cl, cl == 5, 1500, 1); other = cl == 6; d = np.ones_like(L); edge = np.zeros(L.shape, bool)
    for ax in (0, 1): e = np.diff(cl, axis=ax, prepend=cl[:1] if ax == 0 else cl[:, :1]) != 0; edge |= e
    edge = M.grow(edge, 7) > 0
    for k in range(6): m = ((cl == k) & ~edge).astype(np.float32); ref = M.blur(L * m, 18) / np.maximum(M.blur(m, 18), 1e-3); q = (cl == k) & (ref > 20); d[q] = (L / np.maximum(ref, 1))[q]
    soft = M.blur(edge.astype(np.float32), 2); d = 1 + (np.clip(d, .55, 1.5) - 1) * (1 - np.clip(soft * 1.3, 0, .85)); camo = cl < 5; yy, xx = np.mgrid[:2048, :2048]
    for i, (x0, y0, x1, y1) in enumerate(SIGNS):
        w, h = x1 - x0, y1 - y0; best = None; ok = ~other & ~edge
        for ox in range(-400, 401, 8):
            for oy in range(-80, 81, 8):
                X, Y = x0 + ox, y0 + oy
                if X < 0 or Y < 0 or X + w > 2048 or Y + h > 2048 or any(X < q[2] + 4 and q[0] - 4 < X + w and Y < q[3] + 4 and q[1] - 4 < Y + h for q in SIGNS): continue
                e = (~ok[Y:Y + h, X:X + w]).mean() * 5 + (camo[Y:Y + h, X:X + w] != (i not in (2, 3))).mean() * 3 + abs(d[Y:Y + h, X:X + w] - 1).mean() + (abs(ox) + abs(oy)) * 2e-4
                if best is None or e < best[0]: best = (e, X, Y)
        _, X, Y = best; t = np.minimum(np.minimum(xx[y0:y1, x0:x1] - x0, x1 - 1 - xx[y0:y1, x0:x1]), np.minimum(yy[y0:y1, x0:x1] - y0, y1 - 1 - yy[y0:y1, x0:x1])) / 6; t = np.clip(t, 0, 1)
        src = np.clip(d[Y:Y + h, X:X + w], .8, 1.25); d[y0:y1, x0:x1] = d[y0:y1, x0:x1].clip(.9, 1.1) * (1 - t) + src * t; z = np.ones((h, w), bool) if i not in (2, 3) else np.zeros((h, w), bool)
        if i > 11: y = yy[y0:y1, x0:x1]; x = xx[y0:y1, x0:x1]; y = y if i == 12 else 1541 - y; z = y > 84 + (x - 395) * .07                    # межа світлого низу під пащею
        camo[y0:y1, x0:x1] = z; other[y0:y1, x0:x1] = False
    B = (d * 128)[..., None]; c = np.where(camo, 1., .1)[..., None]; out = np.concatenate([B * c, B * .1, B], 2); return np.where(other[..., None], a, out)


def prep(work, glb):
    b = open(glb, 'rb'); b.seek(12); n, _ = struct.unpack('<II', b.read(8)); j = json.loads(b.read(n)); off = b.tell() + 8
    def img(i): v = j['bufferViews'][j['images'][i]['bufferView']]; b.seek(off + v.get('byteOffset', 0)); return np.asarray(Image.open(io.BytesIO(b.read(v['byteLength']))).convert('RGB')).astype(np.float32)
    for i in (0, 1, 2):
        a = img(i)
        if i == 0: a = relief(a)
        im = Image.fromarray(a.clip(0, 255).astype(np.uint8))
        if i != 1: im = im.resize((4096, 4096), Image.BICUBIC)
        if i == 2: im = im.filter(ImageFilter.UnsharpMask(2.2, 70, 2))
        im.save(os.path.join(work, 'skin%d.png' % i))


# плями камуфляжу (частка площі, колір) і низ; за фото бортів 54 (музей у Жулянах) і 05
LIVERY = {'green': ([(.30, (150, 128, 86)), (.34, (64, 88, 50)), (.14, (58, 64, 46)), (.22, (82, 58, 47))], (112, 138, 136)),
          'brown': ([(.38, (106, 76, 66)), (.40, (112, 104, 68)), (.10, (150, 138, 108)), (.12, (72, 70, 50))], (126, 142, 144))}


def border(pos, nor, skin, up):
    """рівна межа камуфляжу й низу на бортах: висота, що найкраще ділить два кольори, окремо для кожних 5 см довжини, потім згладжена"""
    side = skin & (np.abs(nor[..., 0]) > .35) & (np.abs(pos[..., 0]) < 1.35) & (pos[..., 2] > 1.05) & (pos[..., 2] < 2.0); y = pos[side][:, 1]; z = pos[side][:, 2]; u = up[side]
    Y = np.arange(-7.6, 6.2, .05); zs = np.arange(1.1, 1.9, .01); H = np.full(len(Y), np.nan); i = ((y - Y[0]) / .05).astype(int)
    for k in range(len(Y)):
        q = i == k
        if u[q].sum() > 60 and (~u[q]).sum() > 60: a = np.histogram(z[q][u[q]], zs)[0].cumsum(); b = np.histogram(z[q][~u[q]], zs)[0]; H[k] = zs[np.argmin(a + b.sum() - b.cumsum()) + 1]
    ok = ~np.isnan(H); H = np.interp(Y, Y[ok], H[ok]); H = np.array([np.median(H[max(0, k - 12):k + 13]) for k in range(len(H))]); g = np.exp(-np.linspace(-2, 2, 25) ** 2); H = np.convolve(np.pad(H, 12, mode='edge'), g / g.sum(), 'valid')
    zb = np.interp(pos[..., 1], Y, H); near = skin & (np.abs(nor[..., 0]) > .2) & (np.abs(pos[..., 0]) < 1.35) & (np.abs(pos[..., 2] - zb) < .2) & (pos[..., 1] > -7.6) & (pos[..., 1] < 6.2)
    print('межа низу, м', H.min().round(2), H.max().round(2)); belly = skin & (np.abs(pos[..., 0]) < 1.1) & (pos[..., 1] > 0) & (pos[..., 1] < 6.2) & (pos[..., 2] > .95) & (pos[..., 2] < zb); return np.where(near, pos[..., 2] > zb, up) & ~belly


def camouflage(base, pos, nor, cover, v, seed):
    """плями накладено в просторі, тому вони не рвуться на межах розгортки; рельєф запечено в каналі B"""
    r, g, b = base[..., 0], base[..., 1], base[..., 2]; skin = cover & (b > 25) & (g < b * .3); up = skin & (r > b * .55)
    fin = cover & (np.abs(pos[..., 0]) < .16) & (pos[..., 2] > 3.55) & (pos[..., 1] < -4) & (np.abs(nor[..., 0]) > .5); tip = fin & (pos[..., 2] > 4.0 - (pos[..., 1] + 7.2) * .12)     # радіопрозорий кінчик кіля
    b = np.where(fin & ~skin, 128, b); skin = (skin | fin) & ~tip; up = border(pos, nor, skin, (up | fin) & ~tip); rgb = base.copy(); cols, low = LIVERY[v]
    p = pos[up].astype(np.float32); p[:, 0] *= 1.0; f = [M.noise3(p, .003, (1.5, 1.9, 1.5), seed + k) + .22 * M.noise3(p, .003, (.5, .6, .5), seed + 20 + k) for k in range(len(cols))]
    off = np.zeros(len(cols)); F = np.stack(f, 1); sub = F[::97]
    for _ in range(200): k = np.argmax(sub + off, 1); off += .25 * (np.array([c[0] for c in cols]) - np.bincount(k, minlength=len(cols)) / len(k))
    F = F + off; w = np.exp((F - F.max(1, keepdims=True)) / .018); w /= w.sum(1, keepdims=True); tone = w @ np.array([c[1] for c in cols], np.float32)
    fade = 1 + .07 * np.clip(M.noise3(p, .003, (.5, .9, .5), seed + 50), -1.6, 1.6)[:, None]; d = np.clip(1 + (b / 128 - 1) * 1.5, .4, 1.5)[..., None]
    rgb[up] = tone * fade * d[up]; dn = skin & ~up; q = pos[dn].astype(np.float32); rgb[dn] = np.array(low, np.float32) * (1 + .05 * np.clip(M.noise3(q, .003, (.5, 1.1, .5), seed + 60), -1.6, 1.6))[:, None] * d[dn]
    if v == 'brown': c = cover & ~skin & ~tip & (pos[..., 1] > 5.15) & (np.abs(pos[..., 0]) < .75) & (pos[..., 2] > 1.2); L = base[c].mean(1, keepdims=True); rgb[c] = np.array((112, 118, 122), np.float32) * np.clip(L / np.median(L), .6, 1.35)     # сріблястий обтічник борту 05
    rgb[tip] = np.array((58, 61, 62), np.float32); return rgb, skin, up


def swatches(N): return {'glass': (N - 60, 8, (150, 172, 180, 62)), 'frame': (N - 60, 72, (30, 32, 32, 255))}


ROUND, SHIELD = dict(x=2.6, y=-2.6, d=.62), dict(y=-6.6, z=3.2, h=.6)                                 # центри кругів на крилах і щита на кілі, м


def paint(work):
    from library_paths import texture_path
    B = os.path.join(work, 'bake'); load = lambda f: np.asarray(Image.open(os.path.join(B, f)).convert('RGB')).astype(np.float32)
    base, mr, nrm = load('base.png'), load('mr.png'), load('nrm.png'); ao = load('ao.png')[..., 0] / 255; pos = np.load(os.path.join(B, 'pos.npy')); nor = np.load(os.path.join(B, 'nor.npy')).astype(np.float32); N = len(base)
    cover = np.abs(nor).sum(2) > .2; ax = np.abs(pos[..., 0]); sw = swatches(N); skin = None
    for v, seed in (('green', 3), ('brown', 31)):
        rgb, skin, up = camouflage(base, pos, nor, cover, v, seed); o = cover & ~skin; L = rgb[o].mean(1, keepdims=True); rgb[o] = 255 * (np.clip(L + (rgb[o] - L) * 1.15, 0, 255) / 255) ** 1.2
        wing = cover & (np.abs(nor[..., 2]) > .8) & (ax > 1.2); u = (ax - ROUND['x']) / ROUND['d'] + .5; w = (pos[..., 1] - ROUND['y']) / ROUND['d'] + .5; k = [M.decal(rgb, None, wing, u, w, M.roundel())]
        sg = np.sign(pos[..., 0]); fin = cover & (ax < .5) & (nor[..., 0] * sg > .6) & (pos[..., 2] > 2.2); u = -sg * (pos[..., 1] - SHIELD['y']) / (SHIELD['h'] * .716) + .5; w = -(pos[..., 2] - SHIELD['z']) / SHIELD['h'] + .5; k.append(M.decal(rgb, None, fin, u, w, M.shield()))
        rgb = M.extend(rgb * (.5 + .5 * ao[..., None]), cover); im = np.concatenate([rgb, np.full((N, N, 1), 255, np.float32)], 2).clip(0, 255).astype(np.uint8)
        for x, y, c in sw.values(): im[y:y + 48, x:x + 48] = c
        Image.fromarray(im, 'RGBA').save(texture_path('mig23mld_%s.png' % v), compress_level=7); print(v, 'знаки, px', k, 'обшивка', round(skin.sum() / cover.sum(), 2))
    gl = np.where(skin, 96, np.clip(255 - mr[..., 1], 12, 200)); me = np.where(skin, 0, mr[..., 2] * .85); nm = M.extend(np.stack([nrm[..., 0], nrm[..., 1], me, gl], 2).astype(np.float32), cover)
    for x, y, c in sw.values(): nm[y:y + 48, x:x + 48] = (128, 128, 0, 240)
    Image.fromarray(nm.clip(0, 255).astype(np.uint8), 'RGBA').resize((N // 2, N // 2), Image.BOX).save(texture_path('mig23mld_NML.png'), compress_level=7)
    mesh_out(work, N)


def level(z):
    """у джерелі переднє колесо на 5,5 см вище за головні: літак нахиляється навколо головних коліс, доки всі не стануть на землю"""
    z = {k: z[k].copy() for k in ('near', 'far', 'glass')}; v = z['near'][..., :3].reshape(-1, 3); f, m = v[v[:, 1] > 2], v[v[:, 1] < 1]
    for _ in range(4):
        p, q = f[f[:, 2].argmin()], m[m[:, 2].argmin()]; t = -np.arctan2(p[2] - q[2], p[1] - q[1]); R = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]]); dz = (q @ R.T)[2]; f, m = f @ R.T - (0, 0, dz), m @ R.T - (0, 0, dz)
        for a in z.values(): a[..., :3] = a[..., :3] @ R.T - (0, 0, dz); a[..., 3:6] = a[..., 3:6] @ R.T
    print('колеса, м', f[:, 2].min().round(4), m[:, 2].min().round(4)); return z


def lining(a, c, N):
    """темний виворіт обшивки під кабіною: крізь щілини в її підлозі інакше видно землю"""
    t = a[..., :3]; n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12); m = t.mean(1); uv = ((c[0] + 24) / N, 1 - (c[1] + 24) / N); out = n[:, 0] * m[:, 0] + n[:, 2] * (m[:, 2] - 1.75) > .15
    k = out & (n[:, 2] < .35) & (abs(m[:, 0]) < .75) & (m[:, 1] > 1.6) & (m[:, 1] < 5.4) & (((n[:, 2] < -.7) & (m[:, 2] > 1)) | (m[:, 2] > 1.3)) & (m[:, 2] < 2.2); print('виворіт', k.sum())
    return [tuple((tuple(p), tuple(-v), uv) for p in q[::-1] - v * .012) for q, v in zip(t[k], n[k])]


def mesh_out(work, N=4096):
    from library_paths import object_path
    from xpobj import Mesh, write_obj8
    z = level(np.load(os.path.join(work, 'bake', 'mesh.npz'))); sw = swatches(N)
    def mesh(a, uv=None):
        m = Mesh()
        for t in a: m.tris.append(tuple((q[:3], q[3:6], uv or (float(q[6]), float(q[7]))) for q in t))
        return m
    x, y, _ = sw['glass']; guv = ((x + 24) / N, 1 - (y + 24) / N); near, far = mesh(z['near']), mesh(z['far']); near.tris += lining(z['near'], sw['frame'], N); gin = z['glass'][:, ::-1].copy(); gin[..., 3:6] *= -1; glass = mesh(np.concatenate([gin, z['glass']]), guv); g2 = mesh(z['glass'], guv)
    for v in LIVERY:
        lods = [(a, b, [(o, ['ATTR_no_blend\t0.5']), (g, ['ATTR_blend'])]) for a, b, o, g in ((0, 400, near, glass), (400, 4000, far, g2))]
        write_obj8(object_path('aircraft/mig23mld_%s.obj' % v), lods, '../../textures/mig23mld_%s.png' % v, '../../textures/mig23mld_NML.png')
    print('трикутників', len(near.tris) + len(glass.tris), len(far.tris) + len(g2.tris), 'межі', z['near'][..., :3].min((0, 1)).round(2), z['near'][..., :3].max((0, 1)).round(2))


if __name__ == '__main__':
    if ARGS[0] == 'prep': prep(ARGS[1], ARGS[2])
    elif ARGS[0] == 'mesh': mesh_out(ARGS[1])
    else: paint(ARGS[1])
