"""Спільні кроки для літаків і машин із Sketchfab: чисті текстури джерела, налаштування запікання, фарбування в просторі, вивід OBJ.

Ланцюжок: make_*.py prep -> blender prep_glb.py -> blender aircraft_bake.py -> make_*.py paint. Текстура обшивки перед запіканням стає рельєфом:
B = яскравість відносно своєї фарби (128 - рівна), R = B для першої фарби і .1 B для другої, G = .1 B; решта (шини, кабіна, чорні плями) лишається як є."""
import json
import math
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

import make_mig29 as M


def arr(f): return np.asarray(Image.open(f).convert('RGB')).astype(np.float32)


def images(glb, work):
    """картинки з GLB у work/tex: список шляхів за номерами"""
    b = open(glb, 'rb').read(); n = int.from_bytes(b[12:16], 'little'); J = json.loads(b[20:20 + n]); d = os.path.join(work, 'tex'); os.makedirs(d, exist_ok=True); out = []
    for i, m in enumerate(J.get('images', [])):
        v = J['bufferViews'][m['bufferView']]; o = 28 + n + v.get('byteOffset', 0); f = os.path.join(d, '%d.%s' % (i, 'png' if 'png' in m['mimeType'] else 'jpg')); open(f, 'wb').write(b[o:o + v['byteLength']]); out.append(f)
    return out


def near(a, c, tol=14): return np.abs(a - np.array(c, np.float32)).max(-1) < tol


def fill_signs(a, boxes, grow=5, thr=45, base=None):
    """знаки й написи в прямокутниках (x0, y0, x1, y1) зникають: усе, що відрізняється від фону рамки, зафарбовує сусідня фарба"""
    for x0, y0, x1, y1 in boxes:
        c = a[y0:y1, x0:x1]; e = np.concatenate([c[0], c[-1], c[:, 0], c[:, -1]]); pal = [np.median(e, 0)] if base is None else [np.array(q, float) for q in base]
        m = np.min([np.abs(c - p).max(2) for p in pal], 0) > thr; m = cv2.dilate(m.astype(np.uint8), np.ones((grow, grow))); a[y0:y1, x0:x1] = cv2.inpaint(c.clip(0, 255).astype(np.uint8), m, 5, cv2.INPAINT_TELEA)
    return a


def relief(a, first, second, tol=60, soft=9):
    """a - текстура; first, second - кольори двох фарб; повертає рельєф і маску обшивки"""
    P = [np.array(c, np.float32) for c in first + second]; md = cv2.medianBlur(a.clip(0, 255).astype(np.uint8), 5).astype(np.float32); D = np.stack([np.abs(md - p).max(2) for p in P], 2); k = D.argmin(2); ok = D.min(2) < tol
    L = a.mean(2); d = np.ones_like(L); edge = np.zeros(L.shape, bool)
    for ax in (0, 1): edge |= np.diff(np.where(ok, k, -1), axis=ax, prepend=np.take(np.where(ok, k, -1), [0], ax)) != 0
    edge = cv2.dilate(edge.astype(np.uint8), np.ones((soft, soft))) > 0
    for i in range(len(P)):
        m = (ok & (k == i) & ~edge).astype(np.float32); ref = M.blur(L * m, 30) / np.maximum(M.blur(m, 30), 1e-3); q = ok & (k == i) & (ref > 15); d[q] = (L / np.maximum(ref, 1))[q]
    d = 1 + (np.clip(d, .45, 1.5) - 1) * ~edge; up = k < len(first); B = (d * 128)[..., None]; out = np.concatenate([B * np.where(up, 1, .1)[..., None], B * .1, B], 2)
    return np.where(ok[..., None], out, a), ok


def write(a, f): Image.fromarray(a.clip(0, 255).astype(np.uint8)).save(f); return os.path.abspath(f)


def config(work, glb, replace, drop, colour=None, split=None, **cfg):
    """prep.json для prep_glb.py і cfg.json для aircraft_bake.py"""
    work = os.path.abspath(work); os.makedirs(os.path.join(work, 'bake'), exist_ok=True); out = os.path.join(work, 'clean.glb')
    json.dump(dict(glb=os.path.abspath(glb), out=out, replace=replace, drop=drop, colour=colour or {}, split=split or {}), open(os.path.join(work, 'prep.json'), 'w', encoding='utf-8'))
    json.dump(dict(dict(glb=out, out=os.path.join(work, 'bake'), size=4096, turn=0, scale=1., drop=[], clean={}, cage=.02, ray=.05, far=8000), **cfg), open(os.path.join(work, 'cfg.json'), 'w', encoding='utf-8'))


class Baked:
    """запечений атлас: base, mr, nrm, ao, pos, nor (метри, ніс +y) і маски обшивки skin, up (перша фарба), low (друга)"""
    def __init__(self, work):
        B = self.dir = os.path.join(work, 'bake'); load = lambda f: arr(os.path.join(B, f)); self.base, self.mr, self.nrm = load('base.png'), load('mr.png'), load('nrm.png'); self.ao = load('ao.png')[..., 0] / 255
        self.pos, self.nor = np.load(os.path.join(B, 'pos.npy')), np.load(os.path.join(B, 'nor.npy')).astype(np.float32); self.N = len(self.base); self.cover = np.abs(self.nor).sum(2) > .2; self.ax = np.abs(self.pos[..., 0])
        r, g, b = (self.base[..., i] for i in range(3)); self.skin = self.cover & (b > 25) & (g < b * .3); self.up = self.skin & (r > b * .55); self.low = self.skin & ~self.up; self.d = np.clip(b / 128, .4, 1.6)
        self.x, self.y, self.z = (self.pos[..., i] for i in range(3)); self.nx, self.ny, self.nz = (self.nor[..., i] for i in range(3)); self.line = np.zeros(b.shape, np.float32)

    def seams(self, mask, coord, at, w=.0025, k=1.): self.seam(mask, np.min([np.abs(coord - a) for a in at], 0), w, k)

    def seam(self, mask, dist, w=.0025, k=1.): self.line = np.maximum(self.line, np.where(mask & self.skin, np.clip(1.6 - dist / w, 0, 1) * k, 0))

    def rivets(self, mask, coord, at, along, step=.035, r=.0022, k=.45):
        """ряд заклепок уздовж ліній coord = at з кроком step по along"""
        q = np.min([np.abs(coord - a) for a in at], 0); t = np.abs((along / step) % 1 - .5) * step; self.seam(mask, np.hypot(q, t), r, k)

    def skin_rgb(self, tone, relief=1.5, fade=.06, seed=5):
        """tone (H, W, 3) - фарба обшивки; повертає повний колір: рельєф, шви, вицвітання, бруд у швах"""
        rgb = self.base.copy(); s = self.skin; p = self.pos[s].astype(np.float32); f = 1 + fade * np.clip(M.noise3(p, .004, (.5, .8, .5), seed), -1.6, 1.6) + fade * .6 * np.clip(M.noise3(p, .002, (.10, .22, .10), seed + 1), -1.5, 1.5)
        rgb[s] = tone[s] * (f * np.clip(1 + (self.d[s] - 1) * relief, .4, 1.4) * (1 - .55 * self.line[s]))[:, None]; return rgb

    def edge(self, r=3): return cv2.blur(self.up.astype(np.float32), (r, r))


def camo(B, mask, cols, scale, seed, sharp=.02):
    """плями cols [(частка, колір)] у просторі: не рвуться на межах розгортки"""
    p = B.pos[mask].astype(np.float32); F = np.stack([M.noise3(p, .003, scale, seed + k) + .2 * M.noise3(p, .003, tuple(s * .33 for s in scale), seed + 20 + k) for k in range(len(cols))], 1); off = np.zeros(len(cols)); sub = F[::53]
    for _ in range(250): k = np.argmax(sub + off, 1); off += .2 * (np.array([c[0] for c in cols]) - np.bincount(k, minlength=len(cols)) / len(k))
    F = F + off; w = np.exp((F - F.max(1, keepdims=True)) / sharp); w /= w.sum(1, keepdims=True); return w @ np.array([c[1] for c in cols], np.float32)


def spread(a, c):
    """порожні пікселі беруть колір найближчого зайнятого: на мипах по краях островів немає темних ліній"""
    _, k = cv2.distanceTransformWithLabels((~c).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); t = np.zeros(k.max() + 1, int); t[k[c]] = np.flatnonzero(c.ravel()); return a.reshape(-1, a.shape[-1])[t[k]]


SW = {'glass': (0, (150, 172, 180, 62)), 'frame': (64, (30, 32, 32, 255))}


def color_image(B, rgb, size=2048, ao=.5):
    z = (B.base.sum(2) == 0).astype(np.uint8); hole = (z > 0) & (cv2.morphologyEx(z, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)) == 0) & (cv2.dilate((~B.cover).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)      # промахи запікання на краях островів, а не чорна фарба
    N = B.N; rgb = spread(rgb * (1 - ao + ao * B.ao[..., None]), B.cover & ~hole); im = np.concatenate([rgb, np.full((N, N, 1), 255, np.float32)], 2).clip(0, 255).astype(np.uint8)
    for y, c in SW.values(): im[8 + y:56 + y, N - 60:N - 12] = c
    return Image.fromarray(im, 'RGBA').resize((size, size), Image.BOX if N > size else Image.NEAREST)


def save(B, name, rgb, size=2048, ao=.5):
    from library_paths import texture_path
    color_image(B, rgb, size, ao).save(texture_path(name + '.png'), compress_level=9)


def nml_image(B, gloss=110, metal=0, size=2048, other=.85, steel=None):
    """steel - маска металевих стійок і труб"""
    N = B.N; gl = np.where(B.skin, gloss, np.clip(255 - B.mr[..., 1], 12, 210)); me = np.where(B.skin, metal, B.mr[..., 0] * other)
    if steel is not None: gl, me = np.where(steel, 120, gl), np.where(steel, 170, me)
    h = -B.line * 1.4; gx, gy = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 32, (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 32
    nm = spread(np.stack([B.nrm[..., 0] - gx, B.nrm[..., 1] + gy, me, gl - B.line * 40], 2).astype(np.float32), B.cover)
    for y, _ in SW.values(): nm[8 + y:56 + y, N - 60:N - 12] = (128, 128, 0, 240)
    return Image.fromarray(nm.clip(0, 255).astype(np.uint8), 'RGBA').resize((size, size), Image.BOX)


def save_nml(B, name, *a, **k):
    from library_paths import texture_path
    nml_image(B, *a, **k).save(texture_path(name + '_NML.png'), compress_level=9)


def level(z, split=2.):
    """літак стає на всі колеса: поворот навколо x, доки найнижчі точки попереду й позаду split не торкнуться землі"""
    z = {k: z[k].copy() for k in ('near', 'far', 'glass')}; v = z['near'][..., :3].reshape(-1, 3); f, m = v[v[:, 1] > split], v[v[:, 1] < split]
    for _ in range(5):
        p, q = f[f[:, 2].argmin()], m[m[:, 2].argmin()]; t = -np.arctan2(p[2] - q[2], p[1] - q[1]); R = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]]); dz = (q @ R.T)[2]; f, m = f @ R.T - (0, 0, dz), m @ R.T - (0, 0, dz)
        for a in z.values(): a[..., :3] = a[..., :3] @ R.T - (0, 0, dz); a[..., 3:6] = a[..., 3:6] @ R.T
    print('колеса, м', f[:, 2].min().round(4), m[:, 2].min().round(4)); return z


def mesh(a, uv=None):
    from xpobj import Mesh
    m = Mesh()
    for t in a: m.tris.append(tuple((q[:3], q[3:6], uv or (float(q[6]), float(q[7]))) for q in t))
    return m


def wind(t):
    """порядок вершин за нормаллю: спрощення подекуди вивертає трикутники"""
    t = t.copy(); s = (np.cross(t[:, 1, :3] - t[:, 0, :3], t[:, 2, :3] - t[:, 0, :3]) * t[..., 3:6].sum(1)).sum(1); bad = s * np.sign(np.median(np.sign(s))) < 0; t[bad] = t[bad][:, ::-1]; return t


def tidy(z):
    """дальній LOD без осколків: трикутники, що вилазять за межі ближнього, прибрано, решту повернуто лицем назовні"""
    p = z['near'][..., :3].reshape(-1, 3); a, b = p.min(0) - .03, p.max(0) + .03; t = z['far']; ok = ((t[..., :3] > a) & (t[..., :3] < b)).all((1, 2)); print('LOD1: осколків', (~ok).sum()); return wind(t[ok])


def mesh_out(z, N, names, nml, middle=250, far=3000, extra=None, folder='aircraft'):
    """names [(об'єкт, текстура)]; extra(m, low) домальовує власні деталі"""
    from library_paths import object_path
    from xpobj import write_obj8
    g = ((N - 36) / N, 1 - 32 / N); near, fm = mesh(z['near']), mesh(tidy(z)); gin = z['glass'][:, ::-1].copy(); gin[..., 3:6] *= -1; gl = mesh(np.concatenate([gin, z['glass']]), g); g2 = mesh(z['glass'], g)
    for name, tex in names:
        lods = [(a, b, [(o, ['ATTR_no_blend\t0.5']), (q, ['ATTR_blend'])]) for a, b, o, q in ((0, middle, near, gl), (middle, far, fm, g2))]
        write_obj8(object_path('%s/%s.obj' % (folder, name)), lods, '../../textures/%s.png' % tex, '../../textures/%s.png' % nml)
    print('трикутників', len(near.tris) + len(gl.tris), len(fm.tris) + len(g2.tris), 'межі', z['near'][..., :3].min((0, 1)).round(2), z['near'][..., :3].max((0, 1)).round(2))


def patch(B, z, grid, px):
    """нова поверхня в готовому літаку: grid (m, n, 3) - сітка точок, px - пікселів на метр; шукає вільне місце в атласі,
    заносить туди координати й нормалі (далі фарба, шви й заклепки працюють як на рідній обшивці), додає трикутники в near і far; повертає маску"""
    g = np.asarray(grid, np.float32); m, n = g.shape[:2]; nr = np.cross(np.gradient(g, axis=0), np.gradient(g, axis=1)); nr /= np.maximum(np.linalg.norm(nr, axis=2, keepdims=True), 1e-9); out = g - g.mean((0, 1))
    if (nr * out).sum() < 0: nr = -nr
    H = int(np.linalg.norm(np.diff(g, axis=0), axis=2).sum(0).max() * px) + 8; W = int(np.linalg.norm(np.diff(g, axis=1), axis=2).sum(1).max() * px) + 8; busy = B.cover.copy(); busy[:80] = True; busy[-80:] = True; busy[:, :12] = True; busy[:, -80:] = True
    I = cv2.integral(busy.astype(np.uint8)); P = 10; h, w = H + 2 * P, W + 2 * P; free = np.argwhere(I[h:, w:] - I[:-h, w:] - I[h:, :-w] + I[:-h, :-w] == 0)
    if not len(free): raise SystemExit('немає місця в атласі: %d x %d' % (H, W))
    r, c = free[0] + P; R = (slice(r - 4, r + H + 4), slice(c - 4, c + W + 4)); rr, cc = np.mgrid[-4:H + 4, -4:W + 4].astype(np.float32); mx, my = np.clip(cc / (W - 1), 0, 1) * (n - 1), np.clip(rr / (H - 1), 0, 1) * (m - 1); mask = np.zeros(B.cover.shape, bool); mask[R] = True
    B.pos[R] = cv2.remap(g, mx, my, cv2.INTER_LINEAR); B.nor[R] = cv2.remap(nr.astype(np.float32), mx, my, cv2.INTER_LINEAR); B.ax[R] = np.abs(B.pos[R][..., 0]); B.base[R] = (128, 13, 128); B.nrm[R] = (128, 128, 255); B.ao[R] = 1; B.d[R] = 1; B.cover |= mask; B.skin |= mask; B.up |= mask
    q = z['near']; s = np.sign(np.einsum('ij,ij->i', np.cross(q[:, 1, :3] - q[:, 0, :3], q[:, 2, :3] - q[:, 0, :3]), q[:, 0, 3:6]).sum()); V = lambda i, j: tuple(g[i, j]) + tuple(nr[i, j]) + ((c + .5 + j / (n - 1) * (W - 1)) / B.N, 1 - (r + .5 + i / (m - 1) * (H - 1)) / B.N); T = []
    for i in range(m - 1):
        for j in range(n - 1):
            for t in (((i, j), (i + 1, j), (i + 1, j + 1)), ((i, j), (i + 1, j + 1), (i, j + 1))):
                t = [np.array(V(*k)) for k in t]; k = np.cross(t[1][:3] - t[0][:3], t[2][:3] - t[0][:3])
                if np.linalg.norm(k) > 1e-7: T.append(t if k @ (t[0][3:6] + t[1][3:6] + t[2][3:6]) * s > 0 else t[::-1])
    for k in ('near', 'far'): z[k] = np.concatenate([z[k], np.array(T, z[k].dtype)])
    return mask


def tube(a, r, seg=12):
    """сітка тіла обертання вздовж y: a - [(y, радіус)], r - (x, z) осі"""
    t = np.linspace(0, 2 * np.pi, seg + 1); return [[(r[0] + q * np.cos(k), y, r[1] + q * np.sin(k)) for k in t] for y, q in a]


def flag(px=600):
    im = Image.new('RGBA', (px * 3 // 2, px), M.BLUE + (255,)); ImageDraw.Draw(im).rectangle([0, px // 2, px * 3 // 2, px], fill=M.YELLOW + (255,)); return im


def side_decal(B, rgb, im, y, z, h, mask, ratio=None, flat=False):
    """знак на вертикальних бортах: центр (y, z), висота h; малюнок лягає віддзеркалено, тому номер чи напис передавати перевернутим (FLIP_LEFT_RIGHT)"""
    r = ratio or im.width / im.height; sg = np.sign(B.x); u = -sg * (B.y - y) / (h * r) + .5; w = -(B.z - z) / h + .5; return M.decal(rgb, None, mask & (B.nx * sg > .5), u, w, im, flat)
