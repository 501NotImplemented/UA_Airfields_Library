"""МіГ-29 (9-13) на стоянці: aircraft/mig29_grey (сіро-зелений) і aircraft/mig29_pixel (цифровий камуфляж).

Основа: «Mig 29 (9-13)» автора Rifeor, CC BY 4.0, https://sketchfab.com/3d-models/mig-29-9-13-2c8a8f454fa04a8b914aa9a227f67bbe
Зміни: без ракет, зірок і бортового номера; 899 тис. трикутників спрощено до 57,5 тис. (далі 400 м 9,8 тис.), текстури перепечено в один атлас;
знаки України: круги на крилах зверху й знизу, щит із тризубом на кілях; «піксель» намальовано за фото Commons MiG-29_UAF,_Ivano-Frankowsk_2016.jpg.
Сам файл GLB (261 МБ) у репозиторій не входить. Осі: x праворуч, y ніс, z вгору; центр довжини й розмаху в нулі, колеса на z = 0.
Запуск: 1) python make_mig29.py prep робоча_тека модель.glb   (чистить знаки на текстурах, пише cfg.json)
        2) blender -b --factory-startup --python aircraft_bake.py -- робоча_тека/cfg.json
        3) python make_mig29.py paint робоча_тека [тека виводу]"""
import io
import json
import math
import os
import re
import struct
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

Image.MAX_IMAGE_PIXELS = None
PARTS = [['fuselage', ['Fuselage', 'Material.004'], 11000, 1], ['intake', ['Air_intake'], 3500, .9], ['nozzle', ['Nozzle'], 3000, .7], ['fasteners', ['Fasteners'], 1800, .8],
         ['cockpit', ['Cockpit', 'Black_glass'], 1300, 1], ['wing', ['Wing'], 4500, 1], ['flaps', ['Flaps'], 2500, 1], ['keel', ['Keel'], 5000, 1],
         ['cabin', ['Cabin', 'Wall', 'Black', 'Material.002', 'ASP-17ML', 'Glass.002'], 2500, .6], ['seat', ['Seat'], 2200, .6], ['niche', ['Niche', 'Emiss'], 4000, .6],
         ['pylons', ['Pylons'], 2500, .7], ['gear', ['chassis'], 9000, .9]]
# матеріал: номери картинок GLB (колір, метал-шорсткість), прямокутники навколо знаків у частках
SIGNS = {'Wing': (15, 16, [(.62, .045, .775, .205), (.215, .435, .375, .595)]), 'Keel': (21, 22, [(.74, .15, .87, .285)]), 'Air_intake': (3, 4, [(.62, .385, .78, .61)])}


def blur(a, r):
    """розмиття, близьке до гаусового: три проходи ковзного середнього"""
    k = max(int(r * .98), 1); a = a.astype(np.float32)
    for _ in range(3):
        for ax in (0, 1): c = np.cumsum(np.pad(a, [(k + 1, k) if i == ax else (0, 0) for i in (0, 1)], mode='edge').astype(np.float64), ax); n = c.shape[ax]; a = ((np.take(c, range(2 * k + 1, n), ax) - np.take(c, range(0, n - 2 * k - 1), ax)) / (2 * k + 1)).astype(np.float32)
    return a


def grow(m, k): return np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(k)))


def erase(a, m, q):
    """знак у прямокутнику q закривається найсхожішою чистою ділянкою тієї ж текстури"""
    W = a.shape[1]; x0, y0, x1, y1 = [int(v * W) for v in q]; c = a[y0:y1, x0:x1]; med = np.median(c.reshape(-1, 3), 0)
    mk = (c.max(2) - c.min(2) > 70) | (c.min(2) > min(med.min() + 35, 225)); mk = np.asarray(Image.fromarray(grow(mk, 25)).filter(ImageFilter.MedianFilter(9))) > 128
    wt = blur(grow(mk, 17), 8) / 255; ring = (wt > .02) & ~mk; h, w = mk.shape; best = None; cr = c[::4, ::4][ring[::4, ::4]]
    for oy in range(-h * 2, h * 2 + 1, 32):
        for ox in range(-w * 2, w * 2 + 1, 32):
            X, Y = x0 + ox, y0 + oy
            if X < 0 or Y < 0 or X + w > W or Y + h > W: continue
            s = a[Y:Y + h:4, X:X + w:4]; e = np.abs(s[ring[::4, ::4]] - cr).mean() + s[mk[::4, ::4]].std(0).mean() * 1.5 + np.abs(s[mk[::4, ::4]].mean(0) - cr.mean(0)).mean()
            if abs(ox) < w and abs(oy) < h and (mk[max(0, oy):min(h, h + oy), max(0, ox):min(w, w + ox)] & mk[max(0, -oy):min(h, h - oy), max(0, -ox):min(w, w - ox)]).any(): e += 100
            if best is None or e < best[0]: best = (e, ox, oy)
    e, ox, oy = best; t = wt[..., None]
    for z, fix in ((a, True), (m, False)):
        s = z[y0 + oy:y1 + oy, x0 + ox:x1 + ox].copy(); d = z[y0:y1, x0:x1]
        if fix: s += d[ring].mean(0) - s[ring].mean(0)
        z[y0:y1, x0:x1] = d * (1 - t) + s * t


def prep(work, glb):
    b = open(glb, 'rb'); b.seek(12); n, _ = struct.unpack('<II', b.read(8)); j = json.loads(b.read(n)); off = b.tell() + 8; clean = {}; os.makedirs(os.path.join(work, 'bake'), exist_ok=True)
    def img(i): v = j['bufferViews'][j['images'][i]['bufferView']]; b.seek(off + v.get('byteOffset', 0)); return np.asarray(Image.open(io.BytesIO(b.read(v['byteLength']))).convert('RGB')).astype(np.float32)
    for k, (c, r, boxes) in SIGNS.items():
        a, m = img(c), img(r); clean[k] = []
        for q in boxes: erase(a, m, q)
        for i, z in ((c, a), (r, m)): f = os.path.abspath(os.path.join(work, '%02d.png' % i)); Image.fromarray(z.clip(0, 255).astype(np.uint8)).save(f); clean[k].append(f)
    json.dump(dict(glb=os.path.abspath(glb), out=os.path.abspath(os.path.join(work, 'bake')), size=4096, turn=180, scale=1.0, drop=['Rockets'], glass=[['Glass', 700], ['Glass.001', 60]], clean=clean, parts=PARTS, far=9000), open(os.path.join(work, 'cfg.json'), 'w'))


# ---------------------------------------------------------------- знаки
BLUE, YELLOW = (0, 87, 183), (255, 213, 0)


# контури малого Державного Герба: Commons Lesser_Coat_of_Arms_of_Ukraine.svg (суспільне надбання), поле 165 x 230.5
COA_SHIELD = 'M-81.25 1.25h162.5v172.5a31.25 31.25 0 0 1-18.578029 28.565428L0 228.867475l-62.671971-27.802047A31.25 31.25 0 0 1-81.25 172.5z'
COA_MID = ('M5.985561 78.82382a104.079383 104.079383 0 0 0 14.053598 56.017033 55 55 0 0 1-13.218774 70.637179A20 20 0 0 0 0 212.5a20 20 0 0 0-6.820384-7.021968 55 55 0 0 1-13.218774-70.637179A104.079383 104.079383 0 0 0-5.98556 78.82382l-1.599642-45.260519A30.103986 30.103986 0 0 1 0 12.5a30.103986 30.103986 0 0 1 7.585202 21.063301z'
           'M5 193.624749a45 45 0 0 0 6.395675-53.75496A114.079383 114.079383 0 0 1 0 112.734179a114.079383 114.079383 0 0 1-11.395675 27.13561A45 45 0 0 0-5 193.624749V162.5H5z')
COA_SIDE = ('M27.779818 75.17546A62.64982 62.64982 0 0 1 60 27.5v145H0l-5-10a22.5 22.5 0 0 1 17.560976-21.95122l14.634147-3.292683a10 10 0 1 0-4.427443-19.503751z'
            'M33.778133 109.529347a20 20 0 0 1-4.387889 37.482848l-14.634146 3.292683A12.5 12.5 0 0 0 5 162.5h45V48.265462a52.64982 52.64982 0 0 0-12.283879 28.037802zM42 122.5h10v10H42z')


def svg_path(text):
    """контури шляху SVG (команди M H V L A Z) ламаними"""
    tok = re.findall(r'[A-Za-z]|-?\d*\.?\d+', text); out = []; i = 0; p = np.zeros(2); c = None
    while i < len(tok):
        if tok[i].isalpha(): c = tok[i]; i += 1
        if c in 'zZ': continue
        rel = c.islower(); n = {'m': 2, 'l': 2, 'h': 1, 'v': 1, 'a': 7}[c.lower()]; a = [float(t) for t in tok[i:i + n]]; i += n; o = p if rel else np.zeros(2)
        if c in 'hH': q = np.array([a[0] + o[0], p[1]])
        elif c in 'vV': q = np.array([p[0], a[0] + o[1]])
        else: q = np.array(a[-2:]) + o
        if c in 'mM': out.append([tuple(q)])
        elif c in 'aA':
            r = a[0]; d = q - p; L = np.hypot(*d); r = max(r, L / 2); h = math.sqrt(max(r * r - L * L / 4, 0)) * (1 if a[3] != a[4] else -1); m = (p + q) / 2 + np.array([-d[1], d[0]]) / L * h
            a0 = math.atan2(*(p - m)[::-1]); a1 = math.atan2(*(q - m)[::-1]); sw = (a1 - a0) % (2 * math.pi) if a[4] else -((a0 - a1) % (2 * math.pi))
            out[-1] += [tuple(m + r * np.array([math.cos(a0 + sw * t), math.sin(a0 + sw * t)])) for t in np.linspace(0, 1, 33)[1:]]
        else: out[-1].append(tuple(q))
        p = q
    return out


def shield(px=1200):
    """синій щит із жовтою облямівкою й тризубом; висота px, ширина .716"""
    k = px / 230.5; im = Image.new('RGBA', (int(165 * k), px), (0, 0, 0, 0)); d = ImageDraw.Draw(im); T = lambda q, s=1, g=1.0: [((x * s * g + 82.5) * k, ((y - 115) * g + 115.25) * k) for x, y in q]
    sh = svg_path(COA_SHIELD)[0]; d.polygon(T(sh, 1, 1.014), fill=YELLOW + (255,)); d.polygon(T(sh, 1, .955), fill=BLUE + (255,))
    area = lambda q: sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(q, q[1:] + q[:1]))
    for text, sides in ((COA_SIDE, (1, -1)), (COA_MID, (1,))):
        for s in sides:
            m = Image.new('L', im.size, 0); dm = ImageDraw.Draw(m); C = svg_path(text)
            for q in C: dm.polygon(T(q, s, .93), fill=255 if area(q) * area(C[0]) > 0 else 0)
            im.paste(YELLOW + (255,), mask=m)
    return im


def roundel(px=1000):
    im = Image.new('RGBA', (px, px), (0, 0, 0, 0)); d = ImageDraw.Draw(im); d.ellipse([2, 2, px - 3, px - 3], fill=YELLOW + (255,)); r = px * .25; d.ellipse([px / 2 - r, px / 2 - r, px / 2 + r, px / 2 + r], fill=BLUE + (255,)); return im


def decal(rgb, gloss, mask, u, v, im, flat=False):
    """u, v 0..1 (v згори вниз) у пікселях атласу, де mask; фарба лягає зі збереженням тіней швів; flat - без них, коли знак малюють до тіней"""
    a = np.asarray(im.filter(ImageFilter.GaussianBlur(3))).astype(np.float32); ok = mask & (u >= 0) & (u < 1) & (v >= 0) & (v < 1); y, x = np.where(ok)
    c = a[(v[ok] * a.shape[0]).astype(int), (u[ok] * a.shape[1]).astype(int)]; al = c[:, 3:] / 255 * .95; L = rgb[y, x].mean(1, keepdims=True); ref = np.median(L) if len(L) else 1
    rgb[y, x] = rgb[y, x] * (1 - al) + c[:, :3] * (1 if flat else np.clip(L / ref, .55, 1.12)) * al * .93
    return ok.sum()


def noise3(p, cell, scale, seed):
    """гладкий шум у центрах кубиків cell, розмір плям scale (x, y, z) у метрах"""
    q = np.floor(p / cell) * cell; g = np.random.default_rng(seed).normal(size=(40, 60, 24)).astype(np.float32); f = q / np.array(scale) + np.array([20, 30, 2.0]); i = np.floor(f).astype(int); t = f - i; t = t * t * (3 - 2 * t); out = 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1): w = (t[:, 0] if a else 1 - t[:, 0]) * (t[:, 1] if b else 1 - t[:, 1]) * (t[:, 2] if c else 1 - t[:, 2]); out = out + w * g[(i[:, 0] + a) % 40, (i[:, 1] + b) % 60, (i[:, 2] + c) % 24]
    return out


def pixel(rgb, pos, nor, cover, ao):
    """цифровий камуфляж поверх заводської фарби: шви, бруд і написи лишаються відносною яскравістю"""
    L = rgb.mean(2); sat = rgb.max(2) - rgb.min(2); paint = cover & (L > 95) & (L < 225) & (sat < 45) & (pos[..., 2] > .95) & ~((np.abs(pos[..., 0]) < 2.4) & (pos[..., 2] < 1.6) & (ao < .45))
    m = paint.astype(np.float32); low = blur(L * m, 28) / np.maximum(blur(m, 28), 1e-3); p = pos[paint].astype(np.float32); n = nor[paint].astype(np.float32)
    f = noise3(p, .14, (1.0, 1.3, .9), 5) + .55 * noise3(p, .14, (.35, .42, .35), 9); a, b = np.quantile(f, (.34, .64)); tone = np.where((f < a)[:, None], (80, 86, 90), np.where((f < b)[:, None], (128, 135, 139), (186, 190, 191))).astype(np.float32)
    tone = np.where((n[:, 2] < -.35)[:, None], np.array([160, 166, 170], np.float32), tone)
    nose = p[:, 1] > 6.35; tone = np.where(nose[:, None], np.array([136, 142, 145], np.float32), tone)
    out = rgb.copy(); out[paint] = tone * np.clip(L[paint] / low[paint], .35, 1.25)[:, None]; return out


def extend(a, cover, k=8):
    """поля навколо островів: порожні пікселі беруть середнє зайнятих сусідів, k кроків"""
    a = a.copy(); c = cover.copy()
    for _ in range(k):
        acc = np.zeros_like(a); n = np.zeros(c.shape, np.float32)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)): m = np.roll(c, (dy, dx), (0, 1)); acc += np.roll(a, (dy, dx), (0, 1)) * m[..., None]; n += m
        new = ~c & (n > 0); a[new] = acc[new] / n[new][:, None]; c |= new
    return a


def lining(a, c, N):
    """темний виворіт верхньої обшивки над нішами між повітрозабірниками: нутрощі вирізано, і знизу літак просвічувався б наскрізь"""
    t = a[..., :3]; n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12); m = t.mean(1); uv = ((c[0] + 24) / N, 1 - (c[1] + 24) / N)
    k = (n[:, 2] > .05) & (abs(m[:, 0]) < 1.1) & (m[:, 1] > -1.6) & (m[:, 1] < 2) & (m[:, 2] > 1.7)
    return [tuple((tuple(p), tuple(-v), uv) for p in q[::-1] - v * .01) for q, v in zip(t[k], n[k])]


def swatches(N): return {'glass': (N - 60, 8, (150, 172, 180, 62)), 'frame': (N - 60, 72, (30, 32, 32, 255))}      # скло, чорна пластина


def paint(work):
    from library_paths import texture_path
    B = os.path.join(work, 'bake'); load = lambda f: np.asarray(Image.open(os.path.join(B, f)).convert('RGB')).astype(np.float32)
    base, mr, nrm = load('base.png'), load('mr.png'), load('nrm.png'); ao = load('ao.png')[..., 0] / 255; pos = np.load(os.path.join(B, 'pos.npy')); nor = np.load(os.path.join(B, 'nor.npy')).astype(np.float32); N = len(base); z = np.load(os.path.join(B, 'mesh.npz'))
    cover = np.abs(nor).sum(2) > .2; ax = np.abs(pos[..., 0])
    sw = swatches(N)
    for v in ('grey', 'pixel'):
        L = base.mean(2, keepdims=True); rgb = 255 * (np.clip(L + (base - L) * 1.5, 0, 255) / 255) ** 1.32          # фарба темніша й насиченіша, ніж у джерелі: у симуляторі світле вибілюється
        if v == 'pixel': rgb = pixel(base, pos, nor, cover, ao)
        wing = cover & (np.abs(ax - 4.31) < .5) & (np.abs(pos[..., 1] + 3.65) < .5) & (np.abs(nor[..., 2]) > .8); u = (ax - 4.31) / .66 + .5; w = (pos[..., 1] + 3.65) / .66 + .5; k = [decal(rgb, None, wing, u, w, roundel())]
        fin = cover & (pos[..., 2] > 2.6) & (ax > 1.2) & (nor[..., 0] * np.sign(pos[..., 0]) > .6); u = (pos[..., 1] + 5.85) / (.62 * .716) + .5; w = -(pos[..., 2] - 3.32) / .62 + .5; k.append(decal(rgb, None, fin, u, w, shield()))
        rgb = extend(rgb * (.5 + .5 * ao[..., None]), cover); a = np.full((N, N, 1), 255, np.float32); im = np.concatenate([rgb, a], 2).clip(0, 255).astype(np.uint8)
        for x, y, c in sw.values(): im[y:y + 48, x:x + 48] = c
        Image.fromarray(im, 'RGBA').save(texture_path('mig29_%s.png' % v), compress_level=7); print(v, 'знаки, px', k)
    gl = 255 - mr[..., 1]; nm = extend(np.stack([nrm[..., 0], nrm[..., 1], mr[..., 0] * .85, np.clip(gl, 12, 215)], 2), cover)
    for x, y, c in sw.values(): nm[y:y + 48, x:x + 48] = (128, 128, 0, 240)
    Image.fromarray(nm.clip(0, 255).astype(np.uint8), 'RGBA').resize((N // 2, N // 2), Image.BOX).save(texture_path('mig29_NML.png'), compress_level=7)
    mesh_out(z, N)


def mesh_out(z, N):
    from library_paths import object_path
    from xpobj import Mesh, write_obj8
    sw = swatches(N)
    def mesh(a, uv=None):
        m = Mesh()
        for t in a: m.tris.append(tuple((q[:3], q[3:6], uv or (float(q[6]), float(q[7]))) for q in t))
        return m
    x, y, _ = sw['glass']; guv = ((x + 24) / N, 1 - (y + 24) / N); near, far = mesh(z['near']), mesh(z['far']); near.tris += lining(z['near'], sw['frame'], N); gin = z['glass'][:, ::-1].copy(); gin[..., 3:6] *= -1; glass = mesh(np.concatenate([gin, z['glass']]), guv); g2 = mesh(z['glass'], guv)
    for v in ('grey', 'pixel'):
        lods = [(a, b, [(o, ['ATTR_no_blend\t0.5']), (g, ['ATTR_blend'])]) for a, b, o, g in ((0, 400, near, glass), (400, 4000, far, g2))]
        write_obj8(object_path('aircraft/mig29_%s.obj' % v), lods, '../../textures/mig29_%s.png' % v, '../../textures/mig29_NML.png')
    print('трикутників', len(near.tris) + len(glass.tris), len(far.tris) + len(g2.tris), 'межі', z['near'][..., :3].min((0, 1)).round(2), z['near'][..., :3].max((0, 1)).round(2))


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'prep': prep(a[1], a[2])
    else:
        sys.argv = [sys.argv[0]] + a[2:]
        if a[0] == 'mesh': mesh_out(np.load(os.path.join(a[1], 'bake', 'mesh.npz')), 4096)             # лише геометрія, текстури вже є
        else: paint(a[1])
