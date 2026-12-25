"""Су-22М4 (експортний Су-17М4) на стоянці: aircraft/su22m4_nato (польська схема NATO 1997-2015: зелений, коричневий, чорний,
світло-сірий низ), aircraft/su22m4_grey (польська двотонова сіра схема після модернізації 2015 р.). Без національних знаків і номерів.

Зовні Су-22М4 не відрізняється від Су-17М4, тому геометрія й normal map - з aircraft/su17_camo (make_su17.py, основа «SU 17M4
(Subdive Ready)», AndanteOle, CC BY 4.0). Текстура su17_camo перефарбовується: плями камуфляжу (чотири класи) отримують нові кольори
з тим самим запеченим затіненням, знаки України замальовуються кольором сусідніх плям, низ перефарбовується.
Кольори схем за описами наборів фарб і фото польських Су-22М4 (лише огляд).
Запуск: python make_su22.py [тека бібліотеки]   (без аргументу пише в _src/_tmp)"""
import os
import sys

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

LIB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAMO = np.array([(38, 48, 33), (64, 90, 48), (150, 106, 68), (58, 43, 34)], np.float32)     # класи камуфляжу su17_camo
LOWER = np.array((146, 162, 178), np.float32)                                                 # низ su17_camo
SCHEMES = {
    'nato': dict(camo=[(20, 21, 20), (42, 50, 33), (60, 41, 29), (42, 50, 33)], low=None),                   # наскрізна: низ теж плямистий
    'grey': dict(camo=[(72, 78, 85), (116, 121, 127), (116, 121, 127), (72, 78, 85)], low=(130, 134, 138)),
}


def classify(rgb):
    """клас плями камуфляжу (0-3) або -1; затінення до +-45 %"""
    lum = rgb.mean(2) + 1; chrom = rgb / lum[..., None]
    best = np.full(rgb.shape[:2], 1e9, np.float32); cls = np.full(rgb.shape[:2], -1, np.int8)
    for i, c in enumerate(CAMO):
        cl = c.mean() + 1; d = np.abs(chrom - c / cl).sum(2) * 4 + np.abs(np.log(lum / cl)) * 1.0
        sel = d < best; best[sel] = d[sel]; cls[sel] = i
    sat = rgb.max(2) - rgb.min(2)
    cls[(best > .55) | (sat < 8)] = -1
    return cls


def build(out_root):
    src = np.array(Image.open(os.path.join(LIB, 'textures', 'su17_camo.png')).convert('RGBA'))
    rgb = src[..., :3].astype(np.float32); a = src[..., 3]
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mark = ((b > r + 35) & (b > g + 10) & (b > 80)) | ((r > 130) & (g > 105) & (r - b > 70) & (g - b > 50))        # синє й жовте знаків
    mark = ndimage.binary_dilation(mark, iterations=10)
    cls = classify(rgb); cls[mark] = -1
    cls = ndimage.median_filter(cls, 3)
    # знаки: клас і яскравість найближчого пікселя-плями
    known = cls >= 0; idx = ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True)
    low0 = (b - r > 22) & (b > 110) & ~mark
    edge = ~known & ~low0 & ((rgb.max(2) - rgb.min(2)) > 6) & (ndimage.distance_transform_edt(~known) < 5)
    yy = np.arange(rgb.shape[0])[:, None]
    green = (g > r + 16) & (g > b + 12) & ~mark & (yy > 1000)                                                          # зелений обтічник на кілі
    fill = mark | edge | green
    cls[fill] = cls[idx[0][fill], idx[1][fill]]
    shade = np.ones(rgb.shape[:2], np.float32)
    for i, c in enumerate(CAMO):
        m = cls == i; shade[m] = np.clip(rgb[m].mean(1) / c.mean(), .4, 1.5)
    shade[fill] = shade[idx[0][fill], idx[1][fill]]
    low = (b - r > 14) & (b > 70) & (b > g) & ~mark & (cls < 0)
    lshade = np.clip(rgb.mean(2) / LOWER.mean(), .4, 1.4)
    blur = cv2.GaussianBlur(shade, (0, 0), 1.2); shade = np.where(cls >= 0, blur, shade)
    os.makedirs(os.path.join(out_root, 'textures'), exist_ok=True); os.makedirs(os.path.join(out_root, 'objects', 'aircraft'), exist_ok=True)
    for name, S in SCHEMES.items():
        t = rgb.copy()
        for i, c in enumerate(S['camo']):
            m = cls == i; t[m] = np.array(c, np.float32) * shade[m, None]
        if S['low'] is None:                                                                                 # плями на низу: шум у текстурі
            nz_ = sum(cv2.resize(np.random.RandomState(k).rand(8 * 2 ** k, 8 * 2 ** k).astype(np.float32), rgb.shape[1::-1], interpolation=cv2.INTER_CUBIC) * w for k, w in ((0, .6), (1, .3), (2, .1)))
            lc = np.where(nz_ > .62, 2, np.where(nz_ < .30, 3, 0))
            for i in range(4):
                m = low & (lc == i); t[m] = np.array(S['camo'][i], np.float32) * lshade[m, None] * 1.05
        else: t[low] = np.array(S['low'], np.float32) * lshade[low, None]
        t = cv2.GaussianBlur(t, (0, 0), .6) * (cls >= 0)[..., None] + t * (cls < 0)[..., None]
        Image.fromarray(np.dstack([np.clip(t, 0, 255).astype(np.uint8), a])).save(os.path.join(out_root, 'textures', f'su22m4_{name}.png'), optimize=True)
        obj = open(os.path.join(LIB, 'objects', 'aircraft', 'su17_camo.obj'), encoding='utf-8', newline='').read()
        assert obj.count('../../textures/su17_camo.png') == 1
        open(os.path.join(out_root, 'objects', 'aircraft', f'su22m4_{name}.obj'), 'w', encoding='utf-8', newline='').write(obj.replace('../../textures/su17_camo.png', f'../../textures/su22m4_{name}.png'))
        print(name, 'плями', {i: int((cls == i).sum()) for i in range(4)}, 'низ', int(low.sum()), 'знаки', int(mark.sum()))


if __name__ == '__main__':
    build(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '_tmp', 'su22'))
