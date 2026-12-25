"""UA_Airfields_Library: бруківка "мікс" - прямокутний камінь 0.2 x 0.1 м темно-сірих, сірих, коричневих і теракотових
відтінків, перев'язка в пів каменю (Коломия, РД-1 біля перону: фото 2026-11-29_12-38-13, 12-38-43, 14-36-27).
Довга сторона каменю - уздовж U, тобто ПОПЕРЕК курсу полігона: у WED heading = напрям доріжки, ряди лягають упоперек.
LAYER_GROUP taxiways +1 - лягає поверх асфальту руління з apt.dat, розмітка (markings) лишається зверху.
Запуск: python make_pavers_mixed.py -> objects/pavement/pavers_mixed.pol + textures/pavers_mixed.png, textures/pavers_mixed_NML.png."""
import os
import numpy as np
from PIL import Image, ImageFilter

from library_paths import object_path, texture_path
S, M = 1024, 3.2                     # текстура 1024 px = 3.2 м -> 320 px/м
PPM = S / M
BW, BH, J = int(0.2 * PPM), int(0.1 * PPM), 2      # камінь 64 x 32 px, шов 2 px
TONES = np.array([(104, 110, 120), (122, 126, 132), (142, 142, 142), (158, 154, 148), (138, 116, 104),
                  (154, 118, 102), (116, 106, 102), (170, 164, 154)], np.float32)
P = np.array([0.20, 0.17, 0.17, 0.10, 0.12, 0.08, 0.10, 0.06])   # частки відтінків (з фото: переважно сіро-сині)

rng = np.random.default_rng(31)
alb = np.zeros((S, S, 3), np.float32)
hgt = np.zeros((S, S), np.float32)
for r in range(S // BH):
    y0 = r * BH
    off = (BW // 2) * (r % 2)
    for c in range(-1, S // BW + 1):
        x0 = c * BW + off
        tone = TONES[rng.choice(len(TONES), p=P)] * rng.uniform(0.92, 1.08) + rng.normal(0, 3, 3)
        for xa in range(x0, x0 + BW):                      # загортання по X - безшовна плитка
            xx = xa % S
            alb[y0:y0 + BH, xx] = tone
        xs = [(x0 + i) % S for i in range(J, BW - J)]
        hgt[y0 + J:y0 + BH - J, xs] = 1.0
        alb[y0:y0 + J, [(x0 + i) % S for i in range(BW)]] = (150, 144, 134)          # шов
        alb[y0:y0 + BH, [x0 % S, (x0 + 1) % S]] = (150, 144, 134)
grain = np.asarray(Image.fromarray((rng.random((S, S)) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2)), np.float32) / 255 - 0.5
blot = np.asarray(Image.fromarray((rng.random((S // 16, S // 16)) * 255).astype(np.uint8)).resize((S, S), Image.BICUBIC), np.float32) / 255 - 0.5
alb *= (1 + 0.08 * grain + 0.08 * blot)[..., None]                               # зерно і плями (бруд, вологість)
Image.fromarray(alb.clip(0, 255).astype(np.uint8)).save(texture_path('pavers_mixed.png'))

h = np.asarray(Image.fromarray((hgt * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2.0)), np.float32) / 255
gx = np.roll(h, -1, 1) - np.roll(h, 1, 1); gy = np.roll(h, -1, 0) - np.roll(h, 1, 0)
n = np.zeros((S, S, 4), np.uint8)
n[..., 0] = np.clip(128 - gx * 0.35 * 255, 0, 255)
n[..., 1] = np.clip(128 + gy * 0.35 * 255, 0, 255)
n[..., 2] = 0                                                                    # метал 0
n[..., 3] = np.clip(40 + 30 * h, 0, 255)                                         # шви матові, камінь трохи глянцевий
Image.fromarray(n, 'RGBA').save(texture_path('pavers_mixed_NML.png'))

open(object_path('pavement/pavers_mixed.pol'), 'w', encoding='utf-8', newline='\n').write(
    "A\n850\nDRAPED_POLYGON\n\n"
    "# Бруківка-мікс 0.2 x 0.1 м; довга сторона каменю поперек курсу полігона (heading = напрям доріжки)\n"
    "TEXTURE ../../textures/pavers_mixed.png\nTEXTURE_NORMAL 1.0 ../../textures/pavers_mixed_NML.png\nNORMAL_METALNESS\n"
    "SCALE %.1f %.1f\nLAYER_GROUP taxiways 1\nSURFACE concrete\n" % (M, M))
print('OK pavers_mixed')
