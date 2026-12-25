"""Великі номери стоянок 1-20: фарбою на бетоні (цифри 2,4 м) і табличка 0,60 x 0,45 м на стійці.

Доповнюють малі `board_NN` і `painted_NN` (0,26 м і 0,8 м), яких не видно далі 20-30 м. Напис читається з півдня.
stand_numbers/painted_large_NN, board_large_NN. Запуск: python make_stand_numbers_large.py [тека виводу]"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from asset_kit import Kit, Z, face
from library_paths import object_path, texture_path
from make_stand_equipment import box, pipe
from tileable import noise

CW, CH, WM, HM = 256, 320, 2.4, 3.0                                                         # клітинка атласу, px і м
REG = {**{'n%02d' % (i + 1): (i % 5 * 256, i // 5 * 192, 256, 192) for i in range(20)}, 'back': (1280, 0, 256, 192), 'post': (1280, 192, 512, 64), 'conc': (1280, 256, 256, 256), 'dark': (1280, 512, 256, 64)}


def font(s, w=650, wd=85): f = ImageFont.truetype('C:/Windows/Fonts/bahnschrift.ttf', s); f.set_variation_by_axes([w, wd]); return f


def painted():
    rng = np.random.default_rng(31); W, H = 2048, 1024; g = Image.new('L', (W, H), 0); d = ImageDraw.Draw(g); f = font(340, 600, 75)
    for i in range(20): d.text((i % 8 * CW + CW / 2, i // 8 * CH + CH / 2), str(i + 1), font=f, fill=255, anchor='mm')
    a = np.asarray(g) / 255.; wear = np.clip((noise(rng, H, W, 1.4) * .45 + noise(rng, H, W, 9) * .6 - .75) * 2, 0, 1); col = np.array((222, 182, 52.)) * (1 + noise(rng, H, W, 14)[..., None] * .05 - np.clip(noise(rng, H, W, 40), 0, 1)[..., None] * .10)
    Image.fromarray(np.dstack([col, a * (1 - wear * .9) * 235]).clip(0, 255).astype(np.uint8), 'RGBA').save(texture_path('stand_numbers_large.png'), optimize=True)
    for i in range(20):
        x, y = i % 8 * CW / W, i // 8 * CH / H; u0, u1, v1, v0 = x + 2 / W, x + (CW - 2) / W, 1 - y - 2 / H, 1 - y - (CH - 2) / H; X, Y = WM / 2, HM / 2
        Q = [(X, -Y, u1, v1), (X, Y, u1, v0), (-X, Y, u0, v0), (-X, -Y, u0, v1)]; L = ['I', '800', 'OBJ', '', 'TEXTURE_DRAPED\t../../textures/stand_numbers_large.png', 'ATTR_layer_group_draped\tmarkings\t1', 'POINT_COUNTS\t4\t0\t0\t6', '']
        L += ['VT\t%g\t0\t%g\t0\t1\t0\t%.5f\t%.5f' % q for q in Q] + ['', 'IDX\t0', 'IDX\t1', 'IDX\t2', 'IDX\t0', 'IDX\t2', 'IDX\t3', '', 'ATTR_draped', 'TRIS\t0 6', '']; open(object_path('stand_numbers/painted_large_%02d.obj' % (i + 1)), 'w', newline='\n').write('\n'.join(L))


def board(m, n):
    hi = not Z.LOW; z0, z1, w, t = .78, 1.23, .30, .004; k = 'n%02d' % n
    for y, s, r in ((-.036, -1, k), (-.036 + t, 1, 'back')): P = [(-w, y, z0), (w, y, z0), (w, y, z1), (-w, y, z1)]; U = [Z.uv(r, *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))]; face(m, P if s < 0 else P[::-1], (0, s, 0), U if s < 0 else U[::-1])
    for a in ((-w - .006, -w + .004, z0, z1), (w - .004, w + .006, z0, z1), (-w, w, z0 - .006, z0 + .004), (-w, w, z1 - .004, z1 + .006)): box(m, a[0], a[1], -.040, -.026, a[2], a[3], 'post', .002)
    for x in (-.18, .18):
        pipe(m, [(x, 0, 0), (x, 0, 1.25)], .021, 'post', 12)
        for z in (.88, 1.13) if hi else (): box(m, x - .034, x + .034, -.030, .026, z - .014, z + .014, 'dark', .003); pipe(m, [(x, -.046, z), (x, -.036, z)], .008, 'dark', 6)
    box(m, -.30, .30, -.12, .12, 0, .07, 'conc', .012)


def boards():
    K = Kit('stand_numbers_large_board', REG, 1792, 768, ('post',), 8)
    for i in range(20):
        k = 'n%02d' % (i + 1); K.paint(k, (226, 184, 44), 2.0, .03, 70)
        def dr(d, w, h, s=str(i + 1)): d.rectangle([7, 7, w - 8, h - 8], outline=(28, 28, 26), width=5); d.text((w / 2, h / 2 + 2), s, font=font(168), fill=(28, 28, 26), anchor='mm')
        K.draw(k, dr); K.blend(k, np.clip(K.n(k, 2) * .4 + K.n(k, 12) * .5 - 1.0, 0, 1) * .7, (126, 92, 54))
    K.paint('back', (134, 138, 138), 1.7, .10, 90, 100); K.paint('post', (214, 212, 202), 1.4, .10, 70); K.concrete('conc'); K.paint('dark', (70, 72, 72), 1.8, .1, 80, 90); K.save()
    for n in range(1, 21): K.export('stand_numbers/board_large_%02d' % n, board, ((False, 0, 60), (True, 60, 700)), n=n)


if __name__ == '__main__': painted(); boards()
