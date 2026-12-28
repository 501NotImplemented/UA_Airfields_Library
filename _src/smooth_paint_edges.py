"""Рівний край між двома кольорами на запеченій текстурі (Як-52: синя кромка крила йшла зубцями). Запуск: python smooth_paint_edges.py вхід.png вихід.png"""
import sys

import cv2
import numpy as np
from PIL import Image


def main(src, dst):
    im = Image.open(src); a = np.asarray(im).copy(); c = a[..., :3].astype(np.float32); mx, mn = c.max(2), c.min(2); white = (mn > 165) & (mx - mn < 40); col = (mx - mn > 70) & (mx > 90); yel = (c[..., 0] > 150) & (c[..., 1] > 120) & (c[..., 2] < 110); flag = cv2.dilate(yel.astype(np.uint8), np.ones((61, 61))) > 0; both = white | col      # прапорець і жовті кінцівки не чіпати
    n = lambda m, s: cv2.GaussianBlur(m.astype(np.float32), (0, 0), s); w = n(both, 5.); f = np.where(w > .5, n(col, 5.) / np.maximum(w, 1e-6), col); want = np.clip((f - .5) * 9 + .5, 0, 1); near = both & (w > .8) & (cv2.dilate(col.astype(np.uint8), np.ones((13, 13))) > 0) & (cv2.dilate(white.astype(np.uint8), np.ones((13, 13))) > 0)
    core = lambda m: cv2.erode(m.astype(np.uint8), np.ones((5, 5))).astype(np.float32); mean = lambda m: cv2.GaussianBlur(c * m[..., None], (0, 0), 8) / np.maximum(cv2.GaussianBlur(m, (0, 0), 8), 1e-4)[..., None]; ok = (n(core(col), 8) > .05) & (n(core(white), 8) > .05) & near & ~flag
    out = mean(core(col)) * want[..., None] + mean(core(white)) * (1 - want[..., None]); a[..., :3][ok] = np.clip(out[ok], 0, 255); Image.fromarray(a, im.mode).save(dst); print(src, 'пікселів', int(ok.sum()))


if __name__ == '__main__': main(*sys.argv[1:3])
