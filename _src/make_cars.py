"""Легкові автомобілі: vehicles/zaz968_{beige,blue,orange} і tavria_{red,white,blue} (Запоріжжя), vaz2101_{white,red,blue}, volga_{black,white,grey}, moskvich_{beige,green,cherry}.

Основи: «Zaz 968 m low poly», yatloo (master_usb), CC BY 4.0, https://sketchfab.com/3d-models/zaz-968-m-low-poly-db1f3f41624245158f02f24e4108e633
        «VAZ-2101 1970-1980», zhe_kan, CC BY 4.0, https://sketchfab.com/3d-models/vaz-2101-1970-1980-0118711b3925493a9ed2f07beb79b0f0
        «GAZ 24 Volga», maxdragonn (maxdragon), CC BY 4.0, https://sketchfab.com/3d-models/gaz-24-volga-19074d0e6287462ea5e2be3e0a115665
        «AZLH-2140 SL Moskvich», zhe_kan, CC BY 4.0, https://sketchfab.com/3d-models/azlh-2140-sl-moskvich-72d8d3694c34453ebc1b99ced63f0ab3
        «Zaz Tavria (low-poly)», Randonavt, CC BY 4.0, https://sketchfab.com/3d-models/zaz-tavria-low-poly-46e82352a39f4e8d82a15b5fd295e3cf
Зміни: сітку спрощено, текстури перепечено в один атлас, нові кольори, номер без напису, у ВАЗ звичайні сірі диски й чорні шини. Довжина ЗАЗ 3,765, ВАЗ 4,073, ГАЗ-24 4,735, Москвич-2140SL 4,25, Таврія 3,708 м.
Осі: x праворуч, y ніс, z вгору; колеса на z = 0.
Запуск: 1) python make_cars.py prep машина робоча_тека модель.glb   2) blender ... prep_glb.py -- робоча_тека/prep.json
        3) blender ... aircraft_bake.py -- робоча_тека/cfg.json   4) python make_cars.py paint машина робоча_тека [тека виводу]
Після paint: headlamps.py (прозорі фари), car_weathering.py (зношена фарба), для ЗАЗ fix_zaz_lamps.py (червоне скло ліхтарів), наостанок close_holes.py і close_cabins.py."""
import os
import sys

ARGS = sys.argv[1:]; sys.argv = [sys.argv[0]] + ARGS[4 if ARGS[0] == 'prep' else 3:]
import numpy as np

import sf_aircraft as A

KINDS = {'zaz968': dict(beige=(206, 194, 160), blue=(92, 136, 166), orange=(186, 82, 34)), 'vaz2101': dict(white=(212, 211, 203), red=(136, 30, 26), blue=(44, 78, 118)),
         'volga': dict(black=(17, 18, 21), white=(210, 209, 201), grey=(120, 134, 142)), 'moskvich': dict(beige=(188, 160, 120), green=(78, 106, 80), cherry=(96, 24, 28)), 'tavria': dict(red=(160, 32, 27), white=(212, 212, 206), blue=(40, 70, 122))}


def prep(car, work, glb):
    f = A.images(glb, work); C = dict(turn=180, cage=.006, ray=.016, far=2500)
    if car == 'zaz968':
        a = A.arr(f[0]); s, ok = A.relief(a, [(54, 1, 1)], [], 11, 5); s[~ok] = (255 * (a / 255) ** .74)[~ok]; print('кузов', ok.mean().round(3)); t = A.write(s, os.path.join(work, 'skin.png'))
        A.config(work, glb, {'zaz_968.001': t, 'zaz_968.002': t}, [], split={'zaz_968.001': t, 'zaz_968.002': t}, scale=3.765 / 3.065, glass=[['glass', 900]], parts=[['body', ['zaz_968.001_skin', 'zaz_968.002_skin'], 11000, 1], ['rest', ['zaz_968.001', 'zaz_968.002'], 15000, .9]], **C)
    elif car == 'volga':
        al, pl = 'TexturesCom_Metal_AluminumBrushed2_1K_albedo.png', 'TexturesCom_Plastic_Bakelite2_512_roughness'; al = [al, al + '.001', al + '.002']; seat, mat = 'TexturesCom_Cardboard_WavyLayer_512_albedo', 'TexturesCom_Pavement_Tactile5_1K_albedo'
        A.config(work, glb, {}, [], colour=dict({a: [172, 175, 180, .25] for a in al}, paint=[128, 13, 128, .35]), scale=105.9, glass=[['glass1', 900]], parts=[['body', ['paint'], 4500, 1], ['chrome', al, 9500, .9], ['lamps', ['TexturesCom_Lights0012_M', 'material_20', 'material_21', '700-00267784en_Masterfile'], 800, 1.5],
                 ['trim', [pl, pl + '.001', pl + '.png', mat, mat + '.001', '2105.002'], 7000, .8], ['cabin', [seat, 'TexturesCom_Plastic0146_1_seamless_S', '2102', '2102.001', 'dials', 'needles', 'material', 'ohMETALSILVERRUST', 'ohMETALSILVERRUST.001', 'db2h8ew-6bf46d31-2fff-4ca5-8a1a-add961b80087'], 4000, .6]], **C)
    elif car == 'moskvich':
        s, ok = A.relief(A.arr(f[3]), [(156, 131, 100)], [], 62, 5); print('кузов', ok.mean().round(3)); num = 'Screenshot_2026-04-24_082530'
        A.config(work, glb, {'Car_Paint': A.write(s, os.path.join(work, 'skin.png'))}, [], colour={num: [224, 224, 218, .5]}, scale=4.25 / 4.166, glass=[['Window', 900]], parts=[['body', ['Car_Paint'], 9000, 1], ['trim', ['Bump', 'Bump.001', 'Light', 'Mirror', num], 5000, 1], ['metal', ['material'], 6500, .6], ['wheels', ['Rim_cap', 'Tyre'], 3500, .9], ['cabin', ['Chassi'], 4000, .5]], **C)
    elif car == 'tavria':
        a = A.arr(f[0]); s, ok = A.relief(a, [(188, 34, 28)], [], 70, 3)
        for x in (388, 817): s[1346:1431, x:x + 111] = a[1346:1431, x:x + 111]      # задні ліхтарі теж червоні, але це не фарба
        print('кузов', ok.mean().round(3))
        A.config(work, glb, {'base_colour': A.write(s, os.path.join(work, 'skin.png'))}, [], colour={'Material.104': [224, 224, 218, .5]}, scale=3.708 / 7.365, glass=[['glass', 400]], parts=[['body', ['base_colour'], 2000, 1], ['trim', ['bumpers', 'Material.104', 'rubber', 'mirror', 'Material.105'], 1500, .9], ['wheels', ['wheel', 'tire_protector'], 800, 1], ['cabin', ['Material', 'Material.001', 'Material.002', 'Material.003'], 3600, .5]], **dict(C, far=1500))
    else:
        s, ok = A.relief(A.arr(f[0]), [(194, 158, 63)], [], 80, 5); w = A.arr(f[17]); w = w[..., :1] * np.array((1., 1., 1.02)) * .95; t = A.arr(f[19]); t[t.min(2) > 90] = (36, 36, 36); print('кузов', ok.mean().round(3))
        A.config(work, glb, {'Paint_body': A.write(s, os.path.join(work, 'skin.png')), 'material': A.write(w, os.path.join(work, 'wheel.png')), 'Tire': A.write(t, os.path.join(work, 'tyre.png'))}, [], colour=dict(Interior_4=[128, 13, 128, .4], Interior_2=[62, 62, 62, .7], Number=[224, 224, 218, .5], Zhiguli=[150, 152, 154, .4]),
                 scale=4.073 / 4.23, glass=[['Windows_glass', 900]], parts=[['body', ['Paint_body', 'Interior_4'], 7500, 1], ['chrome', ['Chrom', 'Bump'], 5000, 1], ['trim', ['Blackback', 'Plastic', 'Light', 'Radiator', 'Mirror', 'Panel', 'Number', 'Zhiguli', 'Registr'], 4500, 1], ['wheels', ['material', 'Tire'], 4000, .8], ['cabin', ['Interior_1', 'Interior_2', 'Interior_3', 'Frame'], 3500, .5]], **C)


def outward(B, z, lo, hi):
    """труба в коробці lo..hi: вивернуті в джерелі грані дивляться назовні від осі"""
    B.ao[((B.pos > lo) & (B.pos < hi)).all(2) & (B.ao < .2)] = .8
    for k in ('near', 'far'):
        t = z[k] = z[k].copy(); c = t[..., :3].mean(1); q = np.flatnonzero(((c > lo) & (c < hi)).all(1))
        if not len(q): continue
        p = t[q][..., :3].reshape(-1, 3); d = c[q] - (p.min(0) + p.max(0)) / 2; d[:, 1] = 0; bad = q[(t[q][..., 3:6].sum(1) * d).sum(1) < 0]; t[bad, :, 3:6] *= -1; t[bad] = t[bad][:, ::-1]; print('вивернутих', k, len(bad), 'з', len(q))


def paint(car, work):
    B = A.Baked(work); z = dict(np.load(os.path.join(work, 'bake', 'mesh.npz')))
    if car == 'volga': outward(B, z, (.30, -2.6, .12), (.50, -1.6, .32))
    if car == 'moskvich': q = B.cover & ~B.skin & (B.ny > .4) & (B.y > 1.9) & (B.x > -.012) & (B.x < .075) & (B.z > .666) & (B.z < .712); B.base[q] = (40, 40, 42); B.nrm[q] = (128, 128, 255); B.ao[q] = .95; t = z['near'] = z['near'].copy(); k = ((t[..., :3] > (-.014, 2.0683, .664)) & (t[..., :3] < (.078, 2.3, .714))).all(2); t[k, 1] = 2.068      # об'ємні літери втоплено: емблема заводу без напису
    A.save_nml(B, car, 165); n = A.M.noise3(B.pos.reshape(-1, 3).astype(np.float32), .004, (.25, .25, .12), 3).reshape(B.z.shape); g = np.clip(np.clip((.55 - B.z) * 1.1, 0, .45) * np.clip(.8 + .5 * n, .3, 1.4) * B.cover, 0, .4)[..., None] * .6; B.base[B.cover & (B.base.sum(2) < 9)] = (58, 56, 54)      # труба вихлопу без кольору в джерелі
    for v, c in KINDS[car].items():
        dust = g * (.45 if sum(c) < 120 else 1)      # на чорній фарбі пил помітніший
        rgb = B.skin_rgb(np.broadcast_to(np.array(c, np.float32), B.base.shape), .7, .02); A.save(B, car + '_' + v, rgb * (1 - dust) + np.array((104, 97, 84)) * dust)
    z = A.level(z, 0.); A.mesh_out(z, B.N, [('%s_%s' % (car, v),) * 2 for v in KINDS[car]], car + '_NML', 110, 1500, folder='vehicles')


if __name__ == '__main__': (prep if ARGS[0] == 'prep' else paint)(*ARGS[1:4 if ARGS[0] == 'prep' else 3])
