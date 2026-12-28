"""Варіанти вогнів, що світяться вночі: ім'я звичайного об'єкта + _lit. Геометрія й фактури ті самі, додано лише джерела світла X-Plane.

Навіщо окремо: вогні смуги й руління X-Plane малює сам за apt.dat, тож звичайні об'єкти темні, щоб світло не подвоювалось. _lit - там, де в apt.dat вогнів немає: переносні вогні, старі схеми наближення, прожектори, АПМ-90.
Місце світла - центр скла з генераторів make_runway_lights, make_approach_lights, make_apm90; колір - як у вогнів смуги Laminar. Світло спрямоване туди, куди й скло: на південь при курсі 0, АПМ-90 - куди повернуто світило.
Сила (зауваження користувача: яскравіше): наближення й білий прожектор 30 000 кд, зелений поріг 15 000, червоний 10 000 - верхня межа ICAO Annex 14, т. I, дод. 2 (відношення 3,0, 1,5 і 1,0 до бокового вогню ЗПС 10 000 кд); переносні 400-500 кд і бокове світіння 15 % - припущення.
Приблизна сила: переносний прожектор 60 000 кд, АПМ-90 600 000 кд (у рушія ширина променя прожектора стала).
Запуск останнім, після headlamps.py: python make_lit_variants.py [тека виводу]"""
import math
import os
import sys

ARGV = sys.argv[1:]; HERE = os.path.dirname(os.path.abspath(__file__)); FAR = 20000
W, G, R_ = (1.36, .92, .78), (.10, 1.33, .36), (4.37, .10, .04)                              # кольори вогнів смуги Laminar
glow = lambda p, c, d, cd, w: 'LIGHT_PARAM\tairplane_generic_static\t%.3f %.3f %.3f\t%.2f %.2f %.2f\t%dcd\t%.3f %.3f %.3f\t%.3f' % (*p, *c, cd, *d, w)
UP = (0, .118, .993)                                                                         # промінь на південь, 6,8 градуса вгору, як у appch_w
runway = lambda p, c, cd: [glow(p, c, UP, cd, .951), glow(p, c, UP, cd * .15, .2)]            # головний промінь (півкут 18 градусів) і бокове світіння (78)
omni = lambda p, c, cd: [glow(p, c, (0, 0, 0), cd, 1)]                                        # на всі боки
beam = lambda p, d, cd: ['LIGHT_PARAM\tarea_lt_param_%s_pm\t%.3f %.3f %.3f\t%.3f %.3f %.3f\t%dcd' % (k, *p, *d, cd) for k in ('bb', 'sp')]


def lights():
    """ім'я -> рядки світла в осях OBJ (x праворуч, y вгору, z на південь)"""
    R = {'masts/portable_light_' + n: omni((0, .895, 0), c, cd) for n, c, cd in (('white', W, 500), ('green', G, 400), ('red', R_, 400))}
    R |= {'masts/projector_light_' + n: runway((0, .356, .060), c, cd) for n, c, cd in (('white', W, 30000), ('green', G, 15000), ('red', R_, 10000))}
    R['masts/approach_light_single'] = runway((0, .790, .100), W, 30000); R['masts/approach_light_horizon_30m'] = [l for k in range(-5, 6) for l in runway((3. * k, 1.190, .100), W, 30000)]
    for h, z in ((3, 3.), (6, 5.98), (12, 11.98)): R['masts/approach_mast_%dm' % h] = [l for k in range(-2, 3) for l in runway((k, z + .470, .100), W, 30000)]
    t = math.radians(3); R['masts/portable_floodlight'] = beam((0, 1.374, .060), (0, math.sin(t), math.cos(t)), 60000)
    sys.argv = ['x']; import make_apm90 as M
    d = (-math.sin(M.AZ), math.cos(M.AZ)); p = (d[0] * .36, M.CY + d[1] * .36); o = (d[0] * 1.6, M.CY + d[1] * 1.6); q = [beam((x, M.CZ, -y), (d[0], 0, -d[1]), 600000)[i] for i, (x, y) in enumerate((p, o))]      # розсіяне світло - вже за бортом: промінь у рушія ширший за справжній і засліплював би кузов
    return R | {'vehicles/apm90_khaki': q, 'vehicles/apm90_orange': q}


def main():
    out = ARGV[0] if ARGV else os.path.join(HERE, '..')
    for n, L in lights().items():
        s = open(os.path.join(HERE, '..', 'objects', n + '.obj'), encoding='utf8').read().rstrip('\n').split('\n'); r = []; far = 0
        for l in s:
            r.append(l)
            if l.startswith('ATTR_LOD'): far = float(l.split()[2]); r += L
        assert far, n; r += (['ATTR_LOD\t%g\t%d' % (far, FAR)] + L if far < FAR else []) + ['']; f = os.path.join(out, 'objects', n + '_lit.obj'); os.makedirs(os.path.dirname(f), exist_ok=True); open(f, 'w', encoding='utf8', newline='\n').write('\n'.join(r)); print(n + '_lit', len(L), 'вогнів')


if __name__ == '__main__': main()
