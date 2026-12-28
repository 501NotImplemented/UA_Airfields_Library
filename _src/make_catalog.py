"""Каталог бібліотеки англійською: docs/catalog/<категорія>.md з прев'ю й перелік усіх ассетів у README.md між мітками <!-- assets -->.

Запуск: python make_catalog.py (після make_previews.py). Розміри - з меж ближнього LOD і далі, ширина x довжина x висота за курсу 0.
Назви типів для літаків і техніки - у NAMES: новий ассет без назви друкується в кінці."""
import os
import re

import make_release as R

ROOT = R.ROOT
NAMES = dict(l.split('=', 1) for l in '''a22=Aeroprakt A-22|an124=Antonov An-124|an12=Antonov An-12|an140=Antonov An-140|an148=Antonov An-148|an22=Antonov An-22|an24=Antonov An-24|an26=Antonov An-26|an28=Antonov An-28|an2=Antonov An-2|an30=Antonov An-30|an32=Antonov An-32|an32p=Antonov An-32P firefighter|an72=Antonov An-72|an74=Antonov An-74|be12=Beriev Be-12|blanik=LET L-13 Blanik glider|decoy_mig21=MiG-21 decoy|glider_trailer=Glider trailer|il18=Ilyushin Il-18|il28=Ilyushin Il-28|il38=Ilyushin Il-38|il62=Ilyushin Il-62|il76=Ilyushin Il-76|il78=Ilyushin Il-78|ka25=Kamov Ka-25|ka26=Kamov Ka-26|ka27=Kamov Ka-27|ka29=Kamov Ka-29|l29=Aero L-29 Delfin|l39=Aero L-39 Albatros|l410=LET L-410|li2=Lisunov Li-2|mi14=Mil Mi-14|mi24=Mil Mi-24|mi26=Mil Mi-26|mi2=Mil Mi-2|mi6=Mil Mi-6|mi8=Mil Mi-8|mig15bis=MiG-15bis|mig17f=MiG-17F|mig21=MiG-21bis|mig21um=MiG-21UM|mig23ml=MiG-23ML|mig23mld=MiG-23MLD|mig23ub=MiG-23UB|mig25pd=MiG-25PD|mig25rb=MiG-25RB|mig29=MiG-29|pzl101_gawron=PZL-101 Gawron|su15=Sukhoi Su-15|su17=Sukhoi Su-17M4|su17m4r=Sukhoi Su-17M4R|su17um3=Sukhoi Su-17UM3|su22m4=Sukhoi Su-22M4|su24m=Sukhoi Su-24M|su24mr=Sukhoi Su-24MR|su25=Sukhoi Su-25|su25ub=Sukhoi Su-25UB|su27=Sukhoi Su-27|su27ub=Sukhoi Su-27UB|su7b=Sukhoi Su-7B|su9=Sukhoi Su-9|trike=Weight-shift trike|tu134=Tupolev Tu-134|tu134ubl=Tupolev Tu-134UBL|tu142=Tupolev Tu-142|tu154=Tupolev Tu-154|tu160=Tupolev Tu-160|tu16=Tupolev Tu-16|tu16k=Tupolev Tu-16K|tu22=Tupolev Tu-22|tu22m3=Tupolev Tu-22M3|tu95=Tupolev Tu-95|wilga=PZL-104 Wilga|wreck_an24=Derelict An-24|wreck_an2=Derelict An-2|wreck_mi8=Derelict Mi-8|yak12a=Yakovlev Yak-12A|yak18t=Yakovlev Yak-18T|yak28pp=Yakovlev Yak-28PP|yak40=Yakovlev Yak-40|yak42=Yakovlev Yak-42|yak52=Yakovlev Yak-52|aa60=AA-60 airport fire engine (MAZ-7310)|aa8=AA-8/60 airport fire engine (KamAZ)|ac40=AC-40 fire engine (ZIL-131)|ac40_ural=AC-40 fire engine (Ural)|akzs75=AKZS-75 oxygen plant (ZIL-131)|ambulift=Ambulift|apa5d=APA-5D ground power unit (Ural)|apa80=APA-80 ground power unit (ZIL-131)|apm90=APM-90 landing searchlight (ZIL-130)|appa4=APPA-4 apron bus (ZIL-130 semitrailer)|as157=AS-157 aircraft service truck (ZIL-130)|atmz5=ATMZ-5 fuel and oil bowser (Ural)|atz=ATZ fuel bowser|autolift=Catering lift (ZIL-130)|belaz7421=BelAZ-7421 aircraft tug|brdm2=BRDM-2|btr70=BTR-70|de226=DE-226 snow blower (Ural)|dt75=DT-75 tractor|ep006=Balkancar EP-006 electric cart|forklift_lviv=Lviv 5 t forklift|gaz51=GAZ-51|gaz53=GAZ-53|gaz63=GAZ-63|gaz66=GAZ-66|gaz67=GAZ-67|gaz69=GAZ-69|glider_winch=Glider winch (ZIL-131)|kamaz5320=KamAZ-5320|kraz_tug=KrAZ ballast tug|kung_box=Van body off its chassis|kung_ground=Van body on the ground|kung_truck=Van truck (ZIL-130)|laz42021=LAZ-42021 bus|laz695=LAZ-695 bus|liaz677=LiAZ-677 bus|maz537=MAZ-537 tractor|moskvich=Moskvich|mtz80=MTZ-80 tractor|mz66=MZ-66 oil bowser (GAZ-66)|p15=P-15 radar (ZIL-157)|p18_antenna=P-18 radar, antenna truck (Ural)|p18_van=P-18 radar, control van (Ural)|p19=P-19 radar (ZIL-131)|p37=P-37 radar|paz3205=PAZ-3205 bus|pm130=PM-130B street washer (ZIL-130)|pr11=PR-11 missile transporter (ZIL-157)|prv13=PRV-13 height finder|r140=R-140 radio station (ZIL-131)|r409=R-409 radio relay (ZIL-131)|rsp10=RSP-10 landing radar (ZIL-131)|rsp6=RSP-6M2 landing radar|rsp6_comms=RSP-6M2 communications van|s125_launcher=S-125 launcher|s75_launcher=S-75 launcher|skp11=SKP-11 start control post|snr125=SNR-125 antenna post|spt114=SPT-114 passenger stairs|spt154=SPT-154 passenger stairs|t16=T-16M tractor|tavria=ZAZ Tavria|thermal_truck=Thermal runway de-icer (KrAZ)|tms65=TMS-65 thermal decontamination truck (Ural)|tz22=TZ-22 fuel bowser (KrAZ)|tz5=TZ-5-375 fuel bowser (Ural)|tz60=TZ-60 fuel bowser (MAZ-537)|uaz452=UAZ-452|uaz469=UAZ-469|ump350=UMP-350 heater (ZIL-131)|upg300=UPG-300 hydraulic unit (ZIL-131)|ural_command=Ural mobile command post|ural_kung=Ural van truck|vaz2101=VAZ-2101|volga=GAZ Volga|vz20=VZ-20-350 compressed air truck (ZIL-131)|wind_machine=Jet blower (KrAZ)|wreck_gaz51=Derelict GAZ-51|wreck_gaz69=Derelict GAZ-69|wreck_laz695=Derelict LAZ-695|wreck_luaz967=Derelict LuAZ-967|wreck_raf2203=Derelict RAF-2203|wreck_zaz968=Derelict ZAZ-968|wreck_zil157=Derelict ZIL-157|zaz968=ZAZ-968|zil130_semitrailer=ZIL-130 with semitrailer|zil130_tug=ZIL-130 tug|zil131_kung=ZIL-131 van truck|zil157=ZIL-157|zis5=ZIS-5|zu23=ZU-23 anti-aircraft gun'''.split('|'))
TITLES = dict(aircraft='Aircraft and helicopters', vehicles='Vehicles', apron='Apron equipment and markings', buildings='Buildings', earthworks='Earthworks and shelters', fences='Fences, gates and barriers', fire_safety='Fire safety', flying_start='Aeroclub flying start', fuel_storage='Fuel storage', ground_equipment='Ground equipment', masts='Masts and poles', navaids='Navigation aids', obstacles='Obstacles', ordnance='Ordnance', ammo_storage='Ammunition storage', power='Power supply', field_camp='Field camp and camouflage', helipad='Helipad', monuments='Aircraft monuments', obstacle_course='Obstacle course', parachute_training='Parachute training ground', pavement='Pavement', recreation='Recreation and sport', signs='Signs and runway markers', stand_numbers='Stand numbers 1-20', weather_station='Weather station')
SAMPLE = dict(aircraft='su27_blue', vehicles='aa60_red', buildings='hangar_polygonal_roof_20x30m', masts='apron_mast_22m', navaids='rsbn4n_khaki', power='diesel_house', field_camp='tent_large_green', earthworks='sam_revetment_ring', fuel_storage='tank_vertical_200m3', fences='gate_steel_6m_closed', helipad='slabs_h_new', apron='runup_pad_fighter', recreation='gazebo_wooden', weather_station='plot_26x26m', signs='notice_board_roofed', stand_numbers='board_large_01', obstacle_course='course_80m', ammo_storage='magazine_open', fire_safety='fire_board', ground_equipment='towbar_fighter_red', flying_start='windsock_pole_5m')
missing = []


def label(cat, n):
    if cat not in ('aircraft', 'vehicles'): return n.replace('_', ' ').capitalize()
    w = n.split('_')
    for i in range(len(w), 0, -1):
        k = '_'.join(w[:i])
        if k in NAMES: rest = ' '.join(w[i:]); return NAMES[k] + (', ' + rest if rest else '')
    missing.append(cat + '/' + n); return n


def main():
    groups, heads, b = {}, {}, {}
    for l in open(os.path.join(ROOT, 'library.txt'), encoding='utf-8'):
        if l.startswith('DEPRECATED'): break
        m = re.match(r'# (\w+)/(\w+): (.+)', l)
        if m: heads[m[1], m[2]] = m[3].strip()
        w = l.split()
        if w[:1] == ['EXPORT'] and len(w) == 3: p = w[1].split('/'); groups.setdefault(p[1], {}).setdefault(p[2] if len(p) > 3 else '', []).append((w[1], w[2]))
    os.makedirs(os.path.join(ROOT, 'docs', 'catalog'), exist_ok=True); order = [c for c in TITLES if c in groups]; assert set(order) == set(groups), set(groups) - set(order); nopic = []
    def cell(cat, v, real):
        n = os.path.basename(real).rsplit('.', 1)[0]; q = R.bounds(real); size = '' if not q else '<br>%.3g x %.3g x %.3g m' % (q[3] - q[0], q[5] - q[2], q[4] - q[1]); size = size or '<br>' + {'fac': 'facade: draw a line', 'pol': 'draped polygon'}[real[-3:]]
        pic = 'docs/previews/%s/%s.jpg' % (cat, n)
        if not os.path.exists(os.path.join(ROOT, pic)): nopic.append(pic)
        return '<td align="center" valign="top" width="25%%"><a name="%s"></a><img src="../previews/%s/%s.jpg" width="200" alt="%s"><br><b>%s</b><br><code>%s</code>%s</td>' % (n, cat, n, label(cat, n), label(cat, n), n, size)
    for cat in order:
        t = ['# ' + TITLES[cat], '', '[All categories](../../README.md#assets)', '', 'Size is width x length x height at heading 0. In WED the path is `ua_airfields/%s/`%s followed by the name shown under the picture.' % (cat, ' and the subgroup,' if '' not in groups[cat] else ''), '']
        if any(r.endswith('_lit.obj') for L in groups[cat].values() for _, r in L): t += ['Objects ending in `_lit` glow at night. Use them only where `apt.dat` has no lights of its own: portable lights, old approach layouts, floodlights. Elsewhere take the plain object, otherwise the light doubles.', '']
        for sub, L in groups[cat].items():
            if sub: t += ['## ' + heads.get((cat, sub), sub), '', '`ua_airfields/%s/%s/`' % (cat, sub), '']
            t.append('<table>'); C = [cell(cat, *q) for q in L]
            for i in range(0, len(C), 4): t += ['<tr>'] + C[i:i + 4] + ['</tr>']
            t += ['</table>', '']
        open(os.path.join(ROOT, 'docs', 'catalog', cat + '.md'), 'w', encoding='utf-8', newline='\n').write('\n'.join(t))
    N = {c: sum(map(len, groups[c].values())) for c in order}; t = ['%d assets in %d categories. Click a category for pictures, names and sizes of everything in it.' % (sum(N.values()), len(order)), '', '<table>']; C = []
    for c in order:
        real = [r for L in groups[c].values() for _, r in L]; n = SAMPLE.get(c); n = n if any(r.rsplit('/', 1)[1].rsplit('.', 1)[0] == n for r in real) else os.path.basename(real[0]).rsplit('.', 1)[0]
        if c in SAMPLE and n != SAMPLE[c]: print('немає зразка', c, SAMPLE[c])
        C.append('<td align="center" width="20%%"><a href="docs/catalog/%s.md"><img src="docs/previews/%s/%s.jpg" width="160" alt="%s"><br><b>%s</b></a><br>%d</td>' % (c, c, n, TITLES[c], TITLES[c], N[c]))
    for i in range(0, len(C), 5): t += ['<tr>'] + C[i:i + 5] + ['</tr>']
    t += ['</table>', '', '### Full list', '']
    for c in order:
        t += ['<details><summary><b>%s</b> (%d)</summary>' % (TITLES[c], N[c]), '']
        for sub, L in groups[c].items():
            names = ['[`%s`](docs/catalog/%s.md#%s)' % ((n := os.path.basename(r).rsplit('.', 1)[0]), c, n) for _, r in L]
            if c in ('aircraft', 'vehicles'):
                kinds = {}
                for (v, r), s in zip(L, names): kinds.setdefault(label(c, os.path.basename(r)[:-4]).split(',')[0] if not label(c, os.path.basename(r)[:-4]).startswith('P-18') else 'P-18 radar', []).append(s)
                t += ['**%s**' % heads.get((c, sub), sub), ''] + ['- %s: %s' % (k, ', '.join(q)) for k, q in kinds.items()] + ['']
            else: t += (['**%s**' % heads.get((c, sub), sub), ''] if sub else []) + [', '.join(names), '']
        t += ['</details>', '']
    p = os.path.join(ROOT, 'README.md'); s = open(p, encoding='utf-8').read(); a, z = '<!-- assets -->', '<!-- /assets -->'; i, j = s.index(a) + len(a), s.index(z); open(p, 'w', encoding='utf-8', newline='\n').write(s[:i] + '\n' + '\n'.join(t).rstrip() + '\n' + s[j:])
    print('ассетів', sum(N.values()), '| без назви:', sorted(set(missing)) or 'немає', '| без прев\'ю:', len(nopic), nopic[:5])


if __name__ == '__main__': main()
