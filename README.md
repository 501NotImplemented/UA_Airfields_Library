# UA_Airfields_Library

Object library for Ukrainian airfields in **X-Plane 12** and **Microsoft Flight Simulator 2024**: static aircraft, airfield vehicles, radars, buildings, fences, navigation aids, signs and more.
Most objects also suit other airfields of the former Soviet Union and Eastern Europe.

![Version](https://img.shields.io/badge/version-1.0.0-blue) ![X-Plane 12](https://img.shields.io/badge/X--Plane-12-informational) ![MSFS 2024](https://img.shields.io/badge/MSFS-2024-informational)

> **Note:** the pictures here are Blender renders. The assets have not all been checked inside the simulators yet, so please report anything that looks wrong in [Issues](https://github.com/501NotImplemented/UA_Airfields_Library/issues).

## Install

### X-Plane 12

The library is split into modules, one for each asset category. They do not depend on each other: take only the ones you, or the sceneries you use, need. All are in the [latest release](https://github.com/501NotImplemented/UA_Airfields_Library/releases/latest).

| Module | Contents | Assets | Download | Unpacked |
|---|---|---|---|---|
| `aircraft` | [Aircraft and helicopters](docs/catalog/aircraft.md) | 163 | 1.7 GB | 2.3 GB |
| `ammo_storage` | [Ammunition storage](docs/catalog/ammo_storage.md) | 4 | 5 MB | 8 MB |
| `apron` | [Apron equipment and markings](docs/catalog/apron.md) | 32 | 14 MB | 20 MB |
| `buildings` | [Buildings](docs/catalog/buildings.md) | 33 | 42 MB | 54 MB |
| `earthworks` | [Earthworks and shelters](docs/catalog/earthworks.md) | 12 | 19 MB | 21 MB |
| `fences` | [Fences, gates and barriers](docs/catalog/fences.md) | 20 | 13 MB | 15 MB |
| `field_camp` | [Field camp and camouflage](docs/catalog/field_camp.md) | 13 | 19 MB | 27 MB |
| `fire_safety` | [Fire safety](docs/catalog/fire_safety.md) | 10 | 11 MB | 14 MB |
| `flying_start` | [Aeroclub flying start](docs/catalog/flying_start.md) | 26 | 11 MB | 12 MB |
| `fuel_storage` | [Fuel storage](docs/catalog/fuel_storage.md) | 8 | 19 MB | 21 MB |
| `ground_equipment` | [Ground equipment](docs/catalog/ground_equipment.md) | 56 | 43 MB | 70 MB |
| `helipad` | [Helipad](docs/catalog/helipad.md) | 10 | 17 MB | 18 MB |
| `masts` | [Masts and poles](docs/catalog/masts.md) | 43 | 11 MB | 25 MB |
| `monuments` | [Aircraft monuments](docs/catalog/monuments.md) | 3 | 21 MB | 30 MB |
| `navaids` | [Navigation aids](docs/catalog/navaids.md) | 21 | 26 MB | 50 MB |
| `obstacle_course` | [Obstacle course](docs/catalog/obstacle_course.md) | 8 | 4 MB | 5 MB |
| `obstacles` | [Obstacles](docs/catalog/obstacles.md) | 13 | 7 MB | 8 MB |
| `ordnance` | [Ordnance](docs/catalog/ordnance.md) | 9 | 4 MB | 9 MB |
| `parachute_training` | [Parachute training ground](docs/catalog/parachute_training.md) | 6 | 5 MB | 8 MB |
| `pavement` | [Pavement](docs/catalog/pavement.md) | 11 | 23 MB | 24 MB |
| `power` | [Power supply](docs/catalog/power.md) | 24 | 12 MB | 19 MB |
| `recreation` | [Recreation and sport](docs/catalog/recreation.md) | 19 | 21 MB | 25 MB |
| `signs` | [Signs and runway markers](docs/catalog/signs.md) | 19 | 22 MB | 22 MB |
| `stand_numbers` | [Stand numbers 1-20](docs/catalog/stand_numbers.md) | 80 | 4 MB | 5 MB |
| `vehicles` | [Vehicles](docs/catalog/vehicles.md) | 207 | 804 MB | 2.2 GB |
| `weather_station` | [Weather station](docs/catalog/weather_station.md) | 12 | 4 MB | 10 MB |

1. If you have version 1.0.0, delete its `UA_Airfields_Library` folder first: it holds the same assets.
2. Download `UA_Airfields_Library_<module>_<version>.zip` for each module you need.
3. Unpack the `UA_Airfields_Library_<module>` folder into `X-Plane 12/Custom Scenery`.
4. Restart X-Plane. To update a module, replace its folder; to remove it, delete the folder.

If you clone the repository instead, `_src` and `docs` are not needed in the simulator.

### MSFS 2024

The library is split into four packages. Each works on its own, so take only what you or the scenery you use need. All are in the [latest release](https://github.com/501NotImplemented/UA_Airfields_Library/releases/latest).

| Package | Contents | Download | Unpacked |
|---|---|---|---|
| `airfield` | buildings, fences, masts, signs, navigation aids, apron and ground equipment, pavement | 0.2 GB | 0.5 GB |
| `vehicles` | vehicles, radars | 0.7 GB | 1.6 GB |
| `aircraft-transport` | airliners, transports, helicopters, aeroclub aircraft | 0.7 GB | 1.6 GB |
| `aircraft-combat` | combat, naval and training aircraft | 0.5 GB | 1.4 GB |

1. Download `UA_Airfields_Library_MSFS2024_<package>_<version>.zip`.
2. Unpack the `uaairfields-library-<package>` folder into the MSFS 2024 `Community` folder.
3. Restart the simulator. To update, replace the whole folder.

The packages only add models: nothing appears at an airport until a scenery places them.

## Use in your scenery

**X-Plane 12**

- In World Editor (WED) the assets are in the library list under `ua_airfields`.
- Tell your users which modules of this library to install and in which version, or newer. The module name is the second part of the asset path: `ua_airfields/vehicles/...` is in `vehicles`. Please link to the library instead of copying files into your package.
- Do not submit sceneries that use it to the X-Plane Scenery Gateway: only the default X-Plane library is accepted there.
- At heading 0 aircraft and vehicles face north. Signs, boards and most buildings face south.

**MSFS 2024**

- The models are named `uaaf_<category>_<name>`. `models.csv` in each package lists names and GUIDs, and the GUIDs stay the same in later versions.
- Tell your users which of the four packages your scenery needs.
- Fences come as separate panel models, and ground parts of some objects as separate `_ground` models. Windsocks and flags do not move.

From version 1.0.0 on, published paths stay, and an asset keeps its origin, size and direction. A different shape gets a new name.

## Assets

<!-- assets -->
862 assets in 26 categories. Click a category for pictures, names and sizes of everything in it.

<table>
<tr>
<td align="center" width="20%"><a href="docs/catalog/aircraft.md"><img src="docs/previews/aircraft/su27_blue.jpg" width="160" alt="Aircraft and helicopters"><br><b>Aircraft and helicopters</b></a><br>163</td>
<td align="center" width="20%"><a href="docs/catalog/vehicles.md"><img src="docs/previews/vehicles/aa60_red.jpg" width="160" alt="Vehicles"><br><b>Vehicles</b></a><br>207</td>
<td align="center" width="20%"><a href="docs/catalog/apron.md"><img src="docs/previews/apron/runup_pad_fighter.jpg" width="160" alt="Apron equipment and markings"><br><b>Apron equipment and markings</b></a><br>32</td>
<td align="center" width="20%"><a href="docs/catalog/buildings.md"><img src="docs/previews/buildings/hangar_polygonal_roof_20x30m.jpg" width="160" alt="Buildings"><br><b>Buildings</b></a><br>33</td>
<td align="center" width="20%"><a href="docs/catalog/earthworks.md"><img src="docs/previews/earthworks/sam_revetment_ring.jpg" width="160" alt="Earthworks and shelters"><br><b>Earthworks and shelters</b></a><br>12</td>
</tr>
<tr>
<td align="center" width="20%"><a href="docs/catalog/fences.md"><img src="docs/previews/fences/gate_steel_6m_closed.jpg" width="160" alt="Fences, gates and barriers"><br><b>Fences, gates and barriers</b></a><br>20</td>
<td align="center" width="20%"><a href="docs/catalog/fire_safety.md"><img src="docs/previews/fire_safety/fire_board.jpg" width="160" alt="Fire safety"><br><b>Fire safety</b></a><br>10</td>
<td align="center" width="20%"><a href="docs/catalog/flying_start.md"><img src="docs/previews/flying_start/windsock_pole_5m.jpg" width="160" alt="Aeroclub flying start"><br><b>Aeroclub flying start</b></a><br>26</td>
<td align="center" width="20%"><a href="docs/catalog/fuel_storage.md"><img src="docs/previews/fuel_storage/tank_vertical_200m3.jpg" width="160" alt="Fuel storage"><br><b>Fuel storage</b></a><br>8</td>
<td align="center" width="20%"><a href="docs/catalog/ground_equipment.md"><img src="docs/previews/ground_equipment/towbar_fighter_red.jpg" width="160" alt="Ground equipment"><br><b>Ground equipment</b></a><br>56</td>
</tr>
<tr>
<td align="center" width="20%"><a href="docs/catalog/masts.md"><img src="docs/previews/masts/apron_mast_22m.jpg" width="160" alt="Masts and poles"><br><b>Masts and poles</b></a><br>43</td>
<td align="center" width="20%"><a href="docs/catalog/navaids.md"><img src="docs/previews/navaids/rsbn4n_khaki.jpg" width="160" alt="Navigation aids"><br><b>Navigation aids</b></a><br>21</td>
<td align="center" width="20%"><a href="docs/catalog/obstacles.md"><img src="docs/previews/obstacles/fbs_12_6_6.jpg" width="160" alt="Obstacles"><br><b>Obstacles</b></a><br>13</td>
<td align="center" width="20%"><a href="docs/catalog/ordnance.md"><img src="docs/previews/ordnance/drop_tank_cradle.jpg" width="160" alt="Ordnance"><br><b>Ordnance</b></a><br>9</td>
<td align="center" width="20%"><a href="docs/catalog/ammo_storage.md"><img src="docs/previews/ammo_storage/magazine_open.jpg" width="160" alt="Ammunition storage"><br><b>Ammunition storage</b></a><br>4</td>
</tr>
<tr>
<td align="center" width="20%"><a href="docs/catalog/power.md"><img src="docs/previews/power/diesel_house.jpg" width="160" alt="Power supply"><br><b>Power supply</b></a><br>24</td>
<td align="center" width="20%"><a href="docs/catalog/field_camp.md"><img src="docs/previews/field_camp/tent_large_green.jpg" width="160" alt="Field camp and camouflage"><br><b>Field camp and camouflage</b></a><br>13</td>
<td align="center" width="20%"><a href="docs/catalog/helipad.md"><img src="docs/previews/helipad/slabs_h_new.jpg" width="160" alt="Helipad"><br><b>Helipad</b></a><br>10</td>
<td align="center" width="20%"><a href="docs/catalog/monuments.md"><img src="docs/previews/monuments/mig21_pylon.jpg" width="160" alt="Aircraft monuments"><br><b>Aircraft monuments</b></a><br>3</td>
<td align="center" width="20%"><a href="docs/catalog/obstacle_course.md"><img src="docs/previews/obstacle_course/course_80m.jpg" width="160" alt="Obstacle course"><br><b>Obstacle course</b></a><br>8</td>
</tr>
<tr>
<td align="center" width="20%"><a href="docs/catalog/parachute_training.md"><img src="docs/previews/parachute_training/exit_platform.jpg" width="160" alt="Parachute training ground"><br><b>Parachute training ground</b></a><br>6</td>
<td align="center" width="20%"><a href="docs/catalog/pavement.md"><img src="docs/previews/pavement/k1d_steel_planking.jpg" width="160" alt="Pavement"><br><b>Pavement</b></a><br>11</td>
<td align="center" width="20%"><a href="docs/catalog/recreation.md"><img src="docs/previews/recreation/gazebo_wooden.jpg" width="160" alt="Recreation and sport"><br><b>Recreation and sport</b></a><br>19</td>
<td align="center" width="20%"><a href="docs/catalog/signs.md"><img src="docs/previews/signs/notice_board_roofed.jpg" width="160" alt="Signs and runway markers"><br><b>Signs and runway markers</b></a><br>19</td>
<td align="center" width="20%"><a href="docs/catalog/stand_numbers.md"><img src="docs/previews/stand_numbers/board_large_01.jpg" width="160" alt="Stand numbers 1-20"><br><b>Stand numbers 1-20</b></a><br>80</td>
</tr>
<tr>
<td align="center" width="20%"><a href="docs/catalog/weather_station.md"><img src="docs/previews/weather_station/plot_26x26m.jpg" width="160" alt="Weather station"><br><b>Weather station</b></a><br>12</td>
</tr>
</table>

### Full list

<details><summary><b>Aircraft and helicopters</b> (163)</summary>

**Aeroclub and light aircraft**

- Aeroprakt A-22: [`a22_white`](docs/catalog/aircraft.md#a22_white), [`a22_yellow`](docs/catalog/aircraft.md#a22_yellow)
- Antonov An-2: [`an2_parked`](docs/catalog/aircraft.md#an2_parked)
- LET L-13 Blanik glider: [`blanik_silver`](docs/catalog/aircraft.md#blanik_silver), [`blanik_white`](docs/catalog/aircraft.md#blanik_white)
- Glider trailer: [`glider_trailer`](docs/catalog/aircraft.md#glider_trailer)
- PZL-101 Gawron: [`pzl101_gawron`](docs/catalog/aircraft.md#pzl101_gawron)
- Weight-shift trike: [`trike_blue`](docs/catalog/aircraft.md#trike_blue), [`trike_red`](docs/catalog/aircraft.md#trike_red)
- PZL-104 Wilga: [`wilga_red`](docs/catalog/aircraft.md#wilga_red), [`wilga_yellow`](docs/catalog/aircraft.md#wilga_yellow)
- Yakovlev Yak-12A: [`yak12a`](docs/catalog/aircraft.md#yak12a)
- Yakovlev Yak-18T: [`yak18t_blue`](docs/catalog/aircraft.md#yak18t_blue), [`yak18t_red`](docs/catalog/aircraft.md#yak18t_red)
- Yakovlev Yak-52: [`yak52_blue`](docs/catalog/aircraft.md#yak52_blue), [`yak52_red`](docs/catalog/aircraft.md#yak52_red)

**Airliners**

- Antonov An-24: [`an24_stripes`](docs/catalog/aircraft.md#an24_stripes), [`an24_white`](docs/catalog/aircraft.md#an24_white)
- Antonov An-28: [`an28_blue`](docs/catalog/aircraft.md#an28_blue), [`an28_ua`](docs/catalog/aircraft.md#an28_ua)
- Antonov An-74: [`an74_antonov`](docs/catalog/aircraft.md#an74_antonov), [`an74_ua`](docs/catalog/aircraft.md#an74_ua)
- Antonov An-140: [`an140_blue`](docs/catalog/aircraft.md#an140_blue), [`an140_red`](docs/catalog/aircraft.md#an140_red)
- Antonov An-148: [`an148_blue`](docs/catalog/aircraft.md#an148_blue), [`an148_ua`](docs/catalog/aircraft.md#an148_ua)
- Ilyushin Il-18: [`il18_blue`](docs/catalog/aircraft.md#il18_blue), [`il18_white`](docs/catalog/aircraft.md#il18_white)
- Ilyushin Il-62: [`il62_blue`](docs/catalog/aircraft.md#il62_blue), [`il62_ua`](docs/catalog/aircraft.md#il62_ua)
- LET L-410: [`l410_blue`](docs/catalog/aircraft.md#l410_blue), [`l410_red`](docs/catalog/aircraft.md#l410_red)
- Lisunov Li-2: [`li2_metal`](docs/catalog/aircraft.md#li2_metal)
- Tupolev Tu-134: [`tu134_navy`](docs/catalog/aircraft.md#tu134_navy), [`tu134_white`](docs/catalog/aircraft.md#tu134_white)
- Tupolev Tu-154: [`tu154_blue`](docs/catalog/aircraft.md#tu154_blue), [`tu154_ua`](docs/catalog/aircraft.md#tu154_ua)
- Yakovlev Yak-40: [`yak40_blue`](docs/catalog/aircraft.md#yak40_blue), [`yak40_navy`](docs/catalog/aircraft.md#yak40_navy)
- Yakovlev Yak-42: [`yak42_lviv`](docs/catalog/aircraft.md#yak42_lviv)

**Bombers**

- Ilyushin Il-28: [`il28_grey`](docs/catalog/aircraft.md#il28_grey), [`il28_silver`](docs/catalog/aircraft.md#il28_silver)
- Tupolev Tu-16: [`tu16_silver`](docs/catalog/aircraft.md#tu16_silver)
- Tupolev Tu-16K: [`tu16k_white`](docs/catalog/aircraft.md#tu16k_white)
- Tupolev Tu-22: [`tu22_metal`](docs/catalog/aircraft.md#tu22_metal)
- Tupolev Tu-22M3: [`tu22m3_stored`](docs/catalog/aircraft.md#tu22m3_stored), [`tu22m3_ua`](docs/catalog/aircraft.md#tu22m3_ua)
- Tupolev Tu-95: [`tu95_grey`](docs/catalog/aircraft.md#tu95_grey)
- Tupolev Tu-160: [`tu160_stored`](docs/catalog/aircraft.md#tu160_stored), [`tu160_ua`](docs/catalog/aircraft.md#tu160_ua)

**Decoys**

- MiG-21 decoy: [`decoy_mig21_green`](docs/catalog/aircraft.md#decoy_mig21_green), [`decoy_mig21_grey`](docs/catalog/aircraft.md#decoy_mig21_grey)

**Fighters and interceptors**

- MiG-15bis: [`mig15bis_metal`](docs/catalog/aircraft.md#mig15bis_metal), [`mig15bis_monument`](docs/catalog/aircraft.md#mig15bis_monument)
- MiG-17F: [`mig17f_metal`](docs/catalog/aircraft.md#mig17f_metal), [`mig17f_monument`](docs/catalog/aircraft.md#mig17f_monument)
- MiG-21bis: [`mig21_camo`](docs/catalog/aircraft.md#mig21_camo), [`mig21_metal`](docs/catalog/aircraft.md#mig21_metal)
- MiG-23ML: [`mig23ml_camo`](docs/catalog/aircraft.md#mig23ml_camo), [`mig23ml_grey`](docs/catalog/aircraft.md#mig23ml_grey)
- MiG-23MLD: [`mig23mld_brown`](docs/catalog/aircraft.md#mig23mld_brown), [`mig23mld_green`](docs/catalog/aircraft.md#mig23mld_green)
- MiG-23UB: [`mig23ub_camo`](docs/catalog/aircraft.md#mig23ub_camo), [`mig23ub_stored`](docs/catalog/aircraft.md#mig23ub_stored)
- MiG-25PD: [`mig25pd_ua`](docs/catalog/aircraft.md#mig25pd_ua)
- MiG-29: [`mig29_grey`](docs/catalog/aircraft.md#mig29_grey), [`mig29_pixel`](docs/catalog/aircraft.md#mig29_pixel)
- Sukhoi Su-9: [`su9_k5`](docs/catalog/aircraft.md#su9_k5), [`su9_metal`](docs/catalog/aircraft.md#su9_metal)
- Sukhoi Su-15: [`su15_metal`](docs/catalog/aircraft.md#su15_metal), [`su15_stored`](docs/catalog/aircraft.md#su15_stored)
- Sukhoi Su-27: [`su27_blue`](docs/catalog/aircraft.md#su27_blue), [`su27_pixel`](docs/catalog/aircraft.md#su27_pixel)

**Helicopters**

- Kamov Ka-25: [`ka25_pl`](docs/catalog/aircraft.md#ka25_pl), [`ka25_stored`](docs/catalog/aircraft.md#ka25_stored)
- Kamov Ka-26: [`ka26_agro`](docs/catalog/aircraft.md#ka26_agro), [`ka26_blue`](docs/catalog/aircraft.md#ka26_blue), [`ka26_red`](docs/catalog/aircraft.md#ka26_red)
- Kamov Ka-27: [`ka27_pl`](docs/catalog/aircraft.md#ka27_pl), [`ka27_ps`](docs/catalog/aircraft.md#ka27_ps)
- Kamov Ka-29: [`ka29`](docs/catalog/aircraft.md#ka29)
- Mil Mi-2: [`mi2_canvas_cover`](docs/catalog/aircraft.md#mi2_canvas_cover), [`mi2_crimson`](docs/catalog/aircraft.md#mi2_crimson), [`mi2_white`](docs/catalog/aircraft.md#mi2_white), [`mi2_yellow`](docs/catalog/aircraft.md#mi2_yellow)
- Mil Mi-6: [`mi6`](docs/catalog/aircraft.md#mi6), [`mi6_stored`](docs/catalog/aircraft.md#mi6_stored)
- Mil Mi-8: [`mi8_blue`](docs/catalog/aircraft.md#mi8_blue), [`mi8_camo`](docs/catalog/aircraft.md#mi8_camo), [`mi8_rescue`](docs/catalog/aircraft.md#mi8_rescue), [`mi8_white`](docs/catalog/aircraft.md#mi8_white)
- Mil Mi-14: [`mi14_bt`](docs/catalog/aircraft.md#mi14_bt), [`mi14_pl`](docs/catalog/aircraft.md#mi14_pl)
- Mil Mi-24: [`mi24_green`](docs/catalog/aircraft.md#mi24_green), [`mi24_grey`](docs/catalog/aircraft.md#mi24_grey)
- Mil Mi-26: [`mi26_camo`](docs/catalog/aircraft.md#mi26_camo), [`mi26_white`](docs/catalog/aircraft.md#mi26_white)

**Maritime patrol aircraft**

- Beriev Be-12: [`be12_stored`](docs/catalog/aircraft.md#be12_stored), [`be12_ua`](docs/catalog/aircraft.md#be12_ua)
- Ilyushin Il-38: [`il38_stored`](docs/catalog/aircraft.md#il38_stored), [`il38_ua`](docs/catalog/aircraft.md#il38_ua)
- Tupolev Tu-142: [`tu142_stored`](docs/catalog/aircraft.md#tu142_stored), [`tu142_ua`](docs/catalog/aircraft.md#tu142_ua)

**Reconnaissance and electronic warfare**

- Antonov An-30: [`an30_grey`](docs/catalog/aircraft.md#an30_grey), [`an30_white`](docs/catalog/aircraft.md#an30_white)
- MiG-25RB: [`mig25rb_stored`](docs/catalog/aircraft.md#mig25rb_stored), [`mig25rb_ua`](docs/catalog/aircraft.md#mig25rb_ua)
- Sukhoi Su-17M4R: [`su17m4r_camo`](docs/catalog/aircraft.md#su17m4r_camo), [`su17m4r_faded`](docs/catalog/aircraft.md#su17m4r_faded)
- Sukhoi Su-24MR: [`su24mr_grey`](docs/catalog/aircraft.md#su24mr_grey), [`su24mr_pixel`](docs/catalog/aircraft.md#su24mr_pixel)
- Yakovlev Yak-28PP: [`yak28pp_camo`](docs/catalog/aircraft.md#yak28pp_camo), [`yak28pp_stored`](docs/catalog/aircraft.md#yak28pp_stored)

**Strike aircraft**

- Sukhoi Su-7B: [`su7b_camo`](docs/catalog/aircraft.md#su7b_camo), [`su7b_metal`](docs/catalog/aircraft.md#su7b_metal)
- Sukhoi Su-17M4: [`su17_camo`](docs/catalog/aircraft.md#su17_camo), [`su17_faded`](docs/catalog/aircraft.md#su17_faded)
- Sukhoi Su-22M4: [`su22m4_grey`](docs/catalog/aircraft.md#su22m4_grey), [`su22m4_nato`](docs/catalog/aircraft.md#su22m4_nato)
- Sukhoi Su-24M: [`su24m_grey`](docs/catalog/aircraft.md#su24m_grey), [`su24m_pixel`](docs/catalog/aircraft.md#su24m_pixel)
- Sukhoi Su-25: [`su25_camo`](docs/catalog/aircraft.md#su25_camo), [`su25_pixel`](docs/catalog/aircraft.md#su25_pixel)

**Military trainers**

- Aero L-29 Delfin: [`l29_silver`](docs/catalog/aircraft.md#l29_silver), [`l29_white`](docs/catalog/aircraft.md#l29_white)
- Aero L-39 Albatros: [`l39_camo`](docs/catalog/aircraft.md#l39_camo), [`l39_grey`](docs/catalog/aircraft.md#l39_grey)
- MiG-21UM: [`mig21um_camo`](docs/catalog/aircraft.md#mig21um_camo), [`mig21um_metal`](docs/catalog/aircraft.md#mig21um_metal)
- Sukhoi Su-17UM3: [`su17um3_camo`](docs/catalog/aircraft.md#su17um3_camo), [`su17um3_faded`](docs/catalog/aircraft.md#su17um3_faded)
- Sukhoi Su-25UB: [`su25ub_camo`](docs/catalog/aircraft.md#su25ub_camo), [`su25ub_pixel`](docs/catalog/aircraft.md#su25ub_pixel)
- Sukhoi Su-27UB: [`su27ub_blue`](docs/catalog/aircraft.md#su27ub_blue), [`su27ub_pixel`](docs/catalog/aircraft.md#su27ub_pixel)
- Tupolev Tu-134UBL: [`tu134ubl_blue`](docs/catalog/aircraft.md#tu134ubl_blue), [`tu134ubl_stored`](docs/catalog/aircraft.md#tu134ubl_stored)

**Military transport and tankers**

- Antonov An-12: [`an12_blue`](docs/catalog/aircraft.md#an12_blue), [`an12_grey`](docs/catalog/aircraft.md#an12_grey), [`an12_grey_26`](docs/catalog/aircraft.md#an12_grey_26), [`an12_red`](docs/catalog/aircraft.md#an12_red)
- Antonov An-22: [`an22_stored`](docs/catalog/aircraft.md#an22_stored), [`an22_white`](docs/catalog/aircraft.md#an22_white)
- Antonov An-24: [`an24_ua_blue`](docs/catalog/aircraft.md#an24_ua_blue), [`an24_ua_grey`](docs/catalog/aircraft.md#an24_ua_grey), [`an24_ua_stripe`](docs/catalog/aircraft.md#an24_ua_stripe)
- Antonov An-26: [`an26_grey`](docs/catalog/aircraft.md#an26_grey), [`an26_white`](docs/catalog/aircraft.md#an26_white)
- Antonov An-32: [`an32_white`](docs/catalog/aircraft.md#an32_white)
- Antonov An-32P firefighter: [`an32p_red`](docs/catalog/aircraft.md#an32p_red)
- Antonov An-72: [`an72_stored`](docs/catalog/aircraft.md#an72_stored), [`an72_ua`](docs/catalog/aircraft.md#an72_ua)
- Antonov An-124: [`an124_blue`](docs/catalog/aircraft.md#an124_blue), [`an124_white`](docs/catalog/aircraft.md#an124_white)
- Ilyushin Il-76: [`il76_blue`](docs/catalog/aircraft.md#il76_blue), [`il76_white`](docs/catalog/aircraft.md#il76_white), [`il76_yellow`](docs/catalog/aircraft.md#il76_yellow)
- Ilyushin Il-78: [`il78_blue`](docs/catalog/aircraft.md#il78_blue)
- Lisunov Li-2: [`li2_green`](docs/catalog/aircraft.md#li2_green)

**Derelict aircraft**

- Derelict An-2: [`wreck_an2_hull`](docs/catalog/aircraft.md#wreck_an2_hull), [`wreck_an2_torn`](docs/catalog/aircraft.md#wreck_an2_torn)
- Derelict An-24: [`wreck_an24_white`](docs/catalog/aircraft.md#wreck_an24_white)
- Derelict Mi-8: [`wreck_mi8_blue`](docs/catalog/aircraft.md#wreck_mi8_blue)

</details>

<details><summary><b>Vehicles</b> (207)</summary>

**Air defence launchers, armoured vehicles**

- BRDM-2: [`brdm2_khaki`](docs/catalog/vehicles.md#brdm2_khaki)
- BTR-70: [`btr70_khaki`](docs/catalog/vehicles.md#btr70_khaki)
- PR-11 missile transporter (ZIL-157): [`pr11_empty_khaki`](docs/catalog/vehicles.md#pr11_empty_khaki), [`pr11_loaded_khaki`](docs/catalog/vehicles.md#pr11_loaded_khaki)
- S-75 launcher: [`s75_launcher_empty`](docs/catalog/vehicles.md#s75_launcher_empty), [`s75_launcher_loaded`](docs/catalog/vehicles.md#s75_launcher_loaded)
- S-125 launcher: [`s125_launcher_empty`](docs/catalog/vehicles.md#s125_launcher_empty), [`s125_launcher_loaded`](docs/catalog/vehicles.md#s125_launcher_loaded)
- ZU-23 anti-aircraft gun: [`zu23_khaki`](docs/catalog/vehicles.md#zu23_khaki)

**Power, gas, heating and inspection vehicles**

- AKZS-75 oxygen plant (ZIL-131): [`akzs75_blue`](docs/catalog/vehicles.md#akzs75_blue), [`akzs75_khaki`](docs/catalog/vehicles.md#akzs75_khaki)
- APA-5D ground power unit (Ural): [`apa5d_green`](docs/catalog/vehicles.md#apa5d_green), [`apa5d_khaki`](docs/catalog/vehicles.md#apa5d_khaki)
- APA-80 ground power unit (ZIL-131): [`apa80_khaki`](docs/catalog/vehicles.md#apa80_khaki), [`apa80_yellow`](docs/catalog/vehicles.md#apa80_yellow)
- AS-157 aircraft service truck (ZIL-130): [`as157_green`](docs/catalog/vehicles.md#as157_green), [`as157_yellow`](docs/catalog/vehicles.md#as157_yellow)
- Catering lift (ZIL-130): [`autolift_blue_down`](docs/catalog/vehicles.md#autolift_blue_down), [`autolift_blue_up`](docs/catalog/vehicles.md#autolift_blue_up), [`autolift_yellow_down`](docs/catalog/vehicles.md#autolift_yellow_down), [`autolift_yellow_up`](docs/catalog/vehicles.md#autolift_yellow_up)
- UMP-350 heater (ZIL-131): [`ump350_hoses_khaki`](docs/catalog/vehicles.md#ump350_hoses_khaki), [`ump350_hoses_yellow`](docs/catalog/vehicles.md#ump350_hoses_yellow), [`ump350_khaki`](docs/catalog/vehicles.md#ump350_khaki), [`ump350_yellow`](docs/catalog/vehicles.md#ump350_yellow)
- UPG-300 hydraulic unit (ZIL-131): [`upg300_khaki`](docs/catalog/vehicles.md#upg300_khaki), [`upg300_yellow`](docs/catalog/vehicles.md#upg300_yellow)
- VZ-20-350 compressed air truck (ZIL-131): [`vz20_khaki`](docs/catalog/vehicles.md#vz20_khaki)

**Runway cleaning, de-icing, follow-me, winches**

- DE-226 snow blower (Ural): [`de226_orange`](docs/catalog/vehicles.md#de226_orange), [`de226_yellow`](docs/catalog/vehicles.md#de226_yellow)
- Glider winch (ZIL-131): [`glider_winch_blue`](docs/catalog/vehicles.md#glider_winch_blue), [`glider_winch_yellow`](docs/catalog/vehicles.md#glider_winch_yellow)
- PM-130B street washer (ZIL-130): [`pm130_blue`](docs/catalog/vehicles.md#pm130_blue), [`pm130_yellow`](docs/catalog/vehicles.md#pm130_yellow)
- Thermal runway de-icer (KrAZ): [`thermal_truck_khaki`](docs/catalog/vehicles.md#thermal_truck_khaki), [`thermal_truck_orange`](docs/catalog/vehicles.md#thermal_truck_orange)
- TMS-65 thermal decontamination truck (Ural): [`tms65_khaki`](docs/catalog/vehicles.md#tms65_khaki)
- UAZ-452: [`uaz452_follow_me`](docs/catalog/vehicles.md#uaz452_follow_me)
- Jet blower (KrAZ): [`wind_machine_khaki`](docs/catalog/vehicles.md#wind_machine_khaki), [`wind_machine_yellow`](docs/catalog/vehicles.md#wind_machine_yellow)

**Buses**

- LAZ-695 bus: [`laz695_blue`](docs/catalog/vehicles.md#laz695_blue), [`laz695_red`](docs/catalog/vehicles.md#laz695_red), [`laz695_yellow`](docs/catalog/vehicles.md#laz695_yellow)
- LAZ-42021 bus: [`laz42021_orange`](docs/catalog/vehicles.md#laz42021_orange), [`laz42021_white`](docs/catalog/vehicles.md#laz42021_white)
- LiAZ-677 bus: [`liaz677_apron`](docs/catalog/vehicles.md#liaz677_apron), [`liaz677_red`](docs/catalog/vehicles.md#liaz677_red), [`liaz677_yellow`](docs/catalog/vehicles.md#liaz677_yellow)
- PAZ-3205 bus: [`paz3205_blue`](docs/catalog/vehicles.md#paz3205_blue), [`paz3205_green`](docs/catalog/vehicles.md#paz3205_green)

**Cars and light off-road**

- GAZ-67: [`gaz67_tent_sand`](docs/catalog/vehicles.md#gaz67_tent_sand)
- GAZ-69: [`gaz69_tent_green`](docs/catalog/vehicles.md#gaz69_tent_green), [`gaz69_tent_khaki`](docs/catalog/vehicles.md#gaz69_tent_khaki), [`gaz69_tent_white`](docs/catalog/vehicles.md#gaz69_tent_white)
- Moskvich: [`moskvich_beige`](docs/catalog/vehicles.md#moskvich_beige), [`moskvich_cherry`](docs/catalog/vehicles.md#moskvich_cherry), [`moskvich_green`](docs/catalog/vehicles.md#moskvich_green)
- ZAZ Tavria: [`tavria_blue`](docs/catalog/vehicles.md#tavria_blue), [`tavria_red`](docs/catalog/vehicles.md#tavria_red), [`tavria_white`](docs/catalog/vehicles.md#tavria_white)
- UAZ-452: [`uaz452_blue`](docs/catalog/vehicles.md#uaz452_blue), [`uaz452_green`](docs/catalog/vehicles.md#uaz452_green)
- UAZ-469: [`uaz469_green`](docs/catalog/vehicles.md#uaz469_green), [`uaz469_grey`](docs/catalog/vehicles.md#uaz469_grey)
- VAZ-2101: [`vaz2101_blue`](docs/catalog/vehicles.md#vaz2101_blue), [`vaz2101_red`](docs/catalog/vehicles.md#vaz2101_red), [`vaz2101_white`](docs/catalog/vehicles.md#vaz2101_white)
- GAZ Volga: [`volga_black`](docs/catalog/vehicles.md#volga_black), [`volga_grey`](docs/catalog/vehicles.md#volga_grey), [`volga_white`](docs/catalog/vehicles.md#volga_white)
- ZAZ-968: [`zaz968_beige`](docs/catalog/vehicles.md#zaz968_beige), [`zaz968_blue`](docs/catalog/vehicles.md#zaz968_blue), [`zaz968_orange`](docs/catalog/vehicles.md#zaz968_orange)

**Fire engines**

- AA-8/60 airport fire engine (KamAZ): [`aa8_red`](docs/catalog/vehicles.md#aa8_red)
- AA-60 airport fire engine (MAZ-7310): [`aa60_red`](docs/catalog/vehicles.md#aa60_red)
- AC-40 fire engine (ZIL-131): [`ac40_khaki`](docs/catalog/vehicles.md#ac40_khaki), [`ac40_red`](docs/catalog/vehicles.md#ac40_red)
- AC-40 fire engine (Ural): [`ac40_ural_khaki`](docs/catalog/vehicles.md#ac40_ural_khaki), [`ac40_ural_red`](docs/catalog/vehicles.md#ac40_ural_red)

**Fuel and oil tankers**

- ATMZ-5 fuel and oil bowser (Ural): [`atmz5_khaki`](docs/catalog/vehicles.md#atmz5_khaki), [`atmz5_orange`](docs/catalog/vehicles.md#atmz5_orange)
- ATZ fuel bowser: [`atz_civil`](docs/catalog/vehicles.md#atz_civil), [`atz_khaki`](docs/catalog/vehicles.md#atz_khaki)
- MZ-66 oil bowser (GAZ-66): [`mz66_khaki`](docs/catalog/vehicles.md#mz66_khaki), [`mz66_orange`](docs/catalog/vehicles.md#mz66_orange)
- TZ-5-375 fuel bowser (Ural): [`tz5_khaki`](docs/catalog/vehicles.md#tz5_khaki), [`tz5_yellow`](docs/catalog/vehicles.md#tz5_yellow)
- TZ-22 fuel bowser (KrAZ): [`tz22_khaki`](docs/catalog/vehicles.md#tz22_khaki), [`tz22_yellow`](docs/catalog/vehicles.md#tz22_yellow)
- TZ-60 fuel bowser (MAZ-537): [`tz60_khaki`](docs/catalog/vehicles.md#tz60_khaki), [`tz60_orange`](docs/catalog/vehicles.md#tz60_orange)

**Passenger stairs, apron buses, ambulift**

- Ambulift: [`ambulift_loading`](docs/catalog/vehicles.md#ambulift_loading), [`ambulift_raised`](docs/catalog/vehicles.md#ambulift_raised), [`ambulift_travel`](docs/catalog/vehicles.md#ambulift_travel)
- APPA-4 apron bus (ZIL-130 semitrailer): [`appa4_white`](docs/catalog/vehicles.md#appa4_white), [`appa4_yellow`](docs/catalog/vehicles.md#appa4_yellow)
- SPT-114 passenger stairs: [`spt114_blue_45`](docs/catalog/vehicles.md#spt114_blue_45), [`spt114_blue_54`](docs/catalog/vehicles.md#spt114_blue_54), [`spt114_white_45`](docs/catalog/vehicles.md#spt114_white_45), [`spt114_white_54`](docs/catalog/vehicles.md#spt114_white_54)
- SPT-154 passenger stairs: [`spt154_blue_26`](docs/catalog/vehicles.md#spt154_blue_26), [`spt154_blue_33`](docs/catalog/vehicles.md#spt154_blue_33), [`spt154_white_26`](docs/catalog/vehicles.md#spt154_white_26), [`spt154_white_33`](docs/catalog/vehicles.md#spt154_white_33)
- UAZ-452: [`uaz452_airstair`](docs/catalog/vehicles.md#uaz452_airstair)

**Radars, radio stations, flight control**

- APM-90 landing searchlight (ZIL-130): [`apm90_khaki`](docs/catalog/vehicles.md#apm90_khaki), [`apm90_khaki_lit`](docs/catalog/vehicles.md#apm90_khaki_lit), [`apm90_orange`](docs/catalog/vehicles.md#apm90_orange), [`apm90_orange_lit`](docs/catalog/vehicles.md#apm90_orange_lit)
- P-15 radar (ZIL-157): [`p15_khaki`](docs/catalog/vehicles.md#p15_khaki), [`p15_rot_khaki`](docs/catalog/vehicles.md#p15_rot_khaki), [`p15_travel_khaki`](docs/catalog/vehicles.md#p15_travel_khaki)
- P-18 radar: [`p18_antenna_green`](docs/catalog/vehicles.md#p18_antenna_green), [`p18_antenna_khaki`](docs/catalog/vehicles.md#p18_antenna_khaki), [`p18_antenna_rot_green`](docs/catalog/vehicles.md#p18_antenna_rot_green), [`p18_antenna_rot_khaki`](docs/catalog/vehicles.md#p18_antenna_rot_khaki), [`p18_van_green`](docs/catalog/vehicles.md#p18_van_green), [`p18_van_khaki`](docs/catalog/vehicles.md#p18_van_khaki)
- P-19 radar (ZIL-131): [`p19_green`](docs/catalog/vehicles.md#p19_green), [`p19_khaki`](docs/catalog/vehicles.md#p19_khaki), [`p19_rot_green`](docs/catalog/vehicles.md#p19_rot_green), [`p19_rot_khaki`](docs/catalog/vehicles.md#p19_rot_khaki)
- P-37 radar: [`p37_green`](docs/catalog/vehicles.md#p37_green), [`p37_khaki`](docs/catalog/vehicles.md#p37_khaki), [`p37_rot_green`](docs/catalog/vehicles.md#p37_rot_green), [`p37_rot_khaki`](docs/catalog/vehicles.md#p37_rot_khaki)
- PRV-13 height finder: [`prv13_green`](docs/catalog/vehicles.md#prv13_green), [`prv13_khaki`](docs/catalog/vehicles.md#prv13_khaki), [`prv13_nod_green`](docs/catalog/vehicles.md#prv13_nod_green), [`prv13_nod_khaki`](docs/catalog/vehicles.md#prv13_nod_khaki)
- R-140 radio station (ZIL-131): [`r140_green`](docs/catalog/vehicles.md#r140_green), [`r140_khaki`](docs/catalog/vehicles.md#r140_khaki)
- R-409 radio relay (ZIL-131): [`r409_deployed_green`](docs/catalog/vehicles.md#r409_deployed_green), [`r409_deployed_khaki`](docs/catalog/vehicles.md#r409_deployed_khaki), [`r409_green`](docs/catalog/vehicles.md#r409_green), [`r409_khaki`](docs/catalog/vehicles.md#r409_khaki)
- RSP-6M2 landing radar: [`rsp6_camo`](docs/catalog/vehicles.md#rsp6_camo), [`rsp6_checker`](docs/catalog/vehicles.md#rsp6_checker), [`rsp6_khaki`](docs/catalog/vehicles.md#rsp6_khaki), [`rsp6_rot_camo`](docs/catalog/vehicles.md#rsp6_rot_camo), [`rsp6_rot_checker`](docs/catalog/vehicles.md#rsp6_rot_checker), [`rsp6_rot_khaki`](docs/catalog/vehicles.md#rsp6_rot_khaki)
- RSP-6M2 communications van: [`rsp6_comms_camo`](docs/catalog/vehicles.md#rsp6_comms_camo), [`rsp6_comms_checker`](docs/catalog/vehicles.md#rsp6_comms_checker), [`rsp6_comms_khaki`](docs/catalog/vehicles.md#rsp6_comms_khaki)
- RSP-10 landing radar (ZIL-131): [`rsp10_green`](docs/catalog/vehicles.md#rsp10_green), [`rsp10_khaki`](docs/catalog/vehicles.md#rsp10_khaki)
- SKP-11 start control post: [`skp11_checker`](docs/catalog/vehicles.md#skp11_checker), [`skp11_stripes`](docs/catalog/vehicles.md#skp11_stripes)
- SNR-125 antenna post: [`snr125_green`](docs/catalog/vehicles.md#snr125_green), [`snr125_khaki`](docs/catalog/vehicles.md#snr125_khaki)
- Ural mobile command post: [`ural_command_post_deployed_green`](docs/catalog/vehicles.md#ural_command_post_deployed_green), [`ural_command_post_deployed_khaki`](docs/catalog/vehicles.md#ural_command_post_deployed_khaki), [`ural_command_post_green`](docs/catalog/vehicles.md#ural_command_post_green), [`ural_command_post_khaki`](docs/catalog/vehicles.md#ural_command_post_khaki)

**Trucks, vans, tractors, forklifts**

- DT-75 tractor: [`dt75_red`](docs/catalog/vehicles.md#dt75_red), [`dt75_yellow`](docs/catalog/vehicles.md#dt75_yellow)
- Lviv 5 t forklift: [`forklift_lviv_blue`](docs/catalog/vehicles.md#forklift_lviv_blue), [`forklift_lviv_orange`](docs/catalog/vehicles.md#forklift_lviv_orange), [`forklift_lviv_yellow`](docs/catalog/vehicles.md#forklift_lviv_yellow)
- GAZ-51: [`gaz51_khaki`](docs/catalog/vehicles.md#gaz51_khaki)
- GAZ-53: [`gaz53_blue`](docs/catalog/vehicles.md#gaz53_blue), [`gaz53_khaki`](docs/catalog/vehicles.md#gaz53_khaki)
- GAZ-63: [`gaz63_kung_khaki`](docs/catalog/vehicles.md#gaz63_kung_khaki)
- GAZ-66: [`gaz66_kung_grey`](docs/catalog/vehicles.md#gaz66_kung_grey), [`gaz66_kung_khaki`](docs/catalog/vehicles.md#gaz66_kung_khaki), [`gaz66_tent_khaki`](docs/catalog/vehicles.md#gaz66_tent_khaki), [`gaz66_truck_khaki`](docs/catalog/vehicles.md#gaz66_truck_khaki), [`gaz66_truck_orange`](docs/catalog/vehicles.md#gaz66_truck_orange)
- KamAZ-5320: [`kamaz5320_tent_khaki`](docs/catalog/vehicles.md#kamaz5320_tent_khaki), [`kamaz5320_tent_orange`](docs/catalog/vehicles.md#kamaz5320_tent_orange)
- Van body off its chassis: [`kung_box_khaki`](docs/catalog/vehicles.md#kung_box_khaki)
- Van body on the ground: [`kung_ground_grey`](docs/catalog/vehicles.md#kung_ground_grey), [`kung_ground_khaki`](docs/catalog/vehicles.md#kung_ground_khaki)
- Van truck (ZIL-130): [`kung_truck_grey`](docs/catalog/vehicles.md#kung_truck_grey), [`kung_truck_khaki`](docs/catalog/vehicles.md#kung_truck_khaki)
- MTZ-80 tractor: [`mtz80_blue`](docs/catalog/vehicles.md#mtz80_blue), [`mtz80_red`](docs/catalog/vehicles.md#mtz80_red)
- T-16M tractor: [`t16_blue`](docs/catalog/vehicles.md#t16_blue), [`t16_red`](docs/catalog/vehicles.md#t16_red)
- Ural van truck: [`ural_kung_green`](docs/catalog/vehicles.md#ural_kung_green), [`ural_kung_khaki`](docs/catalog/vehicles.md#ural_kung_khaki)
- ZIL-130 with semitrailer: [`zil130_semitrailer_blue`](docs/catalog/vehicles.md#zil130_semitrailer_blue)
- ZIL-131 van truck: [`zil131_kung_green`](docs/catalog/vehicles.md#zil131_kung_green), [`zil131_kung_khaki`](docs/catalog/vehicles.md#zil131_kung_khaki)
- ZIL-157: [`zil157_blue`](docs/catalog/vehicles.md#zil157_blue), [`zil157_khaki`](docs/catalog/vehicles.md#zil157_khaki), [`zil157_tent_khaki`](docs/catalog/vehicles.md#zil157_tent_khaki)
- ZIS-5: [`zis5_khaki`](docs/catalog/vehicles.md#zis5_khaki)

**Aircraft and baggage tugs**

- BelAZ-7421 aircraft tug: [`belaz7421_yellow`](docs/catalog/vehicles.md#belaz7421_yellow)
- Balkancar EP-006 electric cart: [`ep006_orange`](docs/catalog/vehicles.md#ep006_orange), [`ep006_orange_loaded`](docs/catalog/vehicles.md#ep006_orange_loaded), [`ep006_yellow`](docs/catalog/vehicles.md#ep006_yellow), [`ep006_yellow_loaded`](docs/catalog/vehicles.md#ep006_yellow_loaded)
- KrAZ ballast tug: [`kraz_tug_khaki`](docs/catalog/vehicles.md#kraz_tug_khaki), [`kraz_tug_yellow`](docs/catalog/vehicles.md#kraz_tug_yellow)
- MAZ-537 tractor: [`maz537_green`](docs/catalog/vehicles.md#maz537_green), [`maz537_khaki`](docs/catalog/vehicles.md#maz537_khaki)
- ZIL-130 tug: [`zil130_tug_blue`](docs/catalog/vehicles.md#zil130_tug_blue), [`zil130_tug_yellow`](docs/catalog/vehicles.md#zil130_tug_yellow)

**Derelict vehicles**

- Derelict GAZ-51: [`wreck_gaz51_cab_green`](docs/catalog/vehicles.md#wreck_gaz51_cab_green)
- Derelict GAZ-69: [`wreck_gaz69_rust`](docs/catalog/vehicles.md#wreck_gaz69_rust)
- Derelict LAZ-695: [`wreck_laz695_red`](docs/catalog/vehicles.md#wreck_laz695_red)
- Derelict LuAZ-967: [`wreck_luaz967_khaki`](docs/catalog/vehicles.md#wreck_luaz967_khaki)
- Derelict RAF-2203: [`wreck_raf2203_white`](docs/catalog/vehicles.md#wreck_raf2203_white)
- Derelict ZAZ-968: [`wreck_zaz968_blue`](docs/catalog/vehicles.md#wreck_zaz968_blue)
- Derelict ZIL-157: [`wreck_zil157_khaki`](docs/catalog/vehicles.md#wreck_zil157_khaki)

</details>

<details><summary><b>Apron equipment and markings</b> (32)</summary>

[`an2_stand_barrier`](docs/catalog/apron.md#an2_stand_barrier), [`barrier_post`](docs/catalog/apron.md#barrier_post), [`barrier_post_leaning`](docs/catalog/apron.md#barrier_post_leaning), [`barrier_posts_stacked`](docs/catalog/apron.md#barrier_posts_stacked), [`blast_deflector_concrete_12m`](docs/catalog/apron.md#blast_deflector_concrete_12m), [`blast_deflector_concrete_6m`](docs/catalog/apron.md#blast_deflector_concrete_6m), [`blast_deflector_lattice_12m`](docs/catalog/apron.md#blast_deflector_lattice_12m), [`blast_deflector_lattice_6m`](docs/catalog/apron.md#blast_deflector_lattice_6m), [`runup_pad_fighter`](docs/catalog/apron.md#runup_pad_fighter), [`marker_pole_striped`](docs/catalog/apron.md#marker_pole_striped), [`stand_block_01`](docs/catalog/apron.md#stand_block_01), [`stand_block_02`](docs/catalog/apron.md#stand_block_02), [`stand_block_03`](docs/catalog/apron.md#stand_block_03), [`stand_block_04`](docs/catalog/apron.md#stand_block_04), [`stand_block_05`](docs/catalog/apron.md#stand_block_05), [`stand_block_06`](docs/catalog/apron.md#stand_block_06), [`stand_block_07`](docs/catalog/apron.md#stand_block_07), [`stand_block_08`](docs/catalog/apron.md#stand_block_08), [`stand_block_09`](docs/catalog/apron.md#stand_block_09), [`stand_block_10`](docs/catalog/apron.md#stand_block_10), [`stand_block_11`](docs/catalog/apron.md#stand_block_11), [`stand_block_12`](docs/catalog/apron.md#stand_block_12), [`stand_block_blank`](docs/catalog/apron.md#stand_block_blank), [`tiedown_mat`](docs/catalog/apron.md#tiedown_mat), [`fuel_pump_red`](docs/catalog/apron.md#fuel_pump_red), [`fuel_pump_old`](docs/catalog/apron.md#fuel_pump_old), [`fuel_hydrant_closed`](docs/catalog/apron.md#fuel_hydrant_closed), [`fuel_hydrant_open`](docs/catalog/apron.md#fuel_hydrant_open), [`fuel_hose_straight_6m`](docs/catalog/apron.md#fuel_hose_straight_6m), [`fuel_hose_curve_90`](docs/catalog/apron.md#fuel_hose_curve_90), [`fuel_hose_nozzle`](docs/catalog/apron.md#fuel_hose_nozzle), [`fuel_hose_coil`](docs/catalog/apron.md#fuel_hose_coil)

</details>

<details><summary><b>Buildings</b> (33)</summary>

[`checkpoint_kpp`](docs/catalog/buildings.md#checkpoint_kpp), [`cabin_siding`](docs/catalog/buildings.md#cabin_siding), [`container_20ft_checker`](docs/catalog/buildings.md#container_20ft_checker), [`container_20ft_flag_stripe`](docs/catalog/buildings.md#container_20ft_flag_stripe), [`guard_tower_steel`](docs/catalog/buildings.md#guard_tower_steel), [`guard_tower_wood`](docs/catalog/buildings.md#guard_tower_wood), [`hangar_polygonal_roof_20x30m`](docs/catalog/buildings.md#hangar_polygonal_roof_20x30m), [`tech_hangar_closed`](docs/catalog/buildings.md#tech_hangar_closed), [`tech_hangar_open`](docs/catalog/buildings.md#tech_hangar_open), [`tech_hangar_abandoned`](docs/catalog/buildings.md#tech_hangar_abandoned), [`hut_plank`](docs/catalog/buildings.md#hut_plank), [`stand_shed_01`](docs/catalog/buildings.md#stand_shed_01), [`stand_shed_02`](docs/catalog/buildings.md#stand_shed_02), [`stand_shed_03`](docs/catalog/buildings.md#stand_shed_03), [`stand_shed_04`](docs/catalog/buildings.md#stand_shed_04), [`stand_shed_05`](docs/catalog/buildings.md#stand_shed_05), [`stand_shed_06`](docs/catalog/buildings.md#stand_shed_06), [`stand_shed_07`](docs/catalog/buildings.md#stand_shed_07), [`stand_shed_08`](docs/catalog/buildings.md#stand_shed_08), [`stand_shed_09`](docs/catalog/buildings.md#stand_shed_09), [`stand_shed_10`](docs/catalog/buildings.md#stand_shed_10), [`stand_shed_11`](docs/catalog/buildings.md#stand_shed_11), [`stand_shed_12`](docs/catalog/buildings.md#stand_shed_12), [`stand_shed_blank`](docs/catalog/buildings.md#stand_shed_blank), [`water_tower_rozhnovsky_15m3`](docs/catalog/buildings.md#water_tower_rozhnovsky_15m3), [`water_tower_rozhnovsky_25m3`](docs/catalog/buildings.md#water_tower_rozhnovsky_25m3), [`woodshed_open`](docs/catalog/buildings.md#woodshed_open), [`bus_stop_blue`](docs/catalog/buildings.md#bus_stop_blue), [`bus_stop_white`](docs/catalog/buildings.md#bus_stop_white), [`phone_booth`](docs/catalog/buildings.md#phone_booth), [`phone_booth_pair`](docs/catalog/buildings.md#phone_booth_pair), [`command_post_mound`](docs/catalog/buildings.md#command_post_mound), [`command_post_mound_b`](docs/catalog/buildings.md#command_post_mound_b)

</details>

<details><summary><b>Earthworks and shelters</b> (12)</summary>

[`aircraft_shelter_au11_closed`](docs/catalog/earthworks.md#aircraft_shelter_au11_closed), [`aircraft_shelter_au11_no_gates`](docs/catalog/earthworks.md#aircraft_shelter_au11_no_gates), [`aircraft_shelter_au11_open`](docs/catalog/earthworks.md#aircraft_shelter_au11_open), [`aircraft_shelter_au13_closed`](docs/catalog/earthworks.md#aircraft_shelter_au13_closed), [`aircraft_shelter_au13_no_gates`](docs/catalog/earthworks.md#aircraft_shelter_au13_no_gates), [`aircraft_shelter_au13_open`](docs/catalog/earthworks.md#aircraft_shelter_au13_open), [`earth_bank_straight_20m`](docs/catalog/earthworks.md#earth_bank_straight_20m), [`revetment_u_18x20m`](docs/catalog/earthworks.md#revetment_u_18x20m), [`revetment_u_30x32m`](docs/catalog/earthworks.md#revetment_u_30x32m), [`sam_revetment_ring`](docs/catalog/earthworks.md#sam_revetment_ring), [`gun_range_bank`](docs/catalog/earthworks.md#gun_range_bank), [`gun_range_stand`](docs/catalog/earthworks.md#gun_range_stand)

</details>

<details><summary><b>Fences, gates and barriers</b> (20)</summary>

[`barrier_arm_down`](docs/catalog/fences.md#barrier_arm_down), [`barrier_arm_up`](docs/catalog/fences.md#barrier_arm_up), [`barbed_wire_concrete_posts`](docs/catalog/fences.md#barbed_wire_concrete_posts), [`chainlink_barbed_wire`](docs/catalog/fences.md#chainlink_barbed_wire), [`chainlink_concrete_posts`](docs/catalog/fences.md#chainlink_concrete_posts), [`chainlink_red_white`](docs/catalog/fences.md#chainlink_red_white), [`chainlink_red_white_12m`](docs/catalog/fences.md#chainlink_red_white_12m), [`chainlink_red_white_3m`](docs/catalog/fences.md#chainlink_red_white_3m), [`chainlink_yellow`](docs/catalog/fences.md#chainlink_yellow), [`chainlink_yellow_12m`](docs/catalog/fences.md#chainlink_yellow_12m), [`chainlink_yellow_3m`](docs/catalog/fences.md#chainlink_yellow_3m), [`chainlink_yellow_post`](docs/catalog/fences.md#chainlink_yellow_post), [`concrete_panel_po2_white`](docs/catalog/fences.md#concrete_panel_po2_white), [`concrete_panel_po2_yellow`](docs/catalog/fences.md#concrete_panel_po2_yellow), [`framed_mesh_stone_posts`](docs/catalog/fences.md#framed_mesh_stone_posts), [`framed_mesh_stone_posts_post`](docs/catalog/fences.md#framed_mesh_stone_posts_post), [`framed_mesh_stone_posts_segment`](docs/catalog/fences.md#framed_mesh_stone_posts_segment), [`gate_steel_6m_closed`](docs/catalog/fences.md#gate_steel_6m_closed), [`gate_steel_6m_open`](docs/catalog/fences.md#gate_steel_6m_open), [`pipe_fence_3m`](docs/catalog/fences.md#pipe_fence_3m)

</details>

<details><summary><b>Fire safety</b> (10)</summary>

[`fire_board`](docs/catalog/fire_safety.md#fire_board), [`fire_equipment_box`](docs/catalog/fire_safety.md#fire_equipment_box), [`sand_bin`](docs/catalog/fire_safety.md#sand_bin), [`sand_bin_on_skids`](docs/catalog/fire_safety.md#sand_bin_on_skids), [`sand_bin_open`](docs/catalog/fire_safety.md#sand_bin_open), [`sand_box`](docs/catalog/fire_safety.md#sand_box), [`sand_box_framed`](docs/catalog/fire_safety.md#sand_box_framed), [`sand_box_framed_extinguisher`](docs/catalog/fire_safety.md#sand_box_framed_extinguisher), [`fire_pond_12x18m`](docs/catalog/fire_safety.md#fire_pond_12x18m), [`fire_pond_12x18m_overgrown`](docs/catalog/fire_safety.md#fire_pond_12x18m_overgrown)

</details>

<details><summary><b>Aeroclub flying start</b> (26)</summary>

[`boundary_flag_red`](docs/catalog/flying_start.md#boundary_flag_red), [`boundary_flag_white`](docs/catalog/flying_start.md#boundary_flag_white), [`landing_t_red`](docs/catalog/flying_start.md#landing_t_red), [`landing_t_white`](docs/catalog/flying_start.md#landing_t_white), [`table_under_canopy`](docs/catalog/flying_start.md#table_under_canopy), [`table_with_benches`](docs/catalog/flying_start.md#table_with_benches), [`wind_flag_red`](docs/catalog/flying_start.md#wind_flag_red), [`wind_flag_white`](docs/catalog/flying_start.md#wind_flag_white), [`sign_day_landmark`](docs/catalog/flying_start.md#sign_day_landmark), [`sign_hazard_prism`](docs/catalog/flying_start.md#sign_hazard_prism), [`sign_runway_centre`](docs/catalog/flying_start.md#sign_runway_centre), [`sign_strip_axis_triangle`](docs/catalog/flying_start.md#sign_strip_axis_triangle), [`sign_strip_edge_board`](docs/catalog/flying_start.md#sign_strip_edge_board), [`sign_strip_edge_prism`](docs/catalog/flying_start.md#sign_strip_edge_prism), [`sign_threshold_prism`](docs/catalog/flying_start.md#sign_threshold_prism), [`sign_touchdown_prism`](docs/catalog/flying_start.md#sign_touchdown_prism), [`windsock_pole_5m`](docs/catalog/flying_start.md#windsock_pole_5m), [`sign_day_landmark_old`](docs/catalog/flying_start.md#sign_day_landmark_old), [`sign_hazard_prism_old`](docs/catalog/flying_start.md#sign_hazard_prism_old), [`sign_runway_centre_old`](docs/catalog/flying_start.md#sign_runway_centre_old), [`sign_strip_edge_board_old`](docs/catalog/flying_start.md#sign_strip_edge_board_old), [`sign_strip_edge_prism_old`](docs/catalog/flying_start.md#sign_strip_edge_prism_old), [`sign_threshold_prism_old`](docs/catalog/flying_start.md#sign_threshold_prism_old), [`sign_touchdown_prism_old`](docs/catalog/flying_start.md#sign_touchdown_prism_old), [`boundary_flag_large_red`](docs/catalog/flying_start.md#boundary_flag_large_red), [`boundary_flag_large_white`](docs/catalog/flying_start.md#boundary_flag_large_white)

</details>

<details><summary><b>Fuel storage</b> (8)</summary>

[`bund_14x12m`](docs/catalog/fuel_storage.md#bund_14x12m), [`bund_18x18m`](docs/catalog/fuel_storage.md#bund_18x18m), [`tank_horizontal_25m3`](docs/catalog/fuel_storage.md#tank_horizontal_25m3), [`tank_horizontal_50m3`](docs/catalog/fuel_storage.md#tank_horizontal_50m3), [`tank_vertical_200m3`](docs/catalog/fuel_storage.md#tank_vertical_200m3), [`bund_ramp`](docs/catalog/fuel_storage.md#bund_ramp), [`tanks_buried_3x50m3`](docs/catalog/fuel_storage.md#tanks_buried_3x50m3), [`tank_buried_50m3`](docs/catalog/fuel_storage.md#tank_buried_50m3)

</details>

<details><summary><b>Ground equipment</b> (56)</summary>

**Agricultural aviation**

[`big_bag`](docs/catalog/ground_equipment.md#big_bag), [`big_bags_6`](docs/catalog/ground_equipment.md#big_bags_6), [`chemical_drum`](docs/catalog/ground_equipment.md#chemical_drum), [`chemical_drums_12`](docs/catalog/ground_equipment.md#chemical_drums_12), [`fertilizer_loader_blue`](docs/catalog/ground_equipment.md#fertilizer_loader_blue), [`fertilizer_loader_red`](docs/catalog/ground_equipment.md#fertilizer_loader_red), [`fertilizer_pile`](docs/catalog/ground_equipment.md#fertilizer_pile)

**Emergency arresting nets**

[`arresting_net_lowered`](docs/catalog/ground_equipment.md#arresting_net_lowered), [`arresting_net_raised`](docs/catalog/ground_equipment.md#arresting_net_raised)

**Baggage and pallets**

[`baggage_trolley_empty`](docs/catalog/ground_equipment.md#baggage_trolley_empty), [`baggage_trolley_loaded`](docs/catalog/ground_equipment.md#baggage_trolley_loaded), [`baggage_trolley_loaded_2`](docs/catalog/ground_equipment.md#baggage_trolley_loaded_2), [`pallet_stack`](docs/catalog/ground_equipment.md#pallet_stack), [`pallet_wood`](docs/catalog/ground_equipment.md#pallet_wood)

**Drums, bins and waste**

[`drum_rusty`](docs/catalog/ground_equipment.md#drum_rusty), [`drum_rusty_lying`](docs/catalog/ground_equipment.md#drum_rusty_lying), [`drums_rusty_5`](docs/catalog/ground_equipment.md#drums_rusty_5), [`steel_drum_lying`](docs/catalog/ground_equipment.md#steel_drum_lying), [`waste_container_green`](docs/catalog/ground_equipment.md#waste_container_green), [`waste_container_rusty`](docs/catalog/ground_equipment.md#waste_container_rusty), [`waste_yard`](docs/catalog/ground_equipment.md#waste_yard)

**Ladders, stairs and platforms**

[`an2_service_stairs`](docs/catalog/ground_equipment.md#an2_service_stairs), [`cockpit_ladder_mig29`](docs/catalog/ground_equipment.md#cockpit_ladder_mig29), [`cockpit_ladder_su24`](docs/catalog/ground_equipment.md#cockpit_ladder_su24), [`rolling_ladder_red`](docs/catalog/ground_equipment.md#rolling_ladder_red), [`scissor_lift_lowered`](docs/catalog/ground_equipment.md#scissor_lift_lowered), [`scissor_lift_raised`](docs/catalog/ground_equipment.md#scissor_lift_raised), [`service_platform_orange`](docs/catalog/ground_equipment.md#service_platform_orange), [`service_stairs_yellow`](docs/catalog/ground_equipment.md#service_stairs_yellow), [`step_box_yellow`](docs/catalog/ground_equipment.md#step_box_yellow), [`tall_ladder_3m5`](docs/catalog/ground_equipment.md#tall_ladder_3m5), [`tall_ladder_4m5`](docs/catalog/ground_equipment.md#tall_ladder_4m5), [`trestle_ladder_red`](docs/catalog/ground_equipment.md#trestle_ladder_red)

**Gases, heaters, jacks, storage**

[`engine_heater_cart`](docs/catalog/ground_equipment.md#engine_heater_cart), [`gas_charging_cart`](docs/catalog/ground_equipment.md#gas_charging_cart), [`gas_cylinder_cradle`](docs/catalog/ground_equipment.md#gas_cylinder_cradle), [`gas_cylinder_rack`](docs/catalog/ground_equipment.md#gas_cylinder_rack), [`storage_box_tarp`](docs/catalog/ground_equipment.md#storage_box_tarp), [`storage_cabinet_red`](docs/catalog/ground_equipment.md#storage_cabinet_red), [`tail_jack`](docs/catalog/ground_equipment.md#tail_jack), [`wing_jack`](docs/catalog/ground_equipment.md#wing_jack)

**Tow bars and chocks**

[`an2_towbar`](docs/catalog/ground_equipment.md#an2_towbar), [`towbar_an24_hitched_red`](docs/catalog/ground_equipment.md#towbar_an24_hitched_red), [`towbar_an24_hitched_yellow`](docs/catalog/ground_equipment.md#towbar_an24_hitched_yellow), [`towbar_an24_red`](docs/catalog/ground_equipment.md#towbar_an24_red), [`towbar_an24_yellow`](docs/catalog/ground_equipment.md#towbar_an24_yellow), [`towbar_fighter_red`](docs/catalog/ground_equipment.md#towbar_fighter_red), [`towbar_fighter_yellow`](docs/catalog/ground_equipment.md#towbar_fighter_yellow), [`towbar_tu154_hitched_red`](docs/catalog/ground_equipment.md#towbar_tu154_hitched_red), [`towbar_tu154_hitched_yellow`](docs/catalog/ground_equipment.md#towbar_tu154_hitched_yellow), [`towbar_tu154_red`](docs/catalog/ground_equipment.md#towbar_tu154_red), [`towbar_tu154_yellow`](docs/catalog/ground_equipment.md#towbar_tu154_yellow), [`wheel_chock_red`](docs/catalog/ground_equipment.md#wheel_chock_red), [`wheel_chock_striped`](docs/catalog/ground_equipment.md#wheel_chock_striped), [`wheel_chocks_pair_red`](docs/catalog/ground_equipment.md#wheel_chocks_pair_red), [`wheel_chocks_pair_striped`](docs/catalog/ground_equipment.md#wheel_chocks_pair_striped)

</details>

<details><summary><b>Masts and poles</b> (43)</summary>

[`antenna_mast_34m`](docs/catalog/masts.md#antenna_mast_34m), [`flagpole_bare_11m`](docs/catalog/masts.md#flagpole_bare_11m), [`flagpole_tsou_7m`](docs/catalog/masts.md#flagpole_tsou_7m), [`floodlight_mast_10m`](docs/catalog/masts.md#floodlight_mast_10m), [`floodlight_tower_lattice_19m`](docs/catalog/masts.md#floodlight_tower_lattice_19m), [`wooden_pole_8m`](docs/catalog/masts.md#wooden_pole_8m), [`apron_mast_22m`](docs/catalog/masts.md#apron_mast_22m), [`apron_mast_30m`](docs/catalog/masts.md#apron_mast_30m), [`wire_antenna_dipole_40m`](docs/catalog/masts.md#wire_antenna_dipole_40m), [`wire_antenna_inverted_v`](docs/catalog/masts.md#wire_antenna_inverted_v), [`approach_light_single`](docs/catalog/masts.md#approach_light_single), [`approach_light_single_lit`](docs/catalog/masts.md#approach_light_single_lit), [`approach_light_horizon_30m`](docs/catalog/masts.md#approach_light_horizon_30m), [`approach_light_horizon_30m_lit`](docs/catalog/masts.md#approach_light_horizon_30m_lit), [`approach_mast_3m`](docs/catalog/masts.md#approach_mast_3m), [`approach_mast_3m_lit`](docs/catalog/masts.md#approach_mast_3m_lit), [`approach_mast_6m`](docs/catalog/masts.md#approach_mast_6m), [`approach_mast_6m_lit`](docs/catalog/masts.md#approach_mast_6m_lit), [`approach_mast_12m`](docs/catalog/masts.md#approach_mast_12m), [`approach_mast_12m_lit`](docs/catalog/masts.md#approach_mast_12m_lit), [`runway_light_white`](docs/catalog/masts.md#runway_light_white), [`runway_light_yellow`](docs/catalog/masts.md#runway_light_yellow), [`runway_light_stepped_white`](docs/catalog/masts.md#runway_light_stepped_white), [`threshold_light_green`](docs/catalog/masts.md#threshold_light_green), [`runway_end_light_red`](docs/catalog/masts.md#runway_end_light_red), [`taxi_light_blue`](docs/catalog/masts.md#taxi_light_blue), [`projector_light_green`](docs/catalog/masts.md#projector_light_green), [`projector_light_green_lit`](docs/catalog/masts.md#projector_light_green_lit), [`projector_light_red`](docs/catalog/masts.md#projector_light_red), [`projector_light_red_lit`](docs/catalog/masts.md#projector_light_red_lit), [`projector_light_white`](docs/catalog/masts.md#projector_light_white), [`projector_light_white_lit`](docs/catalog/masts.md#projector_light_white_lit), [`flush_light_white`](docs/catalog/masts.md#flush_light_white), [`flush_light_green`](docs/catalog/masts.md#flush_light_green), [`flush_light_red`](docs/catalog/masts.md#flush_light_red), [`portable_light_white`](docs/catalog/masts.md#portable_light_white), [`portable_light_white_lit`](docs/catalog/masts.md#portable_light_white_lit), [`portable_light_green`](docs/catalog/masts.md#portable_light_green), [`portable_light_green_lit`](docs/catalog/masts.md#portable_light_green_lit), [`portable_light_red`](docs/catalog/masts.md#portable_light_red), [`portable_light_red_lit`](docs/catalog/masts.md#portable_light_red_lit), [`portable_floodlight`](docs/catalog/masts.md#portable_floodlight), [`portable_floodlight_lit`](docs/catalog/masts.md#portable_floodlight_lit)

</details>

<details><summary><b>Navigation aids</b> (21)</summary>

[`marker_beacon_mast`](docs/catalog/navaids.md#marker_beacon_mast), [`ndb_antenna_20m`](docs/catalog/navaids.md#ndb_antenna_20m), [`ndb_antenna_5m`](docs/catalog/navaids.md#ndb_antenna_5m), [`ndb_cabin`](docs/catalog/navaids.md#ndb_cabin), [`ils_localizer_sp80`](docs/catalog/navaids.md#ils_localizer_sp80), [`ils_glideslope_sp80`](docs/catalog/navaids.md#ils_glideslope_sp80), [`ils_cabin`](docs/catalog/navaids.md#ils_cabin), [`rsbn4n_khaki`](docs/catalog/navaids.md#rsbn4n_khaki), [`rsbn4n_green`](docs/catalog/navaids.md#rsbn4n_green), [`rsbn_monitor_mast_khaki`](docs/catalog/navaids.md#rsbn_monitor_mast_khaki), [`rsbn_monitor_mast_green`](docs/catalog/navaids.md#rsbn_monitor_mast_green), [`radar_orl`](docs/catalog/navaids.md#radar_orl), [`radar_orl_rot`](docs/catalog/navaids.md#radar_orl_rot), [`radar_orl_tower`](docs/catalog/navaids.md#radar_orl_tower), [`radar_orl_tower_rot`](docs/catalog/navaids.md#radar_orl_tower_rot), [`radar_drl7`](docs/catalog/navaids.md#radar_drl7), [`radar_drl7_rot`](docs/catalog/navaids.md#radar_drl7_rot), [`radar_dome_large`](docs/catalog/navaids.md#radar_dome_large), [`radar_weather`](docs/catalog/navaids.md#radar_weather), [`vdf_antenna`](docs/catalog/navaids.md#vdf_antenna), [`vdf_shelter`](docs/catalog/navaids.md#vdf_shelter)

</details>

<details><summary><b>Obstacles</b> (13)</summary>

[`fbs_12_6_6`](docs/catalog/obstacles.md#fbs_12_6_6), [`fbs_12_6_6_old`](docs/catalog/obstacles.md#fbs_12_6_6_old), [`fbs_24_4_6`](docs/catalog/obstacles.md#fbs_24_4_6), [`fbs_24_5_6`](docs/catalog/obstacles.md#fbs_24_5_6), [`fbs_24_6_6`](docs/catalog/obstacles.md#fbs_24_6_6), [`fbs_24_6_6_old`](docs/catalog/obstacles.md#fbs_24_6_6_old), [`fbs_9_6_6`](docs/catalog/obstacles.md#fbs_9_6_6), [`hedgehog_angle`](docs/catalog/obstacles.md#hedgehog_angle), [`hedgehog_rail`](docs/catalog/obstacles.md#hedgehog_rail), [`gabion_2x1x1`](docs/catalog/obstacles.md#gabion_2x1x1), [`gabion_1x1x1`](docs/catalog/obstacles.md#gabion_1x1x1), [`gabion_wall_6x1m`](docs/catalog/obstacles.md#gabion_wall_6x1m), [`gabion_wall_6x2m`](docs/catalog/obstacles.md#gabion_wall_6x2m)

</details>

<details><summary><b>Ordnance</b> (9)</summary>

[`drop_tank_cradle`](docs/catalog/ordnance.md#drop_tank_cradle), [`ofab250_on_timber`](docs/catalog/ordnance.md#ofab250_on_timber), [`ordnance_crates`](docs/catalog/ordnance.md#ordnance_crates), [`rocket_pods_ub32`](docs/catalog/ordnance.md#rocket_pods_ub32), [`trolley_fab500`](docs/catalog/ordnance.md#trolley_fab500), [`trolley_kmgu`](docs/catalog/ordnance.md#trolley_kmgu), [`trolley_ofab250`](docs/catalog/ordnance.md#trolley_ofab250), [`trolley_r27`](docs/catalog/ordnance.md#trolley_r27), [`trolley_r73_pair`](docs/catalog/ordnance.md#trolley_r73_pair)

</details>

<details><summary><b>Ammunition storage</b> (4)</summary>

[`lightning_mast_18m`](docs/catalog/ammo_storage.md#lightning_mast_18m), [`magazine_closed`](docs/catalog/ammo_storage.md#magazine_closed), [`magazine_open`](docs/catalog/ammo_storage.md#magazine_open), [`magazine_small`](docs/catalog/ammo_storage.md#magazine_small)

</details>

<details><summary><b>Power supply</b> (24)</summary>

[`transformer_kiosk`](docs/catalog/power.md#transformer_kiosk), [`switch_cabinet`](docs/catalog/power.md#switch_cabinet), [`diesel_house`](docs/catalog/power.md#diesel_house), [`pole_lv`](docs/catalog/power.md#pole_lv), [`pole_lv_strut`](docs/catalog/power.md#pole_lv_strut), [`pole_lv_lamp`](docs/catalog/power.md#pole_lv_lamp), [`pole_lv_wires_40m`](docs/catalog/power.md#pole_lv_wires_40m), [`pole_lv_strut_wires_40m`](docs/catalog/power.md#pole_lv_strut_wires_40m), [`pole_lv_lamp_wires_40m`](docs/catalog/power.md#pole_lv_lamp_wires_40m), [`pole_10kv`](docs/catalog/power.md#pole_10kv), [`pole_10kv_strut`](docs/catalog/power.md#pole_10kv_strut), [`pole_10kv_wires_60m`](docs/catalog/power.md#pole_10kv_wires_60m), [`pole_10kv_strut_wires_60m`](docs/catalog/power.md#pole_10kv_strut_wires_60m), [`cable_pit_round`](docs/catalog/power.md#cable_pit_round), [`cable_pit_double`](docs/catalog/power.md#cable_pit_double), [`cable_marker`](docs/catalog/power.md#cable_marker), [`cable_trench_6m`](docs/catalog/power.md#cable_trench_6m), [`heat_pipe_6m`](docs/catalog/power.md#heat_pipe_6m), [`heat_pipe_corner`](docs/catalog/power.md#heat_pipe_corner), [`heat_pipe_gate`](docs/catalog/power.md#heat_pipe_gate), [`heat_pipe_valve`](docs/catalog/power.md#heat_pipe_valve), [`heat_pipe_end`](docs/catalog/power.md#heat_pipe_end), [`feeder_booth_checker`](docs/catalog/power.md#feeder_booth_checker), [`feeder_booth_brick`](docs/catalog/power.md#feeder_booth_brick)

</details>

<details><summary><b>Field camp and camouflage</b> (13)</summary>

[`tent_small_green`](docs/catalog/field_camp.md#tent_small_green), [`tent_small_beige`](docs/catalog/field_camp.md#tent_small_beige), [`tent_large_green`](docs/catalog/field_camp.md#tent_large_green), [`tent_large_beige`](docs/catalog/field_camp.md#tent_large_beige), [`dining_awning`](docs/catalog/field_camp.md#dining_awning), [`kitchen_kp125`](docs/catalog/field_camp.md#kitchen_kp125), [`water_trailer`](docs/catalog/field_camp.md#water_trailer), [`generator_trailer`](docs/catalog/field_camp.md#generator_trailer), [`washstand`](docs/catalog/field_camp.md#washstand), [`firewood`](docs/catalog/field_camp.md#firewood), [`camo_net_vehicle`](docs/catalog/field_camp.md#camo_net_vehicle), [`camo_net_aircraft`](docs/catalog/field_camp.md#camo_net_aircraft), [`camo_screen_10m`](docs/catalog/field_camp.md#camo_screen_10m)

</details>

<details><summary><b>Helipad</b> (10)</summary>

[`light_green`](docs/catalog/helipad.md#light_green), [`light_yellow`](docs/catalog/helipad.md#light_yellow), [`roof_deck_h`](docs/catalog/helipad.md#roof_deck_h), [`roof_deck_hospital`](docs/catalog/helipad.md#roof_deck_hospital), [`safety_net_3m`](docs/catalog/helipad.md#safety_net_3m), [`safety_net_corner`](docs/catalog/helipad.md#safety_net_corner), [`slabs_h_new`](docs/catalog/helipad.md#slabs_h_new), [`slabs_h_old`](docs/catalog/helipad.md#slabs_h_old), [`slabs_hospital_new`](docs/catalog/helipad.md#slabs_hospital_new), [`slabs_hospital_old`](docs/catalog/helipad.md#slabs_hospital_old)

</details>

<details><summary><b>Aircraft monuments</b> (3)</summary>

[`mig21_pylon`](docs/catalog/monuments.md#mig21_pylon), [`su17_pylon`](docs/catalog/monuments.md#su17_pylon), [`l39_pylon`](docs/catalog/monuments.md#l39_pylon)

</details>

<details><summary><b>Obstacle course</b> (8)</summary>

[`course_80m`](docs/catalog/obstacle_course.md#course_80m), [`ditch_2m`](docs/catalog/obstacle_course.md#ditch_2m), [`labyrinth`](docs/catalog/obstacle_course.md#labyrinth), [`fence_with_plank`](docs/catalog/obstacle_course.md#fence_with_plank), [`broken_bridge`](docs/catalog/obstacle_course.md#broken_bridge), [`broken_stairs`](docs/catalog/obstacle_course.md#broken_stairs), [`wall_two_breaches`](docs/catalog/obstacle_course.md#wall_two_breaches), [`trench_and_foxhole`](docs/catalog/obstacle_course.md#trench_and_foxhole)

</details>

<details><summary><b>Parachute training ground</b> (6)</summary>

[`exit_platform`](docs/catalog/parachute_training.md#exit_platform), [`harness_frame_double`](docs/catalog/parachute_training.md#harness_frame_double), [`harness_rack`](docs/catalog/parachute_training.md#harness_rack), [`harness_trainer`](docs/catalog/parachute_training.md#harness_trainer), [`landing_practice_steps`](docs/catalog/parachute_training.md#landing_practice_steps), [`rotating_wheel_trainer`](docs/catalog/parachute_training.md#rotating_wheel_trainer)

</details>

<details><summary><b>Pavement</b> (11)</summary>

[`k1d_steel_planking`](docs/catalog/pavement.md#k1d_steel_planking), [`pag_slabs_new`](docs/catalog/pavement.md#pag_slabs_new), [`pag_slabs_old`](docs/catalog/pavement.md#pag_slabs_old), [`pavers_grey`](docs/catalog/pavement.md#pavers_grey), [`pavers_mixed`](docs/catalog/pavement.md#pavers_mixed), [`pavers_red`](docs/catalog/pavement.md#pavers_red), [`slab_broken_6x2m`](docs/catalog/pavement.md#slab_broken_6x2m), [`slab_rubble`](docs/catalog/pavement.md#slab_rubble), [`joint_weeds_6m`](docs/catalog/pavement.md#joint_weeds_6m), [`joint_weeds_2m`](docs/catalog/pavement.md#joint_weeds_2m), [`joint_shrub`](docs/catalog/pavement.md#joint_shrub)

</details>

<details><summary><b>Recreation and sport</b> (19)</summary>

[`barbecue`](docs/catalog/recreation.md#barbecue), [`bench_blue_long`](docs/catalog/recreation.md#bench_blue_long), [`bench_blue_short`](docs/catalog/recreation.md#bench_blue_short), [`bench_pallet_white`](docs/catalog/recreation.md#bench_pallet_white), [`bench_pallet_wood`](docs/catalog/recreation.md#bench_pallet_wood), [`corner_flag`](docs/catalog/recreation.md#corner_flag), [`football_goal`](docs/catalog/recreation.md#football_goal), [`gazebo_wooden`](docs/catalog/recreation.md#gazebo_wooden), [`litter_bin_blue`](docs/catalog/recreation.md#litter_bin_blue), [`star_shade_tent`](docs/catalog/recreation.md#star_shade_tent), [`swing_bench_canopy`](docs/catalog/recreation.md#swing_bench_canopy), [`swing_double`](docs/catalog/recreation.md#swing_double), [`trampoline`](docs/catalog/recreation.md#trampoline), [`tyre_border_5m`](docs/catalog/recreation.md#tyre_border_5m), [`tyre_border_6m`](docs/catalog/recreation.md#tyre_border_6m), [`volleyball_court_lines`](docs/catalog/recreation.md#volleyball_court_lines), [`volleyball_net`](docs/catalog/recreation.md#volleyball_net), [`bench_concrete`](docs/catalog/recreation.md#bench_concrete), [`smoking_area`](docs/catalog/recreation.md#smoking_area)

</details>

<details><summary><b>Signs and runway markers</b> (19)</summary>

[`aircraft_under_guard`](docs/catalog/signs.md#aircraft_under_guard), [`arrow_red`](docs/catalog/signs.md#arrow_red), [`no_entry`](docs/catalog/signs.md#no_entry), [`restricted_area_fence`](docs/catalog/signs.md#restricted_area_fence), [`restricted_area_ground`](docs/catalog/signs.md#restricted_area_ground), [`restricted_area_post`](docs/catalog/signs.md#restricted_area_post), [`runway_crossing_warning`](docs/catalog/signs.md#runway_crossing_warning), [`runway_edge_marker`](docs/catalog/signs.md#runway_edge_marker), [`runway_end_marker`](docs/catalog/signs.md#runway_end_marker), [`taxiway_1_aframe`](docs/catalog/signs.md#taxiway_1_aframe), [`taxiway_1_board`](docs/catalog/signs.md#taxiway_1_board), [`taxiway_2_board`](docs/catalog/signs.md#taxiway_2_board), [`taxiway_3_board`](docs/catalog/signs.md#taxiway_3_board), [`taxiway_4_board`](docs/catalog/signs.md#taxiway_4_board), [`notice_board_roofed`](docs/catalog/signs.md#notice_board_roofed), [`airfield_plan_board`](docs/catalog/signs.md#airfield_plan_board), [`aircraft_under_guard_large`](docs/catalog/signs.md#aircraft_under_guard_large), [`restricted_area_large_fence`](docs/catalog/signs.md#restricted_area_large_fence), [`restricted_area_large_post`](docs/catalog/signs.md#restricted_area_large_post)

</details>

<details><summary><b>Stand numbers 1-20</b> (80)</summary>

[`board_01`](docs/catalog/stand_numbers.md#board_01), [`board_02`](docs/catalog/stand_numbers.md#board_02), [`board_03`](docs/catalog/stand_numbers.md#board_03), [`board_04`](docs/catalog/stand_numbers.md#board_04), [`board_05`](docs/catalog/stand_numbers.md#board_05), [`board_06`](docs/catalog/stand_numbers.md#board_06), [`board_07`](docs/catalog/stand_numbers.md#board_07), [`board_08`](docs/catalog/stand_numbers.md#board_08), [`board_09`](docs/catalog/stand_numbers.md#board_09), [`board_10`](docs/catalog/stand_numbers.md#board_10), [`board_11`](docs/catalog/stand_numbers.md#board_11), [`board_12`](docs/catalog/stand_numbers.md#board_12), [`board_13`](docs/catalog/stand_numbers.md#board_13), [`board_14`](docs/catalog/stand_numbers.md#board_14), [`board_15`](docs/catalog/stand_numbers.md#board_15), [`board_16`](docs/catalog/stand_numbers.md#board_16), [`board_17`](docs/catalog/stand_numbers.md#board_17), [`board_18`](docs/catalog/stand_numbers.md#board_18), [`board_19`](docs/catalog/stand_numbers.md#board_19), [`board_20`](docs/catalog/stand_numbers.md#board_20), [`painted_01`](docs/catalog/stand_numbers.md#painted_01), [`painted_02`](docs/catalog/stand_numbers.md#painted_02), [`painted_03`](docs/catalog/stand_numbers.md#painted_03), [`painted_04`](docs/catalog/stand_numbers.md#painted_04), [`painted_05`](docs/catalog/stand_numbers.md#painted_05), [`painted_06`](docs/catalog/stand_numbers.md#painted_06), [`painted_07`](docs/catalog/stand_numbers.md#painted_07), [`painted_08`](docs/catalog/stand_numbers.md#painted_08), [`painted_09`](docs/catalog/stand_numbers.md#painted_09), [`painted_10`](docs/catalog/stand_numbers.md#painted_10), [`painted_11`](docs/catalog/stand_numbers.md#painted_11), [`painted_12`](docs/catalog/stand_numbers.md#painted_12), [`painted_13`](docs/catalog/stand_numbers.md#painted_13), [`painted_14`](docs/catalog/stand_numbers.md#painted_14), [`painted_15`](docs/catalog/stand_numbers.md#painted_15), [`painted_16`](docs/catalog/stand_numbers.md#painted_16), [`painted_17`](docs/catalog/stand_numbers.md#painted_17), [`painted_18`](docs/catalog/stand_numbers.md#painted_18), [`painted_19`](docs/catalog/stand_numbers.md#painted_19), [`painted_20`](docs/catalog/stand_numbers.md#painted_20), [`board_large_01`](docs/catalog/stand_numbers.md#board_large_01), [`board_large_02`](docs/catalog/stand_numbers.md#board_large_02), [`board_large_03`](docs/catalog/stand_numbers.md#board_large_03), [`board_large_04`](docs/catalog/stand_numbers.md#board_large_04), [`board_large_05`](docs/catalog/stand_numbers.md#board_large_05), [`board_large_06`](docs/catalog/stand_numbers.md#board_large_06), [`board_large_07`](docs/catalog/stand_numbers.md#board_large_07), [`board_large_08`](docs/catalog/stand_numbers.md#board_large_08), [`board_large_09`](docs/catalog/stand_numbers.md#board_large_09), [`board_large_10`](docs/catalog/stand_numbers.md#board_large_10), [`board_large_11`](docs/catalog/stand_numbers.md#board_large_11), [`board_large_12`](docs/catalog/stand_numbers.md#board_large_12), [`board_large_13`](docs/catalog/stand_numbers.md#board_large_13), [`board_large_14`](docs/catalog/stand_numbers.md#board_large_14), [`board_large_15`](docs/catalog/stand_numbers.md#board_large_15), [`board_large_16`](docs/catalog/stand_numbers.md#board_large_16), [`board_large_17`](docs/catalog/stand_numbers.md#board_large_17), [`board_large_18`](docs/catalog/stand_numbers.md#board_large_18), [`board_large_19`](docs/catalog/stand_numbers.md#board_large_19), [`board_large_20`](docs/catalog/stand_numbers.md#board_large_20), [`painted_large_01`](docs/catalog/stand_numbers.md#painted_large_01), [`painted_large_02`](docs/catalog/stand_numbers.md#painted_large_02), [`painted_large_03`](docs/catalog/stand_numbers.md#painted_large_03), [`painted_large_04`](docs/catalog/stand_numbers.md#painted_large_04), [`painted_large_05`](docs/catalog/stand_numbers.md#painted_large_05), [`painted_large_06`](docs/catalog/stand_numbers.md#painted_large_06), [`painted_large_07`](docs/catalog/stand_numbers.md#painted_large_07), [`painted_large_08`](docs/catalog/stand_numbers.md#painted_large_08), [`painted_large_09`](docs/catalog/stand_numbers.md#painted_large_09), [`painted_large_10`](docs/catalog/stand_numbers.md#painted_large_10), [`painted_large_11`](docs/catalog/stand_numbers.md#painted_large_11), [`painted_large_12`](docs/catalog/stand_numbers.md#painted_large_12), [`painted_large_13`](docs/catalog/stand_numbers.md#painted_large_13), [`painted_large_14`](docs/catalog/stand_numbers.md#painted_large_14), [`painted_large_15`](docs/catalog/stand_numbers.md#painted_large_15), [`painted_large_16`](docs/catalog/stand_numbers.md#painted_large_16), [`painted_large_17`](docs/catalog/stand_numbers.md#painted_large_17), [`painted_large_18`](docs/catalog/stand_numbers.md#painted_large_18), [`painted_large_19`](docs/catalog/stand_numbers.md#painted_large_19), [`painted_large_20`](docs/catalog/stand_numbers.md#painted_large_20)

</details>

<details><summary><b>Weather station</b> (12)</summary>

[`icing_stand`](docs/catalog/weather_station.md#icing_stand), [`instrument_shelter`](docs/catalog/weather_station.md#instrument_shelter), [`plot_22x19m`](docs/catalog/weather_station.md#plot_22x19m), [`plot_26x26m`](docs/catalog/weather_station.md#plot_26x26m), [`plot_fence_22x19m`](docs/catalog/weather_station.md#plot_fence_22x19m), [`plot_fence_26x26m`](docs/catalog/weather_station.md#plot_fence_26x26m), [`rain_gauge`](docs/catalog/weather_station.md#rain_gauge), [`snow_stake`](docs/catalog/weather_station.md#snow_stake), [`sunshine_recorder`](docs/catalog/weather_station.md#sunshine_recorder), [`wind_mast_12m`](docs/catalog/weather_station.md#wind_mast_12m), [`pluviograph`](docs/catalog/weather_station.md#pluviograph), [`observer_steps`](docs/catalog/weather_station.md#observer_steps)

</details>
<!-- /assets -->

## Licences and authors

Some models are changed versions of work by other authors, under CC BY 4.0, CC BY 3.0 or CC0. They are listed in [CREDITS.md](CREDITS.md); keep that file with every copy.
Everything else is covered by the GNU GPL v3. Details: [LICENSE.txt](LICENSE.txt).

## Repaints

You may repaint any asset and publish the result, free or paid. You do not need to ask first.

- Credit UA_Airfields_Library by 501NotImplemented and say what you changed.
- Assets listed in [CREDITS.md](CREDITS.md) are based on other authors' models: include that file and follow the licence given there (CC BY or CC0).
- Everything else is under the GNU GPL v3: publish your version under the same licence, with the licence text and the editable files (for example layered textures).
- Give your asset its own name and path, so that it does not replace the original in other sceneries.

## For contributors

Every asset has a Python generator or a build script in `_src`. The structure, naming rules, descriptions of the assets and the release steps are in
[docs/README.uk.md](docs/README.uk.md) (Ukrainian).
