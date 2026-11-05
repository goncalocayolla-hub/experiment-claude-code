# Mercedes-AMG F1 W17 (2026): Kimi Antonelli #12, procedural 3D replica

This folder holds a fully procedural 3D model of the car Andrea Kimi Antonelli used to win
the 2026 Formula 1 World Championship. It is generated in Python and path-traced with
Blender's Cycles renderer (`bpy`). No meshes or textures are downloaded: every surface,
paint line and decal comes from the code in this folder.

| Studio hero | On track (tracking shot, motion blur) |
|---|---|
| ![hero](renders/w17_hero.png) | ![track](renders/w17_track.png) |
| ![side](renders/w17_side.png) | ![rear](renders/w17_rear.png) |
| ![front](renders/w17_front.png) | ![detail](renders/w17_detail.png) |

![top](renders/w17_top.png)

### Interactive 360° viewer
Open **`viewer/w17_viewer.html`** in any modern browser by double-clicking it. It is a
single 4.7 MB file that works offline, with three.js, the viewer and the model all
inlined. You can drag to rotate 360°, scroll or pinch to zoom, and right-drag to pan.
Preset views (3/4, front, side, rear, top, cockpit), auto-rotate, a light/dark studio
toggle and a "Save image" button are included. The livery is evaluated per pixel on the
GPU with the same formula the Cycles renders use, so the paint lines stay sharp at any
zoom. To rebuild it, run `bash viewer/build_viewer.sh` (needs node/npm).

`w17_antonelli.glb` is the model as a standard glTF 2.0 binary. It has no required
extensions and no Draco compression, so it opens anywhere: Windows 3D Viewer, macOS
Preview/Quick Look, Blender, or https://gltf-viewer.donmccurdy.com. The livery and helmet
are baked into vertex colours, and the procedural shaders are converted to standard PBR
materials. To regenerate it, run `python export_glb.py`.

---

## 1. Research summary: what the W17 is

### Context
* The **W17** is the first Mercedes built to the 2026 regulations. Those rules reset the
  chassis, aerodynamics and power unit at the same time.
* Antonelli took his maiden win in it at the **2026 Chinese GP**. He clinched the
  **drivers' title at the Mexico City GP**, which made him the youngest champion in F1
  history. Commentators describe the W17 as efficient and well rounded rather than
  dominant. Its main strength was **energy recovery and electrical-energy management**
  with the new ~50/50 hybrid power unit.

### Specification (Mercedes spec sheet and 2026 FIA rules)
| Item | Value used in the model |
|---|---|
| Wheelbase | **3,400 mm** (2026 maximum, 200 mm shorter than 2022–25) |
| Overall width | **1,900 mm** (100 mm narrower) |
| Max height | 950 mm (roll-hoop and airbox top) |
| Weight | 768 kg regulatory minimum (Mercedes quotes 772 kg) |
| Power unit | Mercedes-AMG F1 **M17 E Performance**: 1.6 L 90° V6 turbo plus 350 kW MGU-K (MGU-H deleted), about 50/50 ICE/electric |
| Front suspension | Carbon wishbones, **pushrod**-operated inboard springs and dampers, anti-dive upper wishbone with widely spaced legs |
| Rear suspension | **Pushrod**-operated inboard springs and dampers |
| Wheels | 18" OZ forged magnesium with aero wheel covers |
| Tyres | Pirelli P Zero. Front **280 mm** wide (−25 mm), rear **375 mm** wide (−30 mm), with smaller diameters |
| Brakes | Brembo monobloc callipers, carbon discs |

### Aerodynamics (2026 rules as interpreted on the W17)
* **Active aero.** Both the front and rear wings move: Z-mode (high downforce) and
  X-mode (low drag) replace DRS. The model shows Z-mode.
* **Front wing.** It is 100 mm narrower and has a three-element layout, with a mainplane
  and two moving flaps. The raised neutral centre section sits under a **flat, narrow
  nose**, whose pylons attach to the second flap. The endplates are simplified and the
  wheel-arch "eyebrows" are gone.
* **Sidepods.** They are **short, with a high radiator inlet over a deep undercut**, and
  a steep downwash ramp feeds the Coke-bottle region.
* **Floor.** The Venturi tunnels are gone. The floor is flatter and 150 mm narrower,
  with reintroduced in-wash **bargeboards** at the front and a large diffuser.
* **Rear wing.** It has three elements and **no beam wing**, with simplified endplates
  and LED rain lights in the endplates.
* The car also has front-wheel wake-control bodywork on the brake ducts and the halo.

### Livery
* The base is **silver over black**, carried over in spirit from the W16. A
  **Petronas-teal "flow line"** sweeps down the car along the silver-to-black boundary.
* There are **four diagonal black stripes across the silver upper sidepods**, a zebra or
  diamond motif that nods to AMG. This was the most visible change at the launch.
* **Microsoft** branding appears on the front-wing endplates and the airbox, and
  **PETRONAS** on the engine cover and rear-wing endplates.
* The Mercedes star is on the nose and the **#12** on the nose and engine cover. The car
  carries a yellow T-cam for the team's second car designation.
* Antonelli's helmet mixes the Italian tricolore with sky blue and black.

---

## 2. How the model is built

| File | Purpose |
|---|---|
| `sdf_body.py` | Main bodywork as a **signed-distance field**: lofted rounded-rectangle sections for the nose and monocoque, sidepods, engine cover and airbox, and crash structure. They are blended with smooth unions and the cockpit, inlets and airbox are carved out. The field is meshed with marching cubes at 4 mm (about 1.5 M triangles) and mirrored. The same file computes the livery fields: the silver/black boundary, teal pin-lines, sidepod stripes and panel shut-lines. |
| `build_w17.py` | Builds everything else and renders. That covers the NACA-section wings, aero-section wishbones and pushrods, the halo, lathed tyres, rims and wheel covers, sidewall lettering, decals, floor, bargeboards, diffuser, mirrors, helmet, T-cam and rain lights. It also sets up the studio and circuit environments and the cameras. |

Rendering and realism details:
* The livery lives in per-vertex **signed-distance attributes**, which the paint shader
  thresholds. This keeps the paint edges razor-sharp at any zoom.
* The silver is a **metallic-flake clear-coat**, the black is satin with a clear coat,
  and the teal is a gloss pearl. Exposed **2×2 twill carbon** is used on the floor,
  wings and suspension.
* The tyres use rubber with micro-graining bump, a compound band and P ZERO / PIRELLI
  sidewall lettering.
* **Studio:** a glossy showroom floor, a 5.5 m overhead softbox, side strip lights and a
  rim light.
* **Circuit:** a physical sky at Mexico City altitude (2,240 m), rubbered asphalt,
  kerbs, a barrier with advertising boards and a grandstand. It is shot as a real
  **tracking shot**: the car and camera move at 38 m/s, the wheels spin, and Cycles
  motion blur streaks the world.
* Output uses AgX colour management with OpenImageDenoise.

### Reproduce
**On a Mac (one command):** put `run_on_mac.sh` and `w17_replica.py` in the same folder
(for example Downloads) and run `bash ~/Downloads/run_on_mac.sh`. The first run creates a
Python 3.13 environment in `~/.w17_env` and installs Blender (bpy). After that it renders,
using the Apple-silicon GPU (Metal) when one is available, and opens the `renders` folder.

**Easiest:** use the single file **`w17_replica.py`**, which contains everything (body
generator, scene and renderer). Copy only that file anywhere and run it:
```bash
conda create -n f1 python=3.13 -y && conda activate f1
pip install bpy numpy scikit-image
python w17_replica.py                      # quick 1280x720 hero render -> ./renders
```
The two-file version below is equivalent.
```bash
python -m venv venv && ./venv/bin/pip install bpy numpy scikit-image   # bpy = Blender 5.x as a module (Python 3.13)
./venv/bin/python build_w17.py --views hero side rear front top detail track \
    --res 1920 1080 --samples 160 --glb w17_antonelli.glb
# optional: --save-blend w17.blend   (opens in Blender with full materials)
```
On 4 CPU cores a 1080p view takes a few minutes.

### Honest limitations
Mercedes has not published CAD or detailed drawings, so every dimension comes from the
regulations, the spec sheet and launch and race coverage. The model is accurate in
proportions, layout and concept, but it is not a millimetre-perfect scan. The sponsor
set is reduced to the main partners, and the logos are typeset approximations rather
than the official artwork.

---

## Sources
* [Mercedes-AMG F1: W17 2026 technical specifications](https://www.mercedesamgf1.com/f1-w17-2026-technical-specifications)
* [Mercedes-AMG F1: 2026 chassis regulation changes](https://www.mercedesamgf1.com/facts-and-stats-chassis-regulation-changes)
* [Wikipedia: Mercedes W17](https://en.wikipedia.org/wiki/Mercedes_W17)
* [Formula1.com: First look, Mercedes reveal the W17](https://www.formula1.com/en/latest/article/first-look-mercedes-reveal-first-images-of-the-w17-with-new-livery-design.3PiP6vnYUBcKolJt2v2CNI.3PiP6vnYUBcKolJt2v2CNI)
* [Formula1.com: 2026 aerodynamic regulations explained](https://www.formula1.com/en/latest/article/2026-regulations-explained-all-you-need-to-know-about-f1s-new-aerodynamics.7IAt0auc32UkCEFE5ypkTB)
* [Autosport / Motorsport.com: Mercedes reveals new-look F1 design for 2026](https://www.motorsport.com/f1/news/mercedes-reveals-new-look-f1-design-for-2026/10791867/)
* [Autosport: Can this car take Mercedes back to F1's peak?](https://www.autosport.com/f1/news/can-this-car-take-mercedes-back-to-f1s-peak/10791945/)
* [The Race: Gary Anderson's verdict on the 2026 Mercedes](https://www.the-race.com/formula-1/mercedes-f1-2026-car-w17-gary-anderson-verdict/)
* [GPblog: The new W17 is a heap of brilliant solutions](https://www.gpblog.com/en/tech/f1-tech-the-new-w17-is-a-heap-of-brilliant-solutions)
* [PlanetF1: W17 reveal raises first technical puzzle](https://www.planetf1.com/features/mercedes-w17-reveal-raises-first-technical-puzzle-of-f1-2026)
* [Formula One History: Mercedes W17 unveils 2026 F1 car](https://www.formulaonehistory.com/mercedes-w17-unveils-2026-f1-car/)
* [Yahoo Sports: W17 livery stripes draw mixed reaction](https://sports.yahoo.com/articles/mercedes-unveils-w17-livery-stripes-223630860.html)
* [Racetech: F1 2026 liveries and tech-spec round-up](https://www.racetechmag.com/2026/02/f1s-2026-liveries-and-tech-spec-round-up/)
* [Motorsport Magazine: Inside F1's 2026 tech revolution](https://www.motorsportmagazine.com/special-article/f1-26-new-season-guide/6/inside-f1s-2026-tech-revolution-active-aero-50-50-hybrid-power-and-lighter-cars)
* [Motorsport.com: Mexico GP, Antonelli clinches the world title](https://www.motorsport.com/f1/news/f1-mexico-gp-race-report-/10870694/)
* [RacingNews365: Why the W17 was the perfect weapon for Antonelli's title](https://racingnews365.com/why-mercedes-w17-was-the-perfect-weapon-for-historic-kimi-antonelli-f1-title-triumph)
* [PlanetF1: F1 driver helmets 2026](https://www.planetf1.com/news/f1-driver-helmets-2026-season)
