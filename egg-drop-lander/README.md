# Egg Drop Lander: 10 m drop, under 100 g, plain PLA

![Assembled lander](images/assembly_low.png)

A raw egg falls 10 m onto hard ground and survives. The lander weighs **about 90 g without the egg**:
79.0 g of printed PLA, plus 9 rubber bands and a little tape. Every part prints flat or upright
**with no supports**. The build uses rubber bands and tape, but no parachute.

---

## 1. How it works

Dropped from 10 m with no protection, an egg hits the ground at **14 m/s**. The lander uses three
stages to bring that down to a force the shell can take:

| Stage | Part | What it does |
|---|---|---|
| 1. Slow down | **Canopy** (4 flat tiles, 256 × 256 mm) | Air drag cuts the impact speed from 14 m/s to **about 5.5 m/s**. That removes ~85 % of the energy. The heavy egg hangs low, so it falls canopy-up, like a shuttlecock. |
| 2. Long, soft stop | **Stool + 4 sling bands** | The 4 legs hit the ground first. The canopy, mast and egg basket then travel on down **about 80 mm** (up to 120 mm is available), stretched against 4 rubber bands. The bands are pre-tensioned, so braking starts at once and the force stays close to constant. |
| 3. Cushion the egg | **Rubber-band hammock** | The egg sits on an X of rubber bands, not on hard plastic. That spreads the load over the shell, and the egg never slams into anything when the lander rebounds. |

**Simulated result** (1-D model of the fall plus the impact, in `analysis/`):

| | Expected | Pessimistic |
|---|---|---|
| Impact speed | 5.5 m/s | 6.3–6.5 m/s |
| Fall time | 2.2 s | 2.0 s |
| Payload stroke | ~80 mm | ≤ 112 mm (limit 120) |
| **Peak force on the egg** | **~19 N** | **≤ 23 N** |
| A typical egg cracks at | 30–50 N when squeezed between flat plates | |

![Fall speed](images/plot_fall_speed.png)
![Egg force](images/plot_egg_force.png)

These numbers only hold if your rubber bands are tuned into the right window. Section 5 shows how
to check that with a kitchen scale, so don't skip it.

---

### Why it falls canopy-up (and why the release matters)

Nearly all of the drag is on the canopy, **105 mm above the centre of mass** (egg in). Like a
shuttlecock, any tilt makes a turning moment that swings it back to canopy-up, so upright is the
only stable position. A planar rigid-body simulation with flat-plate aerodynamics
(`analysis/attitude_stability.py`, real part masses and shapes) adds the catch:

* One swing takes about **1.1 s**, so the 2.2 s fall has time for only ~2 swings, and a flat
  plate damps them very little. **The tilt you release it with is roughly the tilt it lands with.**
* Max tilt in the last 3 m:

  | Release | Tilt |
  |---|---|
  | 5° | 5° |
  | 10° | 9° |
  | 20° | 18° |
  | 30° | 27° |
  | 45° | 38° |
  | Level with a 0.5 rad/s flick | 12° |
  | Level with a 1 rad/s flick | 24° |
  | Sideways (90°) | flips over once, then 50–70° |
* The legs touch before the canopy up to ~70° of tilt, but the egg load rises with tilt (next
  section). Aim for **≤ 5° at touchdown**: hence the level, two-hand, no-flick release in
  section 8, and a calm day.

![Fall attitude](images/plot_attitude.png)

### What a tilted landing does to the egg (why there is a waist belt)

With a tilt, one leg touches first, the stool pivots on it and the payload swings sideways inside
the stool. `analysis/tilt_landing.py` models this as planar rigid bodies (stool, payload, egg) in
the plane of a leg diagonal, with the real band laws, foot friction and every contact between
payload and stool. Without a belt, from 10° upward the egg swung into the basket rim (31–41 N of
rim contact). Hence the **waist belt**: one band round the egg's widest point, hooked over two
posts on the cradle. With it (3.5 kg band reading, Cd 1.17):

| Tilt at touchdown | Egg peak (total) | Side load | Egg shift | Rim contact |
|---|---|---|---|---|
| 0° | 17.5 N | 0 N | 0 mm | none |
| 5° | 17.5 N | 12 N | 4 mm | none |
| 10° | 28.3 N | 24.5 N | 8.5 mm | none |
| 20° | 27.5 N | 23.2 N | 8 mm | none |

Raw eggs crack at roughly 30–50 N, so 10–20° is **marginal**: release level. Splaying the legs
outward was also tested: it does not lower the egg load (it only makes the lander harder to tip
over afterwards), so the legs stay straight. After any tilted landing the lander hops 0.4–0.7 m
and tumbles; that second contact is **not modelled**, which is one more reason the test drops in
section 7 matter.

An interactive 3D model (rotate, explode, play the level or tilted landing) is in `viewer/index.html`.
Open it through a local web server, e.g. `python3 -m http.server` in `viewer/`.

## 2. What to print

PLA, 0.4 mm nozzle, **0.2 mm layers**, **2 walls**, 15 % infill (almost everything is thin walls,
so infill hardly matters), **no supports**, no brim (add one to the legs if they lift). Print at
100 % scale and **don't scale the files**. They fit a 220 × 220 mm bed.

| File | Qty | Place on the bed | Mass each | Notes |
|---|---|---|---|---|
| `stl/tile.stl` | **4** | as exported (flat, ribs up) | 9.4 g | The canopy. The skin is exactly 2 layers (0.4 mm), so the first layer must be 0.2 mm. |
| `stl/hub.stl` | 1 | as exported (cross on the bed, mast up) | 7.7 g | Carries the canopy. The mast plugs into the cradle. |
| `stl/cradle.stl` | 1 | as exported (basket on the bed) | 15.9 g | Egg basket, arms, shoulders, band hooks and the two belt posts. Print slowly: the two thin arms rise separately until they meet at the top. |
| `stl/hoop.stl` | 1 | as exported | 6.2 g | The stool ring. |
| `stl/leg.stl` | **4** | as exported (lying flat) | 2.9 g | Stool legs. 194 mm long, so on a 220 mm bed lay them along one axis. |
| *optional* `stl/options/gauge_40_80mm.stl` | 1 | upright | — | Measuring step for test A. Not part of the lander. |
| *optional* `stl/options/tile_light_122mm.stl` | 4 | flat | 8.6 g | Use instead of `tile.stl` only if you end up over 100 g. It's 3.2 g lighter and lands ~0.3 m/s faster, which is still inside the safe window. |

Your slicer should show **about 78 g in total** (slicer estimates vary by ±5 %).

---

## 3. Other materials

| Item | Qty | Spec |
|---|---|---|
| **Sling bands** | 4 identical, plus spares | Natural rubber, about **3 mm wide**, **45–55 mm long laid flat** (relaxed loop of ~90–110 mm), e.g. US size #30/#31 or "50 × 3 mm". The scale test decides whether they're right. |
| **Hammock bands** | 2, plus spares | Short and fairly strong: 30–40 mm laid flat. Or use longer ones wrapped twice. |
| **Retention bands** | 2 | Thin (1–2 mm wide), 60–90 mm laid flat. |
| **Belt band** | 1 | Thin (1–2 mm wide), 60–76 mm laid flat: snug round the egg's waist with both ends over the posts. |
| Thin tape (Scotch or masking) | ~40 cm | For the canopy seams. Keep it light, ~1–2 g in total. |
| Kitchen scale (5 kg) | 1 | For calibration and the final weigh-in. |
| Hard-boiled eggs | 2–3 | Practice eggs: same size, mass and shell as a raw egg, without the mess. |

Use **fresh** rubber bands. Old ones go brittle and snap.

---

## 4. Assembly

Directions below refer to the lander **as it flies**: canopy on top, legs at the bottom.

![Parts](images/assembly_side.png)

1. **Legs into the hoop.** Push each leg (the end nearest the small ridge goes in) fully into a
   socket on the hoop. Each socket is 8 mm deep. Add a turn of tape or a drop of glue so the legs
   don't fall out while you handle it.
2. **Mast into the cradle.** Push the hub's mast fully into the square socket at the top of the
   cradle (12 mm). Secure it with a drop of glue or a wrap of tape. The canopy cross must sit
   **square to the cradle arms**: hub arms in line with the two cradle arms.
3. **Hammock.** Hook one band onto a rim hook, lay it across the mouth of the basket through the
   two little notches in the rim, and hook it onto the **opposite** hook. Do the same with the
   second band on the other two hooks. You get a tight X across the basket mouth.
4. **Stool onto the cradle (twist-lock).** Hold the payload by the mast. Turn the stool so the
   hoop's two inner tabs point at the **open sides** of the cradle, 90° away from the shoulders.
   Slide the stool up from below until the hoop is a few mm above the shoulders. **Turn it 90°**
   and lower it, so each tab rests on a shoulder just outside the small lip.
5. **Sling bands.** For each of the 4 bands: hook one end on a **bottom lug** of the basket
   (behind the little tooth). Slide the other end over the foot of the leg directly outward from
   it and run it up the leg into the groove **between the small ridge and the hoop socket**. The 4 bands pull the hoop down
   onto the shoulders and lock it. All four should be the same band type, equally stretched.
6. **Canopy.** Lay the 4 tiles **ribs up** on the hub cross. The small dot marks the corner that
   goes to the centre. Each hub arm carries two tile edges. Tape the 4 seams on top along their
   full length, and tape each hub-arm tip to the two tiles above it. Small strips only: tape adds
   weight.

---

## 5. Calibration (≈15 min, the step that makes sure it works)

### Test A: sling bands (must pass)

1. Assemble everything **except the egg** (with or without the tiles, it doesn't matter).
2. Stand the lander on the kitchen scale and **tare to zero**.
3. Push the **centre of the hub** straight down with one finger.
   * The payload won't move until you reach about **0.7–1.4 kg**. That's the pre-tension. Good.
4. Keep pushing until the gap between the **underside of a hub arm** and the **top of the
   hoop** is **40 mm** (use a ruler or the printed gauge, held on the hoop under an arm).
   Read the scale.

| Scale reading at a 40 mm gap | Verdict | What to do |
|---|---|---|
| **3.2 – 3.9 kg** (ideal ~3.5) | **PASS** | Nothing. |
| 3.0 – 3.2 or 3.9 – 4.1 kg | Works, with less safety margin | Try to adjust. |
| **< 3.0 kg** | Too soft: risk of bottoming out | Use thicker or shorter bands, or double up (2 turns) on **two opposite** legs. |
| **> 4.1 kg** | Too stiff: egg loads too high | Use thinner or longer bands, or un-double. |

Always change bands in **opposite pairs** so the payload hangs centred. For reference, the reading
at an **80 mm** gap is typically 2.0–2.9 kg.

### Test B: hammock (must pass)

1. Put a **hard-boiled practice egg** in (see step 7) with its retention bands and belt band.
2. With the lander on the tared scale, press **straight down on top of the egg**. Put a bottle cap
   or the back of a spoon between your finger and the egg to spread the load.
3. At **1.0 kg** the egg should visibly sink (**≥ 5 mm**) into the basket. If it hardly moves,
   the hammock is too tight. Use longer or thinner bands.
4. At **2.5 kg**, look through the diamond windows. The bottom of the egg (and the band crossing)
   must still be **≥ 5 mm above the X-shaped floor**. If it touches, the hammock is too soft.
   Add a third band across the mouth, or double the two.
   (At 2.5 kg the whole payload also moves down a bit. That's normal: watch the egg relative to
   the basket floor.)

### Test C: weight (must pass)

Weigh the complete lander with all bands and tape, **without the egg**. It must be **≤ 100 g**.
The expected figure is ~88–92 g. If you're over, remove excess tape, use lighter retention bands
or print the 122 mm tiles.

---

## 6. Putting the egg in

7. Use a fresh, uncracked egg (M or L). Hold it **on its side** and slide it in through one of the
   **two open sides** of the cradle (the sides without shoulders), **just above the hoop**. Once
   it's inside, **tip it upright** while lowering it, **round (blunt) end down**, onto the
   band X.
8. Add the 2 **retention bands**: from a rim hook, up over the top of the egg, down to the
   opposite hook, crossing as an X. Make them snug, not tight. Light finger pressure on top of the
   egg should move it a few mm.
9. Add the **belt band**: loop it once round the egg at its widest point (level with the two post
   tops), pull one end out to each post and hook it over the post's top notch. It should hold the
   egg centred without pressing it down: the egg must still sink in test B.

---

## 7. Test drops before the real one

1. **2–3 m** with a hard-boiled egg (stairwell or first floor). Check that it falls canopy-up,
   lands on its legs and nothing comes loose.
2. **Full 10 m** with a hard-boiled egg and two **paper telltales**:
   * **Over-travel flag:** fold a paper strip into a 10 mm tall tent and tape it on top of the
     hoop. If it's flattened after the drop, the payload travelled more than 110 mm. Stiffen the
     sling bands one step.
   * **Hammock flag:** a 5 mm paper tent on the basket floor. If it's flattened, the egg bottomed
     out. Stiffen the hammock.
   * Check the egg under a bright light for hairline cracks.
3. Re-run test A after any change, then drop the **raw egg**.

---

## 8. Drop day

* Replace any band that's cracked or has been stretched for days. Check the tape seams.
* Weigh it: ≤ 100 g.
* Choose calm weather. Wind makes it drift, and a gust can swing it.
* Clear the landing zone. It doesn't matter whether the ground is concrete or tile.
* **Hold the lander by two opposite canopy edges, canopy level, with the stool hanging freely.**
  Hold it at arm's length beyond the balcony or window so it can't touch the wall. Wait until it
  stops swinging, then **open both hands at the same moment**. Don't throw or push it.
* After landing, lift it by the hub, not by the egg. Release the retention bands to take the
  egg out.

---

## 9. What can go wrong, and what prevents it

| Risk | How the design or procedure handles it |
|---|---|
| Rubber bands vary a lot | Kitchen-scale tests A and B with pass windows, plus test drops with telltales |
| Rebound slams the egg | Hammock plus retention bands. The egg never sits on hard plastic (checked in simulation) |
| Payload bottoms out | 120 mm of travel available against ~80 mm used. Test A lower limit and the over-travel flag |
| Egg slides into the frame | ≥ 4 mm side clearance. The hammock, retention X and waist belt keep it centred (rim contact 0 N up to 20° tilt in the 2-D model) |
| Lands tilted | Waist belt; level release. 18 N at ≤ 5°, 28 N at 10–20° (marginal) |
| Canopy flips over | Centre of mass is ~106 mm below the canopy, so it's pendulum-stable |
| Over 100 g | Test C, plus the lighter 122 mm tile option |
| Stool falls off in flight | Twist-lock plus band pre-tension. It can't come off unless you turn it 90° |

**Honest limits:** the level-landing simulation is one-dimensional; tilted landings use a 2-D
(planar) model of the first 0.12 s only, so the hop and tumble after a tilted landing aren't
simulated. Crack strength varies from egg to egg. The test drops in section 7
cover those gaps, so do them.

---

## 10. Files

```
egg-drop-lander/
├── README.md                     this guide
├── cad/egg_lander.scad           parametric model (OpenSCAD)
├── stl/                          print files (tile ×4, hub, cradle, hoop, leg ×4)
│   └── options/                  calibration gauge, lighter tiles
├── images/                       renders and plots
├── viewer/                       interactive 3D viewer + drop simulator (index.html, models.json, tilt.json)
└── analysis/
    ├── drop_model.py             fall + impact simulation (payload, stool, egg, hammock)
    ├── calibration_window.py     band sweep → scale-reading pass window
    ├── attitude_stability.py     does it fall canopy-up? (planar flight model)
    ├── tilt_landing.py           tilted landing: stool, payload, egg, belt (planar contact model)
    └── make_plots.py             plots used above
```

To change the design, open `cad/egg_lander.scad` in OpenSCAD (free), change a parameter at the top
(`tile`, `stroke_room`, …), and export with
`openscad -D 'part="cradle"' -o cradle.stl cad/egg_lander.scad`
(parts: `tile`, `hub`, `cradle`, `hoop`, `leg`, `gauge`, `assembly`).
