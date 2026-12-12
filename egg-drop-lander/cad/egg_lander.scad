// ============================================================================
//  EGG DROP LANDER  -  10 m drop, < 100 g, PLA, no supports
//  Concept: drag canopy (slows to ~5.6 m/s)
//         + payload (canopy + egg cradle) hung in a light "stool" by 4 rubber
//           bands that are pre-loaded against two shoulders
//         + egg resting on a rubber-band hammock (soft inner suspension)
//  All dimensions in mm. Coordinates below are FLIGHT coordinates
//  (z up, egg centre = 0) unless a module says otherwise.
//  Render a part:  openscad -D 'part="cradle"' -o cradle.stl egg_lander.scad
//  parts: tile, hub, cradle, hoop, leg, assembly
// ============================================================================
part = "assembly";
$fn = 64;
eps = 0.01;

// ---------------- canopy ----------------
tile      = 128;    // one tile is tile x tile; 4 tiles -> 256 mm square canopy
skin      = 0.4;    // = exactly 2 layers at 0.2 mm
rib_w     = 0.8;    // 2 extrusion lines
rib_h     = 2.2;

// ---------------- payload frame ("spine") ----------------
rim_z     = -26;    // hammock plane (top of basket rim)
bas_bot   = -56;    // bottom of basket (backstop) = lowest point of payload
bas_r     = 27.7;   // basket outer radius
bas_t     = 0.9;    // basket wall
arm_w     = 5;      // arm width (tangential)
arm_t     = 3.0;    // arm thickness (radial)
arm_top   = 62;     // top of vertical part of arms
sh_z      = 10;     // top surface of shoulders (stool rests here)
sh_r      = 60;     // shoulder tip radius
apex_top  = arm_top + (bas_r + arm_t/2) + 9;   // top of apex block
sock      = 8.4;    // mast socket (square)
sock_d    = 12;
mast      = 8;      // mast outer (square box)
mast_wall = 1.2;

belt_z    = 1;      // egg waist (equator) height: belt band seat
post_top  = belt_z + 5.5;

// ---------------- hub ----------------
stroke_room = 120;  // free travel before hub touches hoop / basket touches ground
hoop_h    = 8;
hoop_bot  = sh_z;                 // hoop sits on shoulders
hoop_top  = hoop_bot + hoop_h;
hub_low   = hoop_top + stroke_room;   // underside of hub webs
hub_web   = 4;
hub_fl    = 1.0;
hub_top   = hub_low + hub_web + hub_fl;
hub_r     = 75;
hub_fw    = 8;

// ---------------- stool ----------------
hoop_ri   = 61;
hoop_t    = 1.0;
leg_s     = 4.5;     // leg outer (square box)
leg_wall  = 0.8;
leg_clear = 0.25;
sock_in   = 8;       // leg insertion depth into hoop socket
ground_z  = bas_bot - stroke_room;
leg_len   = (hoop_bot + sock_in) - ground_z;
leg_r     = 62;      // leg centre radius
groove_z  = hoop_bot - 3;      // where the sling band sits (flight z)

// ======================= helpers =======================
module ring(ri, ro, h) { difference(){ cylinder(r=ro,h=h); translate([0,0,-1]) cylinder(r=ri,h=h+2);} }
module bar(p1, p2, w, t) {   // square-ish bar between two points (w,t small)
    hull(){ translate(p1) cube([w,t,t],center=true); translate(p2) cube([w,t,t],center=true); }
}

// ======================= TILE (print orientation) =======================
module tile_part() {
    cube([tile, tile, skin]);
    // edge ribs
    for (r=[[0,0],[tile-rib_w,0]]) translate([r[0],0,0]) cube([rib_w, tile, rib_h]);
    for (r=[0, tile-rib_w]) translate([0,r,0]) cube([tile, rib_w, rib_h]);
    // diagonal rib (inner corner -> outer corner)
    intersection(){
        cube([tile,tile,rib_h]);
        translate([0,0,0]) rotate([0,0,45]) translate([0,-rib_w/2,0]) cube([tile*1.5, rib_w, rib_h]);
    }
    // tape marks: small notches showing the inner corner (corner that goes to the centre)
    translate([2,2,0]) cylinder(r=1.6, h=rib_h);
}

// ======================= HUB + MAST (flight coords) =======================
module hub_flight() {
    // flange arms (top surface = hub_top, tiles sit on it)
    for (a=[0,90,180,270]) rotate([0,0,a]) {
        translate([0,-hub_fw/2, hub_top-hub_fl]) cube([hub_r, hub_fw, hub_fl]);
        translate([0,-0.6, hub_low]) cube([hub_r-2, 1.2, hub_web+0.01]);
        // tape anchor at arm tip
        translate([hub_r-4,-hub_fw/2, hub_low+1]) cube([4, hub_fw, hub_web+hub_fl-1]);
    }
    // central boss
    translate([-6,-6,hub_low]) cube([12,12,hub_top-hub_low]);
    // mast: square box tube from apex socket bottom to hub
    mast_bot = apex_top - sock_d + 0.5;
    translate([0,0,mast_bot]) difference(){
        translate([-mast/2,-mast/2,0]) cube([mast,mast,hub_low-mast_bot+1]);
        translate([-mast/2+mast_wall,-mast/2+mast_wall,-1]) cube([mast-2*mast_wall,mast-2*mast_wall,hub_low-mast_bot-1]);
    }
}

// ======================= CRADLE (flight coords) =======================
module diamond_window(ang, zc, w, h=22) {   // rhombus: width w, height h (edges > 45 deg from horizontal)
    rotate([0,0,ang]) translate([bas_r-4,0,zc]) rotate([0,90,0])
        linear_extrude(height=8, center=true) polygon([[h/2,0],[0,w/2],[-h/2,0],[0,-w/2]]);
}
module basket() {
    h = rim_z - bas_bot;
    difference(){
        translate([0,0,bas_bot]) ring(bas_r-bas_t, bas_r, h);
        // 8 diamond windows (45 deg edges -> printable)
        for (k=[0:7]) diamond_window(22.5+45*k, (rim_z+bas_bot)/2, 18, 22);
        // band notches in rim top at 45 deg positions
        for (a=[45,135,225,315]) rotate([0,0,a]) translate([bas_r-2, -1.6, rim_z-1.5]) cube([4,3.2,2]);
    }
    // solid rim band reinforcement (top 4 mm a bit thicker)
    difference(){
        translate([0,0,rim_z-4]) ring(bas_r-1.2, bas_r, 4);
        for (a=[45,135,225,315]) rotate([0,0,a]) translate([bas_r-2.5, -1.6, rim_z-1.5]) cube([4,3.2,2]);
    }
    // bottom band
    translate([0,0,bas_bot]) ring(bas_r-1.2, bas_r, 4);
    // backstop cross (along the diagonals, under lugs)
    for (a=[45,135]) rotate([0,0,a]) translate([-bas_r+0.5,-1.5,bas_bot]) cube([2*bas_r-1,3,2.4]);
}
module lug(a, z, r0, len) {   // horizontal bar + upturned tooth, sits with flat underside
    rotate([0,0,a]) {
        translate([r0, -1.75, z]) cube([len, 3.5, 3]);
        translate([r0+len-1.6, -1.75, z]) cube([1.6, 3.5, 6.5]);
    }
}
module rim_hook(a) {         // gusseted hook just below the rim, band wraps behind tooth
    rotate([0,0,a]) {
        hull(){
            translate([bas_r-0.5,-1.75,rim_z-6]) cube([5,3.5,2.5]);
            translate([bas_r-0.5,-1.75,rim_z-11]) cube([0.5,3.5,0.5]);
        }
        translate([bas_r+3,-1.75,rim_z-6]) cube([1.5,3.5,5.5]);
    }
}
module arms() {
    xc = bas_r + arm_t/2 - 0.4;     // arm centre (just outside the rim, fused to it)
    for (s=[-1,1]) {
        // vertical part
        translate([s*xc - arm_t/2, -arm_w/2, rim_z-4]) cube([arm_t, arm_w, arm_top-(rim_z-4)]);
        // 45 deg part up to apex
        hull(){
            translate([s*xc - arm_t/2, -arm_w/2, arm_top-arm_t]) cube([arm_t, arm_w, arm_t]);
            translate([-arm_t/2, -arm_w/2, arm_top + xc - arm_t]) cube([arm_t, arm_w, arm_t]);
        }
    }
    // apex block with mast socket
    difference(){
        translate([-6,-6,apex_top-14]) cube([12,12,14]);
        translate([-sock/2,-sock/2,apex_top-sock_d]) cube([sock,sock,sock_d+1]);
    }
}
module shoulders() {
    x0 = bas_r + 0.6;
    for (a=[0,180]) rotate([0,0,a]) {
        // flat top plate
        translate([x0, -3, sh_z-1.4]) cube([sh_r-x0, 6, 1.4]);
        // 45 deg strut under it (printable, light)
        hull(){
            translate([sh_r-3, -1.5, sh_z-1.4-1.5]) cube([3, 3, 1.5]);
            translate([x0, -1.5, sh_z-1.4-(sh_r-x0)]) cube([1.5, 3, 1.5]);
        }
        // locating lip (stops the hoop tab sliding inward)
        translate([53.0, -3, sh_z-eps]) cube([1.6, 6, 2.2]);
    }
}
module belt_posts() {   // two posts at 90/270 deg with free tops: the waist belt band hooks over them
    pi_ = 30.5; pt = 3;     // post inner face radius (8 mm clear of a 45 mm egg), post thickness
    for (s=[-1,1]) mirror([0, s<0 ? 1 : 0, 0]) {
        translate([-2, pi_, rim_z-4]) cube([4, pt, post_top-(rim_z-4)]);
        // bridge from the rim out to the post, with a 45 deg gusset underneath (printable)
        hull(){
            translate([-2, bas_r-1, rim_z-4]) cube([4, pi_+pt-(bas_r-1), 4]);
            translate([-2, bas_r-1, rim_z-4-(pi_+pt-bas_r)]) cube([4, 1, 1]);
        }
        // band seat at the egg waist: ledge below, sloped lip on top
        translate([-2, pi_+pt-eps, belt_z-2.6]) cube([4, 1.6, 1.2]);
        hull(){
            translate([-2, pi_+pt-eps, post_top-1.2]) cube([4, 1.6, 1.2]);
            translate([-2, pi_+pt-eps, post_top-2.8]) cube([4, 0.2, 0.2]);
        }
    }
}
module cradle_flight() {
    basket();
    belt_posts();
    for (a=[45,135,225,315]) {
        lug(a, bas_bot, bas_r-1, 6.5);      // sling band lugs (bottom)
        rim_hook(a);                        // hammock + retention hooks
    }
    arms();
    shoulders();
}

// ======================= HOOP (flight coords) =======================
module hoop_flight() {
    difference(){
        union(){
            translate([0,0,hoop_bot]) ring(hoop_ri, hoop_ri+hoop_t, hoop_h);
            // leg sockets at 45 deg
            for (a=[45,135,225,315]) rotate([0,0,a])
                translate([leg_r-4, -4, hoop_bot]) cube([8,8,hoop_h+1.5]);
            // tabs at 0/180 (rest on shoulders): flat bottom, 45 deg chamfer above
            for (a=[0,180]) rotate([0,0,a]) hull(){
                translate([56, -6, hoop_bot]) cube([hoop_ri-56+0.5, 12, 2.4]);
                translate([hoop_ri-0.2, -6, hoop_bot]) cube([0.5, 12, 2.4+ (hoop_ri-56)]);
            }
        }
        for (a=[45,135,225,315]) rotate([0,0,a])
            translate([leg_r-(leg_s+2*leg_clear)/2, -(leg_s+2*leg_clear)/2, hoop_bot-1])
                cube([leg_s+2*leg_clear, leg_s+2*leg_clear, sock_in+1]);
    }
}

// ======================= LEG (print orientation, lying) =======================
module leg_part() {
    // box tube lying along x, top end (into socket) at x = leg_len
    difference(){
        cube([leg_len, leg_s, leg_s]);
        translate([1.5, leg_wall, leg_wall]) cube([leg_len-3, leg_s-2*leg_wall, leg_s-2*leg_wall]);
    }
    // groove ridge for the sling band (3 sides, flat on the bed side)
    gx = leg_len - sock_in - (hoop_bot - groove_z) - 4;   // ridge below the band seat
    translate([gx, -0.8, 0]) cube([1.6, leg_s+1.6, leg_s+0.8]);
}

// ======================= EGG (for the assembly view) =======================
module egg() { color("white") translate([0,0,1]) scale([45/2, 45/2, 29]) sphere(r=1, $fn=48); }

// ======================= ASSEMBLY (flight orientation) =======================
module tile_flight(a) {
    rotate([0,0,a]) translate([0,0,hub_top]) tile_part();
}
module assembly() {
    color("#e8833a") cradle_flight();
    color("#4c8bd6") hub_flight();
    color("#2f9e6f", 0.55) for (a=[0,90,180,270]) tile_flight(a);
    color("#9b59b6") hoop_flight();
    color("#9b59b6") for (a=[45,135,225,315]) rotate([0,0,a])
        translate([leg_r - leg_s/2, -leg_s/2, ground_z]) cube([leg_s, leg_s, leg_len]);
    egg();
    // rubber bands (schematic)
    color("#c0392b") for (a=[45,135,225,315]) rotate([0,0,a]) hull(){
        translate([bas_r+4, 0, bas_bot+2]) sphere(r=1, $fn=8);
        translate([leg_r, 0, groove_z]) sphere(r=1, $fn=8);
    }
    color("#c0392b") for (a=[45,135]) rotate([0,0,a]) hull(){
        translate([-bas_r-2,0,rim_z-1]) sphere(r=0.8,$fn=8); translate([bas_r+2,0,rim_z-1]) sphere(r=0.8,$fn=8);
    }
}

// ======================= part selector (print orientations) =======================
if (part=="tile")      tile_part();
if (part=="hub")       translate([0,0,hub_top]) mirror([0,0,1]) hub_flight();          // flange on bed
if (part=="cradle")    translate([0,0,-bas_bot]) cradle_flight();                      // right side up
if (part=="hoop")      translate([0,0,hoop_top+1.5]) mirror([0,0,1]) hoop_flight();      // top on bed
if (part=="leg")       leg_part();
// optional calibration gauge: stand it on the stool ring; steps at 80 mm and 40 mm
if (part=="gauge")     { cube([20,12,40]); translate([0,12,0]) cube([20,12,80]);
                         translate([2,0.6,20]) rotate([90,0,0]) linear_extrude(0.6) text("40",size=7);
                         translate([2,12.6,60]) rotate([90,0,0]) linear_extrude(0.6) text("80",size=7); }
if (part=="assembly")  assembly();
if (part=="info") echo(str("leg_len=",leg_len," hub_top=",hub_top," apex_top=",apex_top," ground=",ground_z," total_h=",hub_top+rib_h-ground_z));

// ---- flight-coordinate exports used for clearance checks ----
if (part=="cradle_f") cradle_flight();
if (part=="hub_f")    hub_flight();
if (part=="tiles_f")  for (a=[0,90,180,270]) tile_flight(a);
if (part=="hoop_f")   hoop_flight();
if (part=="legs_f")   for (a=[45,135,225,315]) rotate([0,0,a]) translate([leg_r - leg_s/2, -leg_s/2, ground_z]) cube([leg_s, leg_s, leg_len]);
if (part=="egg_f")    egg();
