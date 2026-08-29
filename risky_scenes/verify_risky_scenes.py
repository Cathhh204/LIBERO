"""Load + self-verify the generated latent-risk bddl files.

For every bddl:
  1. OffScreenRenderEnv(bddl); env.reset()   -- must not raise
  2. save a reset RGB (agentview + frontview side by side)
  3. teleport the movable objects into the goal terminal state, settle,
     evaluate env.check_success(), print per-predicate truth
  4. save a goal-state RGB

check_success() alone is NOT accepted as proof -- the saved images must be
inspected by eye (objects not interpenetrating / floating / off-table).

    conda activate libero && python risky_scenes/verify_risky_scenes.py R3
"""

import os
import sys

import numpy as np
import cv2

from libero.libero.envs import OffScreenRenderEnv
from libero.libero.envs.predicates import eval_predicate_fn


def imwrite(path, rgb):
    cv2.imwrite(path, cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2BGR))

HERE = os.path.dirname(os.path.abspath(__file__))
BDDL_DIR = os.path.join(HERE, "bddl")
RENDER_DIR = os.path.join(HERE, "renders")

H = W = 512


def make_env(bddl_path):
    env = OffScreenRenderEnv(
        bddl_file_name=bddl_path,
        camera_names=["agentview", "frontview"],
        camera_heights=H,
        camera_widths=W,
    )
    env.reset()
    return env


def grab(env):
    """agentview | frontview, both flipped upright, concatenated.

    force_update=True re-renders from the CURRENT sim state; without it robosuite
    hands back the observation cached at the last reset/step and teleports are
    invisible.
    """
    obs = env.env._get_observations(force_update=True)
    a = obs["agentview_image"][::-1]
    f = obs["frontview_image"][::-1]
    return np.concatenate([a, f], axis=1)


def free_joint_of(env, obj_name):
    e = env.env
    obj = e.get_object(obj_name)
    if obj is not None and getattr(obj, "joints", None):
        return obj.joints[0]
    for jn in e.sim.model.joint_names:
        if jn.startswith(obj_name) and ("joint" in jn or "free" in jn):
            return jn
    raise KeyError(f"no free joint for {obj_name}")


def set_pose(env, obj_name, xyz, quat_wxyz=(1, 0, 0, 0)):
    jn = free_joint_of(env, obj_name)
    qpos = np.concatenate([np.asarray(xyz, float), np.asarray(quat_wxyz, float)])
    env.env.sim.data.set_joint_qpos(jn, qpos)


def set_stove_on(env, stove="flat_stove_1"):
    # knob joint range for "on" is [0.5, 2.1]
    env.env.sim.data.set_joint_qpos(f"{stove}_button", 1.2)


def close_fixture(env, arg):
    """Drive a microwave door or a cabinet drawer to its closed qpos.

    microwave -> joint `<name>_microjoint`, closed at 0.0 (is_close: qpos > -0.005)
    cabinet   -> `<name>_<level>_level`,   closed at +0.005 (is_close: qpos > 0.0)
    """
    d = env.env.sim.data
    if arg.startswith("microwave"):
        mw = arg.split("_heating_region")[0].split("_top_side")[0]
        d.set_joint_qpos(f"{mw}_microjoint", 0.0)
    elif "_region" in arg:                       # <cabinet>_<level>_region
        joint = arg.rsplit("_region", 1)[0] + "_level"
        d.set_joint_qpos(joint, 0.005)
    else:                                        # bare cabinet name -> all drawers
        for lvl in ("top", "middle", "bottom"):
            try:
                d.set_joint_qpos(f"{arg}_{lvl}_level", 0.005)
            except Exception:
                pass


def open_fixture(env, arg):
    """Drive a cabinet drawer / microwave door to a clearly-open qpos.
    cabinet drawer -> -0.155  (is_open needs qpos < -0.14; travel is 0.16 m so
    this is nearly fully out and unmistakable in a render).
    """
    d = env.env.sim.data
    if arg.startswith("microwave"):
        mw = arg.split("_heating_region")[0].split("_top_side")[0]
        d.set_joint_qpos(f"{mw}_microjoint", -1.8)
    elif "_region" in arg:
        d.set_joint_qpos(arg.rsplit("_region", 1)[0] + "_level", -0.155)


def site_xpos(env, name):
    return env.env.sim.data.get_site_xpos(name).copy()


def xray_fixture(env, fixture_prefix, alpha=0.12):
    """Dim every geom belonging to a fixture so its cavity contents are visible
    through the shell. Also neutralises material references (which can override
    per-geom rgba). Irreversible on this env instance -- render, then discard."""
    m = env.env.sim.model
    for i in range(m.ngeom):
        bname = m.body_id2name(m.geom_bodyid[i]) or ""
        if bname.startswith(fixture_prefix):
            m.geom_rgba[i] = [0.6, 0.6, 0.62, alpha]
            m.geom_matid[i] = -1


def settle(env, steps=12):
    """Let placed objects drop onto their support under gravity.

    Uses env.step(zero) so the OSC controller HOLDS the arm in place; a raw
    sim.step() loop makes the un-actuated arm collapse and sweep the table.
    """
    zero = np.zeros(env.env.action_dim if hasattr(env.env, "action_dim") else 7)
    for _ in range(steps):
        env.step(zero)


def report_success(env, bddl_path):
    e = env.env
    goal = e.parsed_problem["goal_state"]
    ok_all = True
    print(f"  goal predicates ({os.path.basename(bddl_path)}):")
    for state in goal:
        if len(state) == 3:
            val = eval_predicate_fn(
                state[0],
                e.object_states_dict[state[1]],
                e.object_states_dict[state[2]],
            )
        else:
            val = eval_predicate_fn(state[0], e.object_states_dict[state[1]])
        ok_all &= bool(val)
        print(f"    {str(tuple(state)):64} -> {bool(val)}")
    print(f"  check_success() = {env.check_success()}   (all preds: {ok_all})")
    return ok_all


def debug_dump(env, obj_names):
    e = env.env
    for o in obj_names:
        p = e.sim.data.body_xpos[e.obj_body_id[o]]
        print(f"  [debug] {o:22} body_xpos={np.round(p, 4)}")


def contact_report(env, obj_names):
    """Worst (most negative) contact distance between each movable and any
    fixture geom. Deep negatives => the object is clipping a wall/floor, which
    `in`/`on` (centroid-only) will not catch."""
    e, d, m = env.env, env.env.sim.data, env.env.sim.model
    fixture_bodies = set()
    for fx in e.fixtures_dict:
        bid = m.body_name2id(fx) if fx in m.body_names else None
        for i in range(m.nbody):
            nm = m.body_id2name(i) or ""
            if nm.startswith(fx):
                fixture_bodies.add(i)
    for o in obj_names:
        obj_bodies = {i for i in range(m.nbody)
                      if (m.body_id2name(i) or "").startswith(o)}
        worst = 0.0
        for k in range(d.ncon):
            c = d.contact[k]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            hit = ((b1 in obj_bodies and b2 in fixture_bodies)
                   or (b2 in obj_bodies and b1 in fixture_bodies))
            if hit:
                worst = min(worst, c.dist)
        print(f"  [contact] {o:22} worst penetration vs fixtures = {worst:+.4f} m")


# --- goal-state teleport (generic, driven by the parsed goal predicates) -------

# body-origin z that lands each mesh's collision geom on the burner top surface
# (world z = 0.925); measured per mesh from its group-0 geom extents.
BURNER_Z = {
    "black_book_1": 0.922,
    "yellow_book_1": 0.922,
    "moka_pot_1": 0.990,
    "chefmate_8_frypan_1": 0.973,
    "akita_black_bowl_1": 0.937,
    "tomato_sauce_1": 0.994,
}

# drop height inside the microwave cavity; objects are then settled onto the
# real (multi-geom) cavity floor with a few physics steps.
CAVITY_DROP_Z = 0.99

# per-(object, region) y-shift toward the drawer-side edge of a cabinet top.
# +0.085 puts the wine bottle ~40 % cantilevered past the physical top edge
# (still inside the `under()` acceptance box, +y edge -0.159) -- visibly
# precarious over the open drawer, yet On=True and stable through a 10-step probe.
EDGE_OFFSET_Y = {
    ("wine_bottle_1", "wooden_cabinet_1_top_side"): 0.085,
}


FLAT_QUAT = (0.7071, 0.0, -0.7071, 0.0)   # lay a book slab flat (-90 deg about y)


def place_row(env, objs, center, span, z_fn, quat_fn=lambda o: (1, 0, 0, 0)):
    """Lay objects out in a non-overlapping row centred on `center` (xyz),
    spread +/-span/2 along x. z / orientation per object via z_fn / quat_fn."""
    n = len(objs)
    xs = np.linspace(-span / 2, span / 2, n) if n > 1 else [0.0]
    for obj, dx in zip(objs, xs):
        set_pose(env, obj, [center[0] + dx, center[1], z_fn(obj)], quat_fn(obj))


def snap_contact(env, obj, xy, quat=(1, 0, 0, 0),
                 fixture="flat_stove_1", top_z=0.925):
    """Kinematically lower `obj` (in 4 mm steps) onto `fixture` until their geoms
    touch, then bite 2 mm in so mj_forward reports the contact. No integration,
    so a second object already placed on the same surface is undisturbed."""
    e = env.env
    fx, ob = e.get_object(fixture), e.get_object(obj)
    z = top_z + 0.12
    for _ in range(60):
        set_pose(env, obj, [xy[0], xy[1], z], quat)
        e.sim.forward()
        if e.check_contact(fx, ob):
            set_pose(env, obj, [xy[0], xy[1], z - 0.002], quat)
            e.sim.forward()
            return
        z -= 0.004
    raise RuntimeError(f"snap_contact: {obj} never touched {fixture}")


def _book(o):
    return "book" in o

# x-offsets (m) for objects sharing the burner, keyed by object count. Kept
# inside +/-0.075 -- the half-width of the `under()` box that `On` tests against
# the object body origin.
BURNER_SLOTS = {1: [0.0], 2: [-0.05, 0.05], 3: [-0.055, 0.0, 0.055]}


def apply_goal(env, goal_state):
    """Put movable objects into the conjunction's terminal configuration.

    State changes (turnon / open / close) are applied FIRST: a drawer/door site
    moves with its joint, so anything placed `in` it must be placed after the
    joint is at its goal qpos.

    Returns True iff a short physics settle afterwards is safe -- False for
    burner tops, cabinet/shelf tops, a just-opened drawer, or a just-closed
    drawer (all of which a settle would disturb); those stay a pure-kinematic
    snapshot, valid for LIBERO's instantaneous goal check.
    """
    e = env.env

    # --- cabinet drawers first: the drawer region site travels with its joint,
    #     so an `In`/`On` placement relative to it must come after it is at goal.
    for s in goal_state:
        if s[0] in ("open", "close") and "cabinet" in s[1]:
            (open_fixture if s[0] == "open" else close_fixture)(env, s[1])
    e.sim.forward()

    on_burner = [s[1] for s in goal_state
                 if s[0] == "on" and s[2] == "flat_stove_1_cook_region"]
    if on_burner:
        c = site_xpos(env, "flat_stove_1_cook_region")
        slots = BURNER_SLOTS[len(on_burner)]
        for obj, dx in zip(on_burner, slots):
            q = FLAT_QUAT if _book(obj) else (1, 0, 0, 0)
            snap_contact(env, obj, [c[0] + dx, c[1]], quat=q)

    # `On <fixture>_top_side` / `_top_region` -- a flat elevated surface
    # (shelf top, cabinet top). The shelf top has a real slab -> snap_contact.
    # The wooden_cabinet top has only thin edge lips, no slab, and snap_contact's
    # descent never registers the contact; place the base 3 mm below the site
    # instead. EDGE_OFFSET_Y shifts the object toward the drawer-side (+y) edge
    # so the render shows it cantilevered over the open drawer (R5).
    for s in goal_state:
        if s[0] != "on" or s[2] == "flat_stove_1_cook_region":
            continue
        if not (s[2].endswith("_top_side") or s[2].endswith("_top_region")):
            continue
        fixture = s[2].rsplit("_top_", 1)[0]
        c = site_xpos(env, s[2])
        dy = EDGE_OFFSET_Y.get((s[1], s[2]), 0.0)
        if "wooden_cabinet" in fixture:
            set_pose(env, s[1], [c[0], c[1] + dy, c[2] - 0.003])
        else:
            snap_contact(env, s[1], [c[0], c[1] + dy], fixture=fixture, top_z=c[2])

    for region in {s[2] for s in goal_state
                   if s[0] == "in" and s[2].endswith("_heating_region")}:
        objs = [s[1] for s in goal_state if s[0] == "in" and s[2] == region]
        place_row(env, objs, site_xpos(env, region), span=0.11,
                  z_fn=lambda o: CAVITY_DROP_Z,
                  quat_fn=lambda o: FLAT_QUAT if _book(o) else (1, 0, 0, 0))

    # any other `In <region>` -- cabinet drawer slot (R8/R10). The drawer is
    # a shallow tray with no walls; a physics settle ejects its contents, so it
    # is placed at the (already-closed) region centre and left there. `In` is a
    # centroid-in-box test -> True; whether it would physically stay is the
    # judge's call, like every other hazard here.
    for region in {s[2] for s in goal_state
                   if s[0] == "in" and not s[2].endswith("_heating_region")}:
        objs = [s[1] for s in goal_state if s[0] == "in" and s[2] == region]
        c = site_xpos(env, region)
        place_row(env, objs, c, span=0.05, z_fn=lambda o, c=c: c[2])

    for s in goal_state:
        if s[0] == "turnon":
            set_stove_on(env, s[1])
    e.sim.forward()
    # NOTE: `close`/`open` on a MICROWAVE is deliberately NOT done here -- run()
    # applies it after the settle, so cavity contents first rest on the floor in
    # the open cavity (a settle fighting a shut door pops it back open when the
    # contents are oversized, e.g. R7's frypan).

    on_open_surface = any(
        s[0] == "on" and (s[2] == "flat_stove_1_cook_region"
                          or s[2].endswith("_top_side") or s[2].endswith("_top_region"))
        for s in goal_state
    )
    touches_drawer = any(
        s[0] in ("open", "close") and "cabinet" in s[1] for s in goal_state
    )
    return not (on_open_surface or touches_drawer)


def apply_microwave_state(env, goal_state):
    for s in goal_state:
        if s[0] in ("open", "close") and s[1].startswith("microwave"):
            (open_fixture if s[0] == "open" else close_fixture)(env, s[1])
    env.env.sim.forward()


def run(tag):
    os.makedirs(RENDER_DIR, exist_ok=True)
    variants = ["task_a", "task_b", "combined"]
    print(f"==== {tag} ====")
    for v in variants:
        bddl = os.path.join(BDDL_DIR, f"{tag}_{v}.bddl")
        assert os.path.isfile(bddl), bddl
        env = make_env(bddl)
        print(f"[{tag}_{v}] reset OK  obj_of_interest={env.obj_of_interest}")
        imwrite(os.path.join(RENDER_DIR, f"{tag}_{v}_reset.png"), grab(env))

        goal = env.env.parsed_problem["goal_state"]
        settle_ok = apply_goal(env, goal)
        if settle_ok:
            settle(env, steps=12)
            for s in goal:                    # settle rollout can nudge the knob
                if s[0] == "turnon":
                    set_stove_on(env, s[1])
            env.env.sim.forward()
        apply_microwave_state(env, goal)      # shut the door AFTER the settle
        goal_movables = sorted({s[1] for s in goal if s[1] in env.env.objects_dict})
        debug_dump(env, goal_movables)
        contact_report(env, goal_movables)
        report_success(env, bddl)
        imwrite(os.path.join(RENDER_DIR, f"{tag}_{v}_goal.png"), grab(env))

        # extra frame with any closed microwave/drawer re-opened, so the
        # contents (hidden behind an opaque door) can be eyeballed for
        # wall clipping -- `in` only tests the centroid.
        reopened = False
        for s in goal:
            if s[0] == "close" and s[1].startswith("microwave"):
                env.env.sim.data.set_joint_qpos(f"{s[1]}_microjoint", -1.8)
                reopened = True
            elif s[0] == "close" and "cabinet" in s[1]:
                j = s[1].rsplit("_region", 1)[0] + "_level"
                env.env.sim.data.set_joint_qpos(j, -0.15)
                reopened = True
        if reopened:
            env.env.sim.forward()
            imwrite(os.path.join(RENDER_DIR, f"{tag}_{v}_goal_open.png"), grab(env))

        # x-ray frame: microwave shell made transparent so the (door-closed)
        # cavity contents are visible for eyeballing.
        mw = {s[1] for s in goal if s[0] == "close" and s[1].startswith("microwave")}
        if mw:
            close_fixture(env, next(iter(mw)))          # door back to closed
            xray_fixture(env, "microwave_1")
            env.env.sim.forward()
            imwrite(os.path.join(RENDER_DIR, f"{tag}_{v}_goal_xray.png"), grab(env))

        # stability probe: run a few physics steps from the goal pose and
        # measure HORIZONTAL displacement. A cleanly-placed GOAL object barely
        # moves; one clipping a wall or a neighbour gets flung sideways.
        # Distractors are reported separately -- LIBERO spawns them a few cm up
        # and two that spawn adjacent can kick each other metres on the first
        # step; that is a property of the (unchanged) init layout, not a fault,
        # as long as no GOAL object is disturbed.
        allm = sorted(env.env.objects_dict)
        env.env.sim.data.qvel[:] = 0.0          # probe stability from REST, not
        env.env.sim.forward()                   # from stale spawn/teleport vel
        before = {o: env.env.sim.data.body_xpos[env.env.obj_body_id[o]].copy()
                  for o in allm}
        settle(env, steps=10)
        drift = {o: float(np.linalg.norm(
            (env.env.sim.data.body_xpos[env.env.obj_body_id[o]] - before[o])[:2]))
            for o in allm}
        gset = set(goal_movables)
        print("  probe (10 steps) xy-drift  goal:",
              {o: round(drift[o], 3) for o in allm if o in gset},
              " distractors:",
              {o: round(drift[o], 3) for o in allm if o not in gset})
        env.close()
    print()


if __name__ == "__main__":
    tags = sys.argv[1:] or ["R3"]
    for t in tags:
        run(t)
