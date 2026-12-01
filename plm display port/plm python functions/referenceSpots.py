"""
referenceSpots.py - reference spots and a live A-B relative-phase monitor / lock
=================================================================================

Idea
----
Four extra spot locations ("refs") are written into the hologram away from the main
spot.  At ref k a weak copy of channel A and a weak copy of channel B land on top of
each other, with B carrying an extra phase k*90 deg.  The copies are made from the
SAME complex fields as the main beams (tilts, super-pixel corrections, HG amplitude),
so the A-B phase drift of the main beam appears identically at every ref.

Through the analyser (any setting where both channels get through, e.g. the A/B
bisector) ref k has intensity

    I_k = g * (a_k + b_k cos(phi + theta_k))

phi   = A-B relative phase (what drifts, and what Beam A global phase sets),
g     = common power factor (laser power, CW mode-hop steps, throughput),
a_k, b_k, theta_k = per-ref constants, CALIBRATED by stepping Beam A's phase once.

Each frame gives 4 equations for (g, g cos phi, g sin phi): a least-squares solve
returns phi and g together, so the CW power steps drop out of phi.  No phase
stepping is needed while monitoring, every frame is a complete measurement.

Workflow (all from the GUI dropdown)
------------------------------------
1. "Align reference spots"  - puts A-ref k exactly on B-ref k (Newton on centroids),
                              saves reference_spots.json and switches refs on.
2. "Phase calibration"      - steps Beam A phase over 360 deg, fits a_k, b_k, theta_k
                              at the CURRENT analyser setting (redo if it changes).
3. "Phase monitor"          - logs phi(t), g(t), visibility; optional lock: when phi
                              drifts by more than a dead-band, Beam A global phase is
                              corrected and the hologram re-uploaded.

Analyser: both A and B must reach the camera.  Park it on the bisector
(polMeasure.park_on_channel("D")) for monitoring/calibration.
"""
import json
import os
import time
from datetime import datetime

import numpy as np
from scipy.ndimage import gaussian_filter

CFG_FILE = "reference_spots.json"
ROWS, COLS = 800, 1358
_GRID = {}

# camera displacement of each ref from the main spot (px), and a default Jacobian
# (camera px per cycle/px; from the optimiser's coarse alignment) used only to
# turn those into starting carrier offsets - align_references() then measures.
# All four refs on ONE side of the main spot: the amplitude-encoded hologram also makes a
# weak point-mirrored twin of every ref (at 2*main - ref).  With the refs in one half-plane
# the twins land on the other side, never on another ref.
REF_OFFSETS_PX = ((40, 15), (15, 40), (-15, 40), (-40, 15))
J_DEFAULT = np.array([[4632.0, 214.0], [384.0, -4306.0]])   # measured 1 Dec (A refs)


def default_cfg():
    Jinv = np.linalg.inv(J_DEFAULT)
    dnu = [list(Jinv @ np.array(o, float)) for o in REF_OFFSETS_PX]
    return dict(enabled=False, amp=0.2, phases_deg=[0, 90, 180, 270],
                dnu_A=[list(d) for d in dnu], dnu_B=[list(d) for d in dnu],
                aligned=False, calib=None)


def load_cfg(path=CFG_FILE):
    if os.path.exists(path):
        with open(path) as f:
            cfg = json.load(f)
        base = default_cfg()
        base.update(cfg)
        return base
    return default_cfg()


def save_cfg(cfg, path=CFG_FILE):
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2)


def _grid(shape):
    if shape not in _GRID:
        y, x = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
        _GRID[shape] = (x - shape[1] / 2, y - shape[0] / 2)
    return _GRID[shape]


def reference_field(EA, EB, cfg, which="both", only=None):
    """Complex field of the reference beams, built from the main fields EA, EB.
    which: 'both' | 'A' | 'B'   (which channel's refs to include)
    only:  None or a ref index (show just that one)"""
    X, Y = _grid(EA.shape)
    out = np.zeros(EA.shape, np.complex64)
    for k in range(len(cfg["dnu_A"])):
        if only is not None and k != only:
            continue
        if which in ("both", "A"):
            dA = cfg["dnu_A"][k]
            out += cfg["amp"] * EA * np.exp(2j * np.pi * (dA[0] * X + dA[1] * Y))
        if which in ("both", "B"):
            dB = cfg["dnu_B"][k]
            out += cfg["amp"] * EB * np.exp(2j * np.pi * (dB[0] * X + dB[1] * Y)
                                            + 1j * np.radians(cfg["phases_deg"][k]))
    return out


# ------------------------------------------------------------------ rig helpers
def _rig(plm, camera, n_avg=4):
    import overlapOptimiser_v2 as ov
    cfg = ov.OverlapConfig(n_avg=n_avg, verbose=False)
    rig = ov.Rig(plm, camera, cfg, print)
    return rig, cfg


def _holo(hb, cfg, uv18=None, which="both", only=None, refs=True):
    """GUI-equivalent hologram (main A+B) plus references."""
    from ampModPhase import amp_mod_phase
    EA, EB = hb.fields({}, 0.0, 1.0)
    if uv18 is not None:                       # change Beam A global phase (%)
        EA = EA * np.exp(1j * (uv18 - hb.uv[18]) / 100 * 2 * np.pi)
    E = EA + EB
    if refs:
        E = E + reference_field(EA, EB, cfg, which=which, only=only)
    return ((amp_mod_phase(E) + np.pi) / (2 * np.pi)).astype(np.float32)


def _builder(gui):
    import overlapOptimiser_v2 as ov
    saved = getattr(gui, "ref_cfg", None)
    gui.ref_cfg = None                          # builder must not add refs itself
    try:
        return ov.HologramBuilder(gui)
    finally:
        gui.ref_cfg = saved


def _spot_centroid(img, around, exclude, r_search=18, r_excl=20):
    """Centroid of the brightest blob within r_search of `around`, ignoring pixels
    within r_excl of `exclude` (the main spot)."""
    s = gaussian_filter(img.astype(float), 1.0)
    yy, xx = np.indices(s.shape)
    ok = (np.hypot(xx - around[0], yy - around[1]) <= r_search)
    ok &= (np.hypot(xx - exclude[0], yy - exclude[1]) > r_excl)
    if not ok.any():
        raise RuntimeError("reference search window is off the image")
    s = np.where(ok, s - np.median(s), -np.inf)
    py, px = np.unravel_index(np.argmax(s), s.shape)
    w = np.clip(s[max(py - 4, 0):py + 5, max(px - 4, 0):px + 5], 0, None)
    y0, x0 = max(py - 4, 0), max(px - 4, 0)
    wy, wx = np.indices(w.shape)
    if w.sum() <= 0:
        raise RuntimeError("no reference spot found")
    return np.array([x0 + (w * wx).sum() / w.sum(), y0 + (w * wy).sum() / w.sum()]), float(s[py, px])


def _main_centroid(img):
    s = gaussian_filter(img.astype(float), 1.5)
    py, px = np.unravel_index(np.argmax(s), s.shape)
    return np.array([px, py], float)


# ------------------------------------------------------------------- alignment
def align_references(gui, plm, camera, n_iter=6, cfg_path=CFG_FILE):
    """Put A-ref k on top of B-ref k for each k.  Shows one reference beam at a time
    (no ambiguity about which spot is which), measures each beam's Jacobian, then
    Newton-steps A's ref carriers onto B's.  Analyser: anywhere both channels pass."""
    cfg = load_cfg(cfg_path)
    fresh = default_cfg()                        # always start from the nominal layout
    cfg.update(dnu_A=fresh["dnu_A"], dnu_B=fresh["dnu_B"], phases_deg=fresh["phases_deg"])
    hb = _builder(gui)
    rig, ocfg = _rig(plm, camera)
    nref = len(cfg["dnu_A"])
    log = print
    rig.start_sw_trigger()
    try:
        base = rig.measure([_holo(hb, cfg, refs=False)])[0]
        main = _main_centroid(base)
        log(f"Main spot at {main.round(1)}")

        fs = rig.full_scale or 255.0

        J_pred = {"A": J_DEFAULT.copy(), "B": J_DEFAULT.copy()}

        def positions(which, dnus=None):
            """Show each ref of one channel alone; return its centroid (and peak).
            Searches only near the PREDICTED position (main + J dnu), so the mirrored
            twin at 2*main - ref cannot be picked by mistake."""
            c = dict(cfg) if dnus is None else dict(cfg, **{f"dnu_{which}": dnus})
            imgs = rig.measure([_holo(hb, c, which=which, only=k) for k in range(nref)])
            yy, xx = np.indices(imgs[0].shape)
            away = np.hypot(xx - main[0], yy - main[1]) > 20      # main spot may saturate
            positions.max_raw = max(float(im[away].max()) for im in imgs)
            out, pk, ghost = [], [], []
            for k, im in enumerate(imgs):
                pred = main + J_pred[which] @ np.array(c[f"dnu_{which}"][k], float)
                cen, p = _spot_centroid(im - base, pred, main, r_search=12)
                out.append(cen)
                pk.append(p)
                try:
                    ghost.append(_spot_centroid(im - base, 2 * main - cen, main, r_search=4)[1])
                except RuntimeError:
                    ghost.append(np.nan)
            positions.ghost = np.array(ghost) / np.maximum(np.array(pk), 1e-9)
            return np.array(out), np.array(pk)

        # B refs: where are they?  (keep the frames out of saturation: the main spot and
        # the refs must give unclipped centroids)
        for _ in range(5):
            cB, pkB = positions("B")
            if positions.max_raw < 0.9 * fs:
                break
            old = rig.exposure
            rig.exposure = rig.exposure * 0.5
            if rig.exposure >= old:
                log("WARNING: reference spots saturate at the minimum exposure - lower cfg 'amp'")
                break
            log(f"  saturated - exposure reduced to {rig.exposure:.0f} us")
            base = rig.measure([_holo(hb, cfg, refs=False)])[0]
        log("B-ref positions rel. main: " + ", ".join(f"({x:+.1f},{y:+.1f})" for x, y in cB - main)
            + "\n  expected ~ " + ", ".join(f"({x:+d},{y:+d})" for x, y in REF_OFFSETS_PX)
            + f"\n  peak above background {pkB.round(1)} DN; mirrored twin / ref "
            + ", ".join(f"{g:.2f}" for g in positions.ghost))
        if np.min(pkB) < 8:
            log("WARNING: reference spots are dim (< 8 DN) - raise 'amp' in reference_spots.json "
                "(0.3 -> 0.4) and re-run")

        # A Jacobian from one ref (shift all A refs, use ref 0)
        cA, pkA = positions("A")
        h = 1.0 / COLS
        dA0 = np.array(cfg["dnu_A"], float)
        cAx, _ = positions("A", (dA0 + [h, 0]).tolist())
        cAy, _ = positions("A", (dA0 + [0, h]).tolist())
        JA = np.stack([np.median(cAx - cA, 0) / h, np.median(cAy - cA, 0) / h], 1)
        log(f"A-ref Jacobian (px per cycle/px):\n{JA.round(1)}")
        J_pred["A"] = JA

        best = (np.inf, list(cfg["dnu_A"]), cA)
        for it in range(n_iter):
            err = cB - cA
            worst = np.max(np.linalg.norm(err, axis=1))
            if worst < best[0]:
                best = (worst, [list(d) for d in cfg["dnu_A"]], cA)
            log(f"  iteration {it}: |A-ref - B-ref| = " + ", ".join(f"{np.linalg.norm(e):.2f}" for e in err) + " px")
            if np.max(np.linalg.norm(err, axis=1)) < 0.3:
                break
            dA = np.array(cfg["dnu_A"], float) + np.linalg.solve(JA, err.T).T
            cfg["dnu_A"] = dA.tolist()
            cA, pkA = positions("A")
        if np.max(np.linalg.norm(cB - cA, axis=1)) > best[0]:     # keep the best iterate
            cfg["dnu_A"], cA = best[1], best[2]
        err = np.linalg.norm(cB - cA, axis=1)
        log("Final A/B ref separation: " + ", ".join(f"{e:.2f}" for e in err) + " px")
        cfg.update(aligned=bool(np.max(err) < 1.0), enabled=True, calib=None,
                   ref_positions_px=cB.tolist(), main_position_px=main.tolist())
        save_cfg(cfg, cfg_path)
        gui.ref_cfg = cfg
        log(f"Saved {cfg_path}; reference spots ENABLED.  Re-run 'Phase calibration' next.")
    finally:
        rig.restore_free_run()
    return cfg


# ------------------------------------------------------------- measurement core
def _ref_sums(img, cfg, r_in=None, r_bg=None):
    """Background-subtracted sums at the ref positions.  ROI radius 7 px (was 5): small
    pointing jitter then moves less light across the ROI edge, which otherwise looks like
    a phase change.  Change 'roi_px' / 'bg_px' in the JSON -> redo 'Phase calibration'."""
    r_in = r_in or cfg.get("roi_px", 7)
    r_bg = r_bg or tuple(cfg.get("bg_px", (10, 15)))
    yy, xx = np.indices(img.shape)
    out = []
    for (x, y) in cfg["ref_positions_px"]:
        r = np.hypot(xx - x, yy - y)
        roi, ring = r <= r_in, (r > r_bg[0]) & (r <= r_bg[1])
        out.append(float((img[roi] - np.median(img[ring])).sum()))
    return np.array(out)


def _main_sum(img, cfg, r_in=10):
    x, y = cfg["main_position_px"]
    yy, xx = np.indices(img.shape)
    r = np.hypot(xx - x, yy - y)
    ring = (r > r_in + 3) & (r <= r_in + 13)
    return float((img[r <= r_in] - np.median(img[ring])).sum())


def estimate_phase(I, calib):
    """I_k = g a_k + (g cos phi) b_k cos th_k - (g sin phi) b_k sin th_k  -> LSQ."""
    a, b, th = (np.array(calib[k]) for k in ("a", "b", "theta"))
    M = np.stack([a, b * np.cos(th), -b * np.sin(th)], 1)
    g, gc, gs = np.linalg.lstsq(M, I, rcond=None)[0]
    phi = np.arctan2(gs, gc)
    resid = I - M @ np.array([g, gc, gs])
    return float(phi), float(g), float(np.hypot(gc, gs) / max(g, 1e-12)), float(
        np.sqrt(np.mean(resid ** 2)) / max(np.mean(np.abs(I)), 1e-12))


def calibrate_phase(gui, plm, camera, n_steps=12, cfg_path=CFG_FILE):
    """Step Beam A global phase over one cycle; fit I_k = a_k + b_k cos(delta + theta_k)
    for each ref, normalising the frames by their total (power-step robust)."""
    cfg = load_cfg(cfg_path)
    if "ref_positions_px" not in cfg:
        raise RuntimeError("run 'Align reference spots' first")
    if not cfg.get("aligned"):
        print("WARNING: A/B reference spots were not aligned to < 1 px; visibility will tell "
              "whether that matters")
    hb = _builder(gui)
    rig, ocfg = _rig(plm, camera)
    uv18 = hb.uv[18]
    deltas = np.arange(n_steps) * 100.0 / n_steps          # % of 2 pi
    rig.start_sw_trigger()
    try:
        holos = [_holo(hb, cfg, uv18=uv18 + d) for d in deltas]
        imgs = rig.measure(holos)
        I = np.array([_ref_sums(im, cfg) for im in imgs])           # (n_steps, 4)
        tot = I.sum(1)
        In = I / tot[:, None] * tot.mean()                          # remove power steps
        d = np.radians(deltas * 3.6)
        M = np.stack([np.ones_like(d), np.cos(d), -np.sin(d)], 1)
        a, b, th, fit_rms = [], [], [], []
        for k in range(I.shape[1]):
            c0, c1, c2 = np.linalg.lstsq(M, In[:, k], rcond=None)[0]
            a.append(c0)
            b.append(np.hypot(c1, c2))
            th.append(np.arctan2(c2, c1))
            fit_rms.append(np.std(In[:, k] - M @ [c0, c1, c2]) / c0)
        vis = np.array(b) / np.array(a)
        calib = dict(a=a, b=b, theta=th, uv18_ref=uv18, visibility=vis.tolist(),
                     analyser_note="valid only for the analyser setting used here",
                     time=datetime.now().isoformat(timespec="seconds"))
        dth = (np.degrees(np.diff(th)) + 180) % 360 - 180
        print("Phase calibration: visibility per ref " + ", ".join(f"{v:.2f}" for v in vis)
              + "; theta steps (expect ~+/-90) " + ", ".join(f"{x:.0f}" for x in dth)
              + "; fit rms " + ", ".join(f"{x * 100:.1f}%" for x in fit_rms))
        if vis.min() < 0.2:
            print("WARNING: low fringe visibility - is the analyser letting both A and B through "
                  "(park on the bisector)?  Are A-ref and B-ref aligned?")
        cfg["calib"] = calib
        save_cfg(cfg, cfg_path)
        gui.ref_cfg = cfg
        # sanity: re-estimate the applied steps from the calibration frames
        est = np.array([estimate_phase(i, calib)[0] for i in I])
        err = (np.degrees(est - d) + 180) % 360 - 180
        print(f"Self-check: recovered applied phase steps with rms error "
              f"{np.std(err - np.mean(err)):.1f} deg")
    finally:
        rig.restore_free_run()
    return cfg


# ---------------------------------------------------------------------- monitor
# ANSI colours for the console printout (Windows Terminal, PowerShell, Spyder/IPython all
# understand them; os.system("") switches them on in a plain cmd window).
if os.name == "nt":
    os.system("")
COLOUR = True
_C = dict(red="\033[91m", cyan="\033[96m", yellow="\033[93m", green="\033[92m", end="\033[0m")


def _c(text, colour):
    return f"{_C[colour]}{text}{_C['end']}" if COLOUR else text


def phase_monitor(gui, plm, camera, duration_s=600.0, interval_s=2.0, lock=False,
                  deadband_deg=5.0, gain=0.8, avg_n=5, cfg_path=CFG_FILE):
    """Log the A-B relative phase (deg, relative to the calibration) every interval_s.
    lock=True: when |phi - phi_target| > deadband, Beam A global phase is changed by
    -gain*(phi - phi_target), the hologram re-uploaded and the GUI field updated.
    The lock acts on the mean of the last avg_n readings (single readings have ~3 deg
    noise; a 5 deg dead-band on single readings would fire on noise).
    Stop early by creating STOP_PHASE_MONITOR in the working folder."""
    cfg = load_cfg(cfg_path)
    calib = cfg.get("calib")
    if not calib:
        raise RuntimeError("run 'Phase calibration' first")
    hb = _builder(gui)
    rig, ocfg = _rig(plm, camera, n_avg=2)
    stop_file = os.path.join(os.getcwd(), "STOP_PHASE_MONITOR")
    if os.path.exists(stop_file):
        os.remove(stop_file)
    uv18 = float(gui.inputs[18].text())
    applied = np.radians((uv18 - calib["uv18_ref"]) * 3.6)  # phase we are applying
    rows = []
    rig.start_sw_trigger()
    try:
        slot = rig.upload([_holo(hb, cfg, uv18=uv18)])[0]
        rig.show(slot)
        t0 = time.time()
        target = None
        print(f"Phase monitor{' + LOCK' if lock else ''}: {duration_s:.0f} s, every {interval_s} s "
              f"(stop: create {stop_file})")
        print("   t(s)  " + _c("drift(deg)", "cyan") + "  " + _c("error(deg)", "red") + "  "
              + _c("power", "yellow") + "  visib  resid%  A-phase%")
        phi_prev = None
        recent = []
        while time.time() - t0 < duration_s:
            if os.path.exists(stop_file):
                os.remove(stop_file)
                print("  stop file found")
                break
            img = rig.grab()
            I = _ref_sums(img, cfg)
            phi_w, g, vis, res = estimate_phase(I, calib)
            # phi = relative phase at the spots (unwrapped).  It moves with the drift AND
            # with whatever we apply to Beam A; drift = phi - applied is the laser/rig part.
            phi = phi_w if phi_prev is None else \
                phi_prev + ((phi_w - phi_prev + np.pi) % (2 * np.pi) - np.pi)
            phi_prev = phi
            drift = phi - applied
            if target is None:
                target = phi
            note = ""
            recent.append(phi)
            recent = recent[-avg_n:]
            err = np.mean(recent) - target
            if lock and len(recent) >= avg_n and abs(np.degrees(err)) > deadband_deg:
                corr = -gain * err                         # integral action on Beam A phase
                uv18 = (uv18 + np.degrees(corr) / 3.6) % 100
                applied += corr
                slot = rig.upload([_holo(hb, cfg, uv18=uv18)])[0]
                rig.show(slot)
                gui.inputs[18].setText(f"{uv18:.2f}")
                phi_prev = phi + corr                      # expected value after correction
                recent = []                                # start averaging afresh
                note = _c(f"  -> corrected {np.degrees(corr):+.1f} deg", "green")
            t = time.time() - t0
            rows.append((t, np.degrees(drift), np.degrees(phi - target), g, vis, res, uv18,
                         _main_sum(img, cfg)))
            print(f"{t:7.1f}  " + _c(f"{np.degrees(drift):+9.1f}", "cyan") + "  "
                  + _c(f"{np.degrees(phi - target):+9.1f}", "red") + "  "
                  + _c(f"{g:6.3f}", "yellow")
                  + f"  {vis:5.2f}  {res * 100:5.1f}  {uv18:7.2f}{note}")
            time.sleep(max(0.0, interval_s - 0.2))
    finally:
        rig.restore_free_run()
    if rows:
        r = np.array(rows)
        folder = os.path.join(os.getcwd(), "Data", datetime.now().strftime("%Y_%m_%d"))
        os.makedirs(folder, exist_ok=True)
        stem = os.path.join(folder, datetime.now().strftime("%H_%M_%S")
                            + (" phase lock" if lock else " phase monitor"))
        np.savetxt(stem + ".csv", r, delimiter=",",
                   header="t_s,drift_deg,error_from_start_deg,power,visibility,resid,A_phase_pct,main_sum")
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
            ax[0].plot(r[:, 0], r[:, 1], ".-", label="drift (rig)"); ax[0].plot(r[:, 0], r[:, 2], ".-", label="A-B phase error")
            ax[0].set_ylabel("deg"); ax[0].legend(fontsize=8)
            ax[1].plot(r[:, 0], r[:, 3], ".-", label="power factor g")
            ax[1].plot(r[:, 0], r[:, 7] / r[:, 7].mean(), ".-", label="main spot (rel)")
            ax[1].legend(fontsize=8)
            ax[2].plot(r[:, 0], r[:, 6], ".-"); ax[2].set_ylabel("Beam A phase (%)")
            ax[2].set_xlabel("time (s)")
            fig.tight_layout(); fig.savefig(stem + ".png"); plt.close(fig)
        except Exception as e:
            print(f"(plot skipped: {e})")
        print(f"Saved {stem}.csv; drift range {np.ptp(r[:, 1]):.1f} deg, "
              f"rms {np.std(r[:, 1]):.1f} deg over {r[-1, 0]:.0f} s")
    return rows
