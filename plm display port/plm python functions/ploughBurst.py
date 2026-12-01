"""
ploughBurst.py - hardware-timed Stokes measurement of a multi-spot ("plough") pattern,
normalised frame-by-frame for the CW laser's power steps.
======================================================================================

Each PLM frame (24 sub-holograms, 1.44 kHz) cycles     plough | A-only | B-only | refs
and the camera grabs one frame per sub-hologram (PLM trigger on Line 1).

  plough  : every spot = A + B with the amplitudes/phases that give the target state
  A-only  : every spot, channel A only   } same in every pattern: per-spot laser power,
  B-only  : every spot, channel B only   } 0.7 ms either side of the plough frame
  refs    : GUI base beams + the 4 reference spots (A-B phase, referenceSpots.py)

For each analyser setting: move the ELL14s, then one burst per pattern (default 400
frames = 100 cycles, 0.28 s).  Frames are sorted by pattern from their content.

Normalisation, per spot i, setting s, cycle c:
    A_isc = g T_A,s alpha_i,   B_isc = g T_B,s beta_i    (T from analyser_cal.json)
    g_isc = (A_isc + B_isc) / (T_A,s + r_i T_B,s),  r_i = beta_i/alpha_i (from the data)
    I_is  = sum_c I_isc / sum_c g_isc          -> Stokes fit per spot
Raw (un-normalised) Stokes are computed too, so the improvement is visible.

Four patterns (like the paper figure), states given in the channel frame
(A = 0 deg, B = 90 deg):
    1 "all A"       every spot linear along A
    2 "all B"       every spot linear along B
    3 "+/-45"       alternating +45 / -45 linear
    4 "mixture"     linear at several azimuths + right and left circular

Two GUI actions (button "Plough burst"):
  "Calibrate plough"  - spot positions (one spot at a time), per-spot B/A power ratio r_i,
                        and per-spot A-B phase offset delta0_i (A phase stepped, analyser on
                        the A/B bisector).  Saved to plough_cal.json.  Redo if the plough
                        file, tilts or super-pixel corrections change.
  "Run plough burst"  - phase check (bisector) -> 4 patterns x all analyser settings ->
                        phase check -> analysis, figure and files in Data/<date>/.
"""
import json
import os
import time
from datetime import datetime

import numpy as np

ROWS, COLS = 800, 1358
CAL_FILE = "plough_cal.json"
SLOTS = dict(patterns=(40, 41, 42, 43, 46, 47, 48, 49), refs=44, blank=45)

# target states: ("lin", azimuth_deg rel. A)  or  ("circ", +1 right / -1 left)
PATTERNS = {
    "all A": lambda n: [("lin", 0.0)] * n,
    "all B": lambda n: [("lin", 90.0)] * n,
    "+/-45": lambda n: [("lin", 45.0 if i % 2 == 0 else -45.0) for i in range(n)],
    "mixture": lambda n: [MIXTURE[i % len(MIXTURE)] for i in range(n)],
    "alt circ": lambda n: [("circ", +1 if i % 2 == 0 else -1) for i in range(n)],
}
CIRC_COLOUR_DEG = 15.0          # figure: ellipses with |chi| above this are coloured by handedness

# Spot i takes the state of list entry STATE_ORDER[i] (0-based).  Spots 3 and 5 sit close
# together, so spots 4 and 5 swap states: neighbours then differ in the alternating patterns.
STATE_ORDER = (0, 1, 2, 4, 3, 5, 6)


def pattern_targets(name, n):
    base = PATTERNS[name](n)
    order = list(STATE_ORDER) + list(range(len(STATE_ORDER), n))
    return [base[order[i]] for i in range(n)]
MIXTURE = [("lin", 0.0), ("lin", 60.0), ("circ", +1), ("lin", -60.0), ("lin", 30.0),
           ("circ", -1), ("lin", -30.0)]

# B-carrier -> camera Jacobian (px per cycle/PLM-px), from the overlap optimiser (1 Dec)
J_B = np.array([[4526.0, 217.0], [1020.0, -4239.0]])

CFG = dict(width=144, height=92, exposure_us=200.0, max_exposure_us=500.0, frames_per_burst=400,
           lp_offsets=(0, 45, 90, 135), qwp_angles=tuple(range(0, 180, 30)),
           spot_roi_px=5, ref_settle_s=0.25, n_phase_steps=12)


# =============================================================== plough file + fields
def load_plough(path):
    """Spot parameters from a multibeam spreadsheet.  Read by LABEL (column A beam name,
    B spot number, C parameter name, D value), so extra rows (e.g. HG rows) and blank
    separators of any length are fine."""
    import pandas as pd
    df = pd.read_excel(path, header=None)
    key = {("Beam A", "Grating period X"): "Ax", ("Beam A", "Grating period Y"): "Ay",
           ("Beam B", "Grating period X"): "Bx", ("Beam B", "Grating period Y"): "By",
           ("Beam A", "Relative phase"): "phA", ("Beam B", "Relative phase"): "phB",
           ("Beam", "Global phase"): "glob_ph", ("Beam A", "Relative amplitude"): "aA",
           ("Beam B", "Relative amplitude"): "aB", ("Beam", "Global amplitude"): "g"}
    spots = {}
    for _, row in df.iterrows():
        if row.shape[0] < 4 or pd.isna(row.iloc[3]) or pd.isna(row.iloc[2]):
            continue
        try:
            n = int(float(row.iloc[1]))
        except (TypeError, ValueError):
            continue                                   # e.g. HG rows ("HG10")
        beam, label = str(row.iloc[0]).strip(), str(row.iloc[2]).strip()
        for (b, lab), k in key.items():
            if beam == b and label.startswith(lab):
                spots.setdefault(n, {})[k] = float(row.iloc[3])
    out = []
    for n in sorted(spots):
        s = spots[n]
        missing = [k for k in key.values() if k not in s]
        if missing:
            raise RuntimeError(f"spot {n} in {path} is missing {missing}")
        if min(abs(s["Ax"]), abs(s["Ay"]), abs(s["Bx"]), abs(s["By"])) < 1e-6:
            raise RuntimeError(f"spot {n}: a grating period is zero")
        out.append(dict(s, n=n))
    if not out:
        raise RuntimeError(f"no spots found in {path}")
    print(f"  read {len(out)} spots (numbers {[s['n'] for s in out]}) from {os.path.basename(path)}")
    return out


def _write_corrected(path, spots):
    """Copy of the spreadsheet with the aligned B grating periods (original untouched)."""
    try:
        from openpyxl import load_workbook
        wb = load_workbook(path)
        ws = wb.active
        by_n = {s["n"]: s for s in spots}
        for row in ws.iter_rows(min_row=1):
            if len(row) < 4:
                continue
            beam, num, label = row[0].value, row[1].value, row[2].value
            try:
                num = int(float(num))
            except (TypeError, ValueError):
                continue
            if str(beam).strip() == "Beam B" and num in by_n and label:
                if str(label).startswith("Grating period X"):
                    row[3].value = float(by_n[num]["Bx"])
                elif str(label).startswith("Grating period Y"):
                    row[3].value = float(by_n[num]["By"])
        stem = os.path.splitext(path)[0]
        out = (stem if stem.endswith("_Baligned") else stem + "_Baligned") + ".xlsx"
        wb.save(out)
        print(f"  wrote {out}")
    except Exception as e:
        print(f"  (could not write corrected spreadsheet: {e})")


def _gui_values(gui):
    return [float(b.text()) for b in gui.inputs]


def spot_fields(gui, spots):
    """Unit-amplitude complex fields (tilt, super-pixel correction, HG) of each spot's
    A and B channel - built exactly like load_multibeam_data, without the relative
    amplitudes/phases (those come from the design)."""
    from generatePhaseTilt import generate_phase_tilt
    from HGMode import HG_mode
    uv = _gui_values(gui)
    hpA, haA = HG_mode(COLS, ROWS, uv[4], uv[5], uv[8], uv[9], uv[12], uv[13])
    hpB, haB = HG_mode(COLS, ROWS, uv[6], uv[7], uv[10], uv[11], uv[14], uv[15])
    bs = gui.button_states
    EA, EB = [], []
    for s in spots:
        tA = generate_phase_tilt(ROWS, COLS, s["Ax"], s["Ay"], bs[0], bs[1])
        tB = generate_phase_tilt(ROWS, COLS, s["Bx"], s["By"], bs[2], bs[3])
        gp = s["glob_ph"] / 100 * 2 * np.pi
        EA.append((haA * np.exp(1j * (tA - gui.beam_A_correction_data + hpA + gp))).astype(np.complex64))
        EB.append((haB * np.exp(1j * (tB - gui.beam_B_correction_data + hpB + gp))).astype(np.complex64))
    return EA, EB


def design(targets, r, delta0):
    """Hologram amplitudes/phases realising each target state.
    Channel frame: E = cos(t) e_A + sin(t) e^{i eta} e_B, e_B on the side of A where the
    bisector calibration put "+45".  Linear at azimuth t: eta = 0 (t may be negative).
    Circular: t = 45 deg, eta = -/+90 deg for chi = +/-45 (polMeasure's S3 sign).
    r_i = P_B/P_A for equal hologram amplitudes -> B amplitude scaled by 1/sqrt(r_i).
    delta0_i = A-minus-B hologram phase (rad) at which A and B are in phase on the camera.
    Returns list of (aA, aB, phA_rad, phB_rad), amplitudes normalised to max 1 per spot."""
    out = []
    for (kind, v), ri, d0 in zip(targets, r, delta0):
        if kind == "lin":
            t, eta = np.radians(v), 0.0
        else:
            # sign chosen so that "circ +1" gives chi = +45 in polMeasure's S3 convention
            t, eta = np.pi / 4, -np.sign(v) * np.pi / 2
        aA, aB = np.cos(t), np.sin(t) / np.sqrt(ri)
        if aB < 0:                     # negative amplitude = extra pi on B
            aB, eta = -aB, eta + np.pi
        if aA < 0:
            aA, eta = -aA, eta + np.pi
        m = max(abs(aA), abs(aB))
        out.append((aA / m, aB / m, d0 - eta, 0.0))
    return out


def hologram(EA, EB, spots, coeffs, extra_A_phase=0.0):
    """PLM phase map (0..1) for the spots with (aA, aB, phA, phB) per spot."""
    from ampModPhase import amp_mod_phase
    E = np.zeros((ROWS, COLS), np.complex64)
    for ea, eb, s, (aA, aB, pA, pB) in zip(EA, EB, spots, coeffs):
        if s["g"] == 0:
            continue
        if aA:
            E += s["g"] * aA * np.exp(1j * (pA + extra_A_phase)) * ea
        if aB:
            E += s["g"] * aB * np.exp(1j * pB) * eb
    return ((amp_mod_phase(E) + np.pi) / (2 * np.pi)).astype(np.float32)


def only(n, which):
    return [(1.0, 0.0, 0.0, 0.0) if which == "A" else (0.0, 1.0, 0.0, 0.0)] * n


# =============================================================== analyser helpers
def channel_T(cal, P_deg, Q_deg):
    """Transmission of channels A and B (unit power) through analyser setting(s)."""
    from polMeasure import analyser_rows
    th0, dl = np.radians(cal["theta0_deg"]), np.radians(cal["delta_deg"])
    rows = analyser_rows(np.radians(np.atleast_1d(P_deg)), np.radians(np.atleast_1d(Q_deg)), th0, dl)
    out = []
    for key, ck in (("psiQ_A_deg", "chi_A_deg"), ("psiQ_B_deg", "chi_B_deg")):
        phi = np.radians(cal[key] - cal["theta0_deg"])          # stage-frame azimuth
        chi = np.radians(cal.get(ck, 0.0))                       # channel ellipticity (if known)
        out.append(rows @ np.array([1, np.cos(2 * chi) * np.cos(2 * phi),
                                    np.cos(2 * chi) * np.sin(2 * phi), np.sin(2 * chi)]))
    return out[0], out[1]


def stokes_from(I, P_deg, Q_deg, cal):
    """Least-squares Stokes (stage frame) from intensities at settings; returns dict with
    azimuth rel. channel A, chi, DOP."""
    from polMeasure import analyser_rows
    th0, dl = np.radians(cal["theta0_deg"]), np.radians(cal["delta_deg"])
    A = analyser_rows(np.radians(P_deg), np.radians(Q_deg), th0, dl)
    S, res, *_ = np.linalg.lstsq(A, I, rcond=None)
    L = np.sqrt(S[1] ** 2 + S[2] ** 2 + S[3] ** 2)
    ref_az = cal["theta0_deg"] - cal["psiQ_A_deg"]
    az = (0.5 * np.degrees(np.arctan2(S[2], S[1])) + ref_az + 90) % 180 - 90
    chi = 0.5 * np.degrees(np.arcsin(np.clip(S[3] / max(L, 1e-12), -1, 1)))
    rms = float(np.sqrt(np.mean((A @ S - I) ** 2)) / max(np.mean(np.abs(I)), 1e-12))
    return dict(S=S.tolist(), azimuth=float(az), chi=float(chi), dop=float(L / max(S[0], 1e-12)),
                fit_rms=rms)


def target_state(t):
    kind, v = t
    return (float(v), 0.0) if kind == "lin" else (np.nan, 45.0 * np.sign(v))


# =============================================================== camera: hardware burst
def _configure_hw(camera, width, height, ox, oy, exposure_us):
    if camera.IsGrabbing():
        camera.StopGrabbing()
    camera.TriggerMode.SetValue("Off")
    camera.OffsetX.SetValue(0)
    camera.OffsetY.SetValue(0)
    camera.Width.SetValue(int(width))
    camera.Height.SetValue(int(height))
    camera.OffsetX.SetValue(int(ox))
    camera.OffsetY.SetValue(int(oy))
    try:                                          # no acquisition-start trigger needed
        camera.TriggerSelector.SetValue("AcquisitionStart")
        camera.TriggerMode.SetValue("Off")
    except Exception:
        pass
    camera.TriggerSelector.SetValue("FrameStart")
    camera.TriggerSource.SetValue("Line1")         # PLM trigger, one per sub-hologram
    camera.TriggerActivation.SetValue("RisingEdge")
    camera.TriggerMode.SetValue("On")
    camera.ExposureTimeAbs.SetValue(float(exposure_us))
    camera.MaxNumBuffer.Value = 50


def _burst(camera, n):
    """Grab n PLM-triggered frames; returns (frames uint8 (n,H,W), block ids)."""
    from pypylon import pylon
    frames, ids = [], []
    camera.StartGrabbingMax(n)
    try:
        while camera.IsGrabbing():
            r = camera.RetrieveResult(1000, pylon.TimeoutHandling_ThrowException)
            try:
                if r.GrabSucceeded():
                    frames.append(r.Array.copy())
                    ids.append(int(r.BlockID))
            finally:
                r.Release()
    finally:
        if camera.IsGrabbing():
            camera.StopGrabbing()
    ids = np.array(ids)
    gaps = int(np.sum(np.diff(ids) - 1)) if len(ids) > 1 else 0
    if gaps:
        print(f"  WARNING: {gaps} frame(s) lost in this burst (BlockID gaps) - handled by BlockID")
    return np.stack(frames), ids


def _auto_exposure(camera, plm, pol, qwp, acal, names, cfg, spot_masks, W, H, ox, oy,
                   target=225.0, n=96):
    anym = np.zeros((H, W), bool)
    for m in spot_masks:
        anym |= m
    th0 = acal["theta0_deg"]
    passes = []
    for key in ("psiQ_A_deg", "psiQ_B_deg"):                 # polariser on the channel, QWP parallel
        P = (acal[key] - th0) % 180
        passes.append((P, P + th0))
    expo = float(cfg["exposure_us"])
    try:
        emin = float(camera.ExposureTimeAbs.Min)
    except Exception:
        emin = 80.0
    for attempt in range(6):
        camera.ExposureTimeAbs.SetValue(expo)
        peaks, single = {}, 0.0
        for P, Q in passes:
            pol.move_abs(P)
            qwp.move_abs(Q)
            for nm, slot in zip(names, SLOTS["patterns"]):
                _show(plm, slot, cfg["ref_settle_s"])
                fr, ids = _burst(camera, n)
                k = (ids - ids[0]) % 4
                for ph in range(4):
                    v = np.percentile(fr[k == ph][:, anym].max(1), 95)   # ignore odd frames
                    peaks[(nm, ph)] = peaks.get((nm, ph), 0.0) + float(v)
                    single = max(single, float(v))
        worst = max(peaks.values())
        if single >= 250:
            if expo <= emin * 1.01:
                break
            expo = max(expo * 0.4, emin)
            print(f"  auto-exposure: saturated, trying {expo:.0f} us")
            continue
        new = expo * target / worst
        if new < emin:
            print(f"  auto-exposure: needs {new:.0f} us but the camera minimum is {emin:.0f} us - "
                  f"the brightest settings will saturate by ~{emin / new:.1f}x: add an ND filter "
                  f"of OD ~{np.log10(emin / new) + 0.1:.1f}")
        new = max(min(new, float(cfg.get("max_exposure_us", 500))), emin)
        print(f"  auto-exposure: worst-case spot peak {worst:.0f} DN at {expo:.0f} us -> using {new:.0f} us")
        camera.ExposureTimeAbs.SetValue(new)
        return new
    print(f"  auto-exposure: still saturated at the minimum {expo:.0f} us - add an ND filter (OD ~0.5)")
    camera.ExposureTimeAbs.SetValue(expo)
    return expo


def _show(plm, slot, settle):
    plm.set_frame(int(slot))
    time.sleep(settle)
    plm.play()
    plm.play()


def _upload24(plm, holos):
    """holos: list of 2D maps, cycled into the 24 sub-holograms."""
    frame = np.empty((24, ROWS, COLS), np.float32)
    for j in range(24):
        frame[j] = holos[j % len(holos)]
    return frame


def _crop_offsets(points, width, height, camera=None, sensor=(640, 480)):
    pts = np.asarray(points, float)
    c = (pts.min(0) + pts.max(0)) / 2
    ox = int(round(c[0] - width / 2))
    oy = int(round(c[1] - height / 2))
    incx, incy = 16, 2
    try:
        incx, incy = int(camera.OffsetX.Inc), int(camera.OffsetY.Inc)
        sensor = (int(camera.WidthMax.Value), int(camera.HeightMax.Value))
    except Exception:
        pass
    ox = max(0, min(ox, sensor[0] - width)) // incx * incx
    oy = max(0, min(oy, sensor[1] - height)) // incy * incy
    return ox, oy


# =============================================================== frame sorting / ROI sums
def _centroid_sub(img, w=4):
    """Sub-pixel centroid: background-subtracted, weighted over a (2w+1)^2 window around
    the smoothed maximum."""
    from scipy.ndimage import gaussian_filter
    s = gaussian_filter(img.astype(float), 1.0)
    py, px = np.unravel_index(np.argmax(s), s.shape)
    y0, x0 = max(py - w, 0), max(px - w, 0)
    win = img[y0:py + w + 1, x0:px + w + 1].astype(float)
    win = np.clip(win - np.median(img), 0, None)
    yy, xx = np.indices(win.shape)
    tot = max(win.sum(), 1e-9)
    return np.array([x0 + (win * xx).sum() / tot, y0 + (win * yy).sum() / tot])


def _centroid_local(img, p, w=6):
    """Background-subtracted centroid in a (2w+1)^2 window around p (two passes)."""
    c = np.asarray(p, float)
    for _ in range(2):
        x0, y0 = int(round(c[0])) - w, int(round(c[1])) - w
        xs, ys = slice(max(x0, 0), x0 + 2 * w + 1), slice(max(y0, 0), y0 + 2 * w + 1)
        win = img[ys, xs].astype(float)
        win = np.clip(win - np.median(img), 0, None)
        if win.sum() <= 0:
            return np.asarray(p, float)
        yy, xx = np.indices(win.shape)
        c = np.array([xs.start + (win * xx).sum() / win.sum(), ys.start + (win * yy).sum() / win.sum()])
    return c


def _spot_sums(img, pos, r=None, ring=(8, 13)):
    """Per-spot sums with a local ring background (median of an annulus)."""
    r = r or CFG["spot_roi_px"] + 1
    yy, xx = np.indices(img.shape)
    out = []
    for x, y in pos:
        d = np.hypot(xx - x, yy - y)
        out.append(float((img[d <= r] - np.median(img[(d > ring[0]) & (d <= ring[1])])).sum()))
    return np.array(out)


def _spot_peaks(img, pos, r=3):
    yy, xx = np.indices(img.shape)
    out = []
    for x, y in pos:
        d = np.hypot(xx - x, yy - y)
        out.append(float(img[d <= r].max() - np.median(img[(d > 8) & (d <= 13)])))
    return np.array(out)


def _masks(points, shape, r):
    yy, xx = np.indices(shape)
    return [np.hypot(xx - x, yy - y) <= r for x, y in points]


def sort_and_sum(frames, ids, dark, spot_masks, marker_masks=None):
    """Return per-cycle ROI sums dict(P, A, B) (ncyc, nspot), the sub-hologram phase used
    and mean dark-subtracted images per type.  Display order per cycle: P, A, B, marker.
    The marker frame (one A spot + one B spot away from the plough) is identified as the
    phase with the most light OUTSIDE the plough-spot ROIs - at any analyser setting at
    least one of its two spots gets through (A and B are orthogonal), and the other three
    frames put (almost) nothing outside the spots."""
    f = frames.astype(np.float32) - dark[None]
    anym = np.zeros(spot_masks[0].shape, bool)
    for m in spot_masks:
        anym |= m
    # per-frame LOCAL background: median of a ring around each spot (excluding other
    # spots).  Stray light that differs between the blank (dark) hologram and the real
    # ones would otherwise bias S0, which shows up as DOP > 1 on dim data.
    yy, xx = np.indices(anym.shape)
    S = []
    for m in spot_masks:
        cy, cx = yy[m].mean(), xx[m].mean()
        d = np.hypot(xx - cx, yy - cy)
        ring = (d > 7) & (d <= 11) & ~anym
        if ring.sum() < 10:
            ring = (d > 7) & (d <= 14) & ~anym
        bg = np.median(f[:, ring], axis=1) if ring.any() else np.zeros(len(f))
        S.append(f[:, m].sum(1) - bg * m.sum())
    S = np.stack(S, 1)                                                 # (n, nspot)
    if marker_masks is not None:
        mm = np.zeros_like(anym)
        for m in marker_masks:
            mm |= m
        outside = f[:, mm].sum(1)
    else:
        outside = f[:, ~anym].sum(1)
    k = (ids - ids[0]) % 4
    score = np.array([outside[k == p].mean() for p in range(4)])
    p_mark = int(np.argmax(score))
    srt = np.sort(score)
    quality = float((srt[-1] - srt[-2]) / max(abs(srt[-1]), 1e-9))
    phase = {"marker": p_mark, "P": (p_mark + 1) % 4, "A": (p_mark + 2) % 4, "B": (p_mark + 3) % 4,
             "quality": quality}
    cyc = (ids - ids[0] - phase["P"]) // 4                         # complete cycles only
    out, imgs = {}, {}
    for key in ("P", "A", "B", "marker"):
        sel = (k == phase[key])
        out[key] = {int(c): S[i] for i, c in zip(np.where(sel)[0], cyc[sel])}
        imgs[key] = f[sel].mean(0)
    common = sorted(set(out["P"]) & set(out["A"]) & set(out["B"]))
    res = {key: np.array([out[key][c] for c in common]) for key in ("P", "A", "B")}
    res["n_cycles"] = len(common)
    return res, phase, imgs


def choose_markers(pos_crop, W, H, min_dist=20, edge=8):
    """Two positions in the crop, as far as possible from the plough spots and each other."""
    P = np.asarray(pos_crop, float)
    cand = np.array([(x, y) for x in range(edge, W - edge) for y in range(edge, H - edge)], float)
    dspot = np.min(np.linalg.norm(cand[:, None] - P[None], axis=2), 1)
    i1 = int(np.argmax(dspot))
    if dspot[i1] < min_dist:
        raise RuntimeError("no room in the crop for the marker spots - enlarge the crop")
    d2 = np.minimum(dspot, np.linalg.norm(cand - cand[i1], axis=1))
    i2 = int(np.argmax(d2))
    if d2[i2] < min_dist:
        raise RuntimeError("no room in the crop for two marker spots - enlarge the crop")
    return np.array([cand[i1], cand[i2]])


def marker_hologram(EA, EB, spots, pos, markers_full):
    """One A spot at markers[0] and one B spot at markers[1] (full-frame px), made from the
    fields of the plough spot nearest to each marker plus a small extra carrier."""
    from referenceSpots import J_DEFAULT as J_A
    from ampModPhase import amp_mod_phase
    y, x = np.mgrid[0:ROWS, 0:COLS].astype(np.float32)
    E = np.zeros((ROWS, COLS), np.complex64)
    for which, m, J, fields in (("A", markers_full[0], J_A, EA), ("B", markers_full[1], J_B, EB)):
        k = int(np.argmin(np.linalg.norm(np.asarray(pos) - m, axis=1)))
        dnu = np.linalg.solve(J, m - pos[k])
        E += fields[k] * np.exp(2j * np.pi * (dnu[0] * x + dnu[1] * y)).astype(np.complex64)
    return ((amp_mod_phase(E) + np.pi) / (2 * np.pi)).astype(np.float32)


# =============================================================== analysis (pure, testable)
def analyse(bursts, settings, cal, targets_by_pattern):
    """bursts[pattern][s] = dict(P, A, B) per-cycle sums (ncyc, nspot);
    settings = list of (P_deg, Q_deg) read-back.  Returns results per pattern/spot."""
    P = np.array([s[0] for s in settings])
    Q = np.array([s[1] for s in settings])
    TA, TB = channel_T(cal, P, Q)
    results = {}
    for name, per_set in bursts.items():
        nspot = per_set[0]["P"].shape[1]
        Abar = np.array([b["A"].mean(0) for b in per_set])          # (nset, nspot)
        Bbar = np.array([b["B"].mean(0) for b in per_set])
        both = (TA > 0.25) & (TB > 0.25)
        use = both if both.sum() >= 2 else np.ones_like(TA, bool)
        r = np.median((TA[use, None] * Bbar[use]) / (TB[use, None] * np.maximum(Abar[use], 1e-9)), 0)
        Iraw = np.array([b["P"].mean(0) for b in per_set])
        Inorm = np.empty_like(Iraw)
        gstd = np.empty_like(Iraw)
        for s, b in enumerate(per_set):
            g = (b["A"] + b["B"]) / (TA[s] + r[None, :] * TB[s])          # (ncyc, nspot)
            Inorm[s] = b["P"].sum(0) / np.maximum(g.sum(0), 1e-9)
            gstd[s] = g.std(0) / np.maximum(g.mean(0), 1e-9)
        spots = []
        for i in range(nspot):
            raw = stokes_from(Iraw[:, i], P, Q, cal)
            nrm = stokes_from(Inorm[:, i], P, Q, cal)
            ta = target_state(targets_by_pattern[name][i])
            spots.append(dict(target_azimuth=ta[0], target_chi=ta[1], raw=raw, norm=nrm,
                              r_BA=float(r[i]), power_steps_within_bursts=float(np.median(gstd[:, i]))))
        results[name] = spots
    return results


# =============================================================== calibration
def _ref_phase_once(rig, hb, ref_cfg):
    from referenceSpots import _holo, _ref_sums, estimate_phase
    img = rig.measure([_holo(hb, ref_cfg)])[0]
    phi, g, vis, res = estimate_phase(_ref_sums(img, ref_cfg), ref_cfg["calib"])
    return phi, res


def calibrate_plough(gui, plm, camera, plough_path, cal_path=CAL_FILE):
    """Positions, B/A power ratio and A-B phase offset of every spot (analyser on bisector)."""
    from polMeasure import park_on_channel, load_cal
    from referenceSpots import _rig, _builder, load_cfg as load_ref
    spots = load_plough(plough_path)
    n = len(spots)
    park_on_channel("D")
    acal = load_cal()
    print(f"Plough calibration: {n} spots from {os.path.basename(plough_path)}")
    diag = os.path.join(os.getcwd(), "Data", datetime.now().strftime("%Y_%m_%d"),
                        datetime.now().strftime("%H_%M_%S") + " plough calibration")
    os.makedirs(diag, exist_ok=True)
    EA, EB = spot_fields(gui, spots)
    rig, _ = _rig(plm, camera, n_avg=6)
    fs = 255.0
    rig.start_sw_trigger()
    try:
        # 1. positions + per-spot channel powers, one spot at a time (no ambiguity)
        def single(i, which):
            c = [(0.0, 0.0, 0.0, 0.0)] * n
            c[i] = (1.0, 0.0, 0.0, 0.0) if which == "A" else (0.0, 1.0, 0.0, 0.0)
            return hologram(EA, EB, spots, c)
        e0 = rig.exposure
        for _ in range(6):
            imgs = rig.measure([single(i, "A") for i in range(n)])
            if max(im.max() for im in imgs) < 0.9 * fs:
                break
            old = rig.exposure
            rig.exposure = rig.exposure * 0.5
            if rig.exposure >= old * 0.99:
                print("  (single spots saturated at the shortest exposure - fine for positions)")
                break
            print(f"  single spots saturated - exposure {rig.exposure:.0f} us")
        pos = np.array([_centroid_sub(im) for im in imgs])
        print("  spot positions (full frame): " + ", ".join(f"({x:.1f},{y:.1f})" for x, y in pos))

        # 1b. put every B spot on its A spot.  The B tilts in the spreadsheet date from an
        # earlier alignment; first shift all B carriers by the change in the GUI A->B offset
        # (anchor = the spot whose A tilt is closest to the GUI's), then Newton on centroids.
        uv = _gui_values(gui)
        nuA_gui = np.array([1 / uv[0], 1 / uv[1]])
        nuB_gui = np.array([1 / uv[2], 1 / uv[3]])
        nuA = np.array([[1 / s["Ax"], 1 / s["Ay"]] for s in spots])
        nuB = np.array([[1 / s["Bx"], 1 / s["By"]] for s in spots])
        k = int(np.argmin(np.linalg.norm(nuA - nuA_gui, axis=1)))
        shift = (nuB_gui - nuA_gui) - (nuB[k] - nuA[k])
        print(f"  B carriers shifted by ({shift[0]:+.5f}, {shift[1]:+.5f}) cycles/px "
              f"(~{np.linalg.norm(J_B @ shift):.1f} camera px) to match today's GUI A/B overlap "
              f"(anchor spot {spots[k]['n']})")
        nuB = nuB + shift

        def set_B(nu):
            for s, v in zip(spots, nu):
                s["Bx"], s["By"] = 1 / v[0], 1 / v[1]
            EA[:], EB[:] = spot_fields(gui, spots)
        set_B(nuB)
        Jinv = np.linalg.inv(J_B)
        for it in range(5):
            posB = np.array([_centroid_sub(im) for im in rig.measure([single(i, "B") for i in range(n)])])
            err = pos - posB
            print(f"  B->A overlap, iteration {it}: " + ", ".join(f"{np.linalg.norm(e):.2f}" for e in err) + " px")
            if np.max(np.linalg.norm(err, axis=1)) < 0.4:      # ~ frame-to-frame jitter
                break
            nuB = nuB + (Jinv @ err.T).T
            set_B(nuB)
        imgsB = rig.measure([single(i, "B") for i in range(n)])          # final B spots
        imgsA = imgs
        posB = np.array([_centroid_sub(im) for im in imgsB])
        for attempt in range(2):                     # occasional blank/garbled frame: re-take
            redo = [i for i in range(n) if np.linalg.norm(pos[i] - posB[i]) > 3]
            if not redo:
                break
            print(f"  re-measuring B spot(s) {[i + 1 for i in redo]} (spot not found where expected)")
            new = rig.measure([single(i, "B") for i in redo])
            for i, im in zip(redo, new):
                imgsB[i] = im
                posB[i] = _centroid_sub(im)
        print("  final B->A offsets: " + ", ".join(f"{np.linalg.norm(e):.2f}" for e in pos - posB) + " px")
        print("  corrected B periods: " + ", ".join(f"({s['Bx']:.3f}, {s['By']:.3f})" for s in spots))
        _write_corrected(plough_path, spots)
        H0, W0 = imgs[0].shape
        peaks = np.array([im.max() - np.median(im) for im in imgs])
        bad = [i + 1 for i, (p, pk) in enumerate(zip(pos, peaks))
               if pk < 10 or p[0] < 5 or p[1] < 5 or p[0] > W0 - 6 or p[1] > H0 - 6]
        if bad:
            raise RuntimeError(f"spot(s) {bad} not found (too dim or at the image edge) - "
                               f"check the plough file / tilts")
        # all-A and all-B frames: each spot now gets ~1/n of the light, so re-expose
        holA, holB = hologram(EA, EB, spots, only(n, "A")), hologram(EA, EB, spots, only(n, "B"))
        rig.exposure = e0
        for _ in range(8):
            imA, imB = rig.measure([holA, holB])
            raw = max(imA.max(), imB.max())
            pk = max(_spot_peaks(imA, pos).max(), _spot_peaks(imB, pos).max())
            if raw >= 0.9 * fs:
                old = rig.exposure
                rig.exposure = rig.exposure * 0.5
                if rig.exposure >= old * 0.99:
                    raise RuntimeError(
                        f"all-A / all-B frames saturate at the shortest exposure ({old:.0f} us) - "
                        f"put the attenuator slider IN for the calibration (the results are ratios, "
                        f"so the attenuator does not affect them)")
            elif pk < 0.3 * fs:
                old = rig.exposure
                rig.exposure = rig.exposure * min(4.0, 0.6 * fs / max(pk, 1.0))
                if rig.exposure <= old * 1.01:
                    break                                  # at the camera's limit
            else:
                break
        print(f"  multi-spot exposure {rig.exposure:.0f} us: brightest spot "
              f"{max(_spot_peaks(imA, pos).max(), _spot_peaks(imB, pos).max()):.0f} DN above background")
        PA, PB = _spot_sums(imA, pos), _spot_sums(imB, pos)
        print("  A-only spot sums: " + ", ".join(f"{x:.0f}" for x in PA))
        print("  B-only spot sums: " + ", ".join(f"{x:.0f}" for x in PB))
        weak = [i + 1 for i in range(n) if PA[i] <= 0.05 * PA.max() or PB[i] <= 0.05 * PB.max()]
        if weak:
            raise RuntimeError(f"spot(s) {weak}: no A or no B light at the spot position - is the "
                               f"attenuator slider in, or does B miss the A spot?")
        TA, TB = channel_T(acal, bisector_P(acal), bisector_P(acal) + acal["theta0_deg"])
        r = (PB / TB[0]) / np.maximum(PA / TA[0], 1e-9)
        print("  P_B/P_A per spot (equal hologram amplitudes): " + ", ".join(f"{x:.2f}" for x in r))
        # 2. A-B phase offsets: all spots at +45 (balanced), common A phase stepped
        d0 = np.zeros(n)
        c45 = design([("lin", 45.0)] * n, r, d0)
        steps = np.arange(CFG["n_phase_steps"]) * 2 * np.pi / CFG["n_phase_steps"]
        ims = rig.measure([hologram(EA, EB, spots, c45, extra_A_phase=d) for d in steps])
        if max(im.max() for im in ims) >= 0.95 * fs:
            print("  WARNING: saturation in the phase-step frames")
        Iraw = np.array([_spot_sums(im, pos) for im in ims])       # (step, spot)
        Inrm = Iraw / Iraw.sum(1, keepdims=True) * Iraw.sum(1).mean()
        M = np.stack([np.ones_like(steps), np.cos(steps), np.sin(steps)], 1)
        fits = {}
        for lab, I in (("raw", Iraw), ("norm", Inrm)):
            coef = np.linalg.lstsq(M, I, rcond=None)[0]           # I = c0 + c1 cos d + c2 sin d
            fits[lab] = dict(coef=coef, vis=np.hypot(coef[1], coef[2]) / coef[0],
                             d0=np.arctan2(coef[2], coef[1]),
                             rms=np.std(I - M @ coef, 0) / coef[0])
        delta0, vis = fits["raw"]["d0"], fits["raw"]["vis"]        # raw: no cross-talk between spots
        print("  A-B phase offset delta0 (deg): " + ", ".join(f"{np.degrees(x):.0f}" for x in delta0))
        print("  fringe visibility (raw / normalised by total): " + ", ".join(
            f"{a:.2f}/{b:.2f}" for a, b in zip(fits["raw"]["vis"], fits["norm"]["vis"])))
        print("  fringe fit rms (raw): " + ", ".join(f"{x * 100:.0f}%" for x in fits["raw"]["rms"]))
        _diagnostics(diag, spots, pos, posB, imgsA, imgsB, imA, imB, ims, steps, Iraw, fits,
                     rig.exposure, fs)
        if vis.min() < 0.6:
            print("  WARNING: low visibility on some spots - A/B overlap or balance poor there")
        # 3. reference-spot phase at calibration time (for drift correction later)
        ref = load_ref()
        phi_ref = None
        if ref.get("calib"):
            phi_ref, rres = _ref_phase_once(rig, _builder(gui), ref)
            print(f"  reference phase at calibration {np.degrees(phi_ref):+.1f} deg (fit resid {rres * 100:.1f}%)")
        else:
            print("  (reference spots not calibrated - no drift correction available)")
    finally:
        rig.restore_free_run()
        _show(plm, 0, 0.2)              # back to the GUI hologram (slot 0)
    out = dict(plough_file=os.path.abspath(plough_path), n_spots=n, positions_px=pos.tolist(),
               diagnostics_folder=diag,
               B_periods=[[s["Bx"], s["By"]] for s in spots],
               r_BA=r.tolist(), delta0_rad=delta0.tolist(), visibility=vis.tolist(),
               ref_phase_rad=None if phi_ref is None else float(phi_ref),
               time=datetime.now().isoformat(timespec="seconds"))
    with open(cal_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {cal_path}")
    return out


def _shape(img, c, r=8, ring=(10, 15)):
    """Background-subtracted moments of the spot around c: sum, peak, centroid, sigmas."""
    yy, xx = np.indices(img.shape)
    d = np.hypot(xx - c[0], yy - c[1])
    bg = np.median(img[(d > ring[0]) & (d <= ring[1])])
    w = np.where(d <= r, np.clip(img - bg, 0, None), 0.0)
    tot = max(w.sum(), 1e-9)
    mx, my = (w * xx).sum() / tot, (w * yy).sum() / tot
    sxx = (w * (xx - mx) ** 2).sum() / tot
    syy = (w * (yy - my) ** 2).sum() / tot
    sxy = (w * (xx - mx) * (yy - my)).sum() / tot
    ev, evec = np.linalg.eigh(np.array([[sxx, sxy], [sxy, syy]]))
    ang = np.degrees(np.arctan2(evec[1, 1], evec[0, 1]))
    return dict(sum=float(tot), peak_raw=float(img[d <= 3].max()), bg=float(bg),
                cx=float(mx), cy=float(my), sigma_x=float(np.sqrt(sxx)), sigma_y=float(np.sqrt(syy)),
                sigma_major=float(np.sqrt(ev[1])), sigma_minor=float(np.sqrt(max(ev[0], 0))),
                major_axis_deg=float(ang))


def _crop(img, c, h=15):
    x, y = int(round(c[0])), int(round(c[1]))
    out = np.zeros((2 * h + 1, 2 * h + 1), np.float32)
    y0, x0 = y - h, x - h
    ys, xs = slice(max(y0, 0), min(y + h + 1, img.shape[0])), slice(max(x0, 0), min(x + h + 1, img.shape[1]))
    out[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0] = img[ys, xs]
    return out


def _diagnostics(folder, spots, pos, posB, imgsA, imgsB, imA, imB, ims, steps, Iraw, fits, exposure, fs):
    """Save everything needed to judge the calibration: single-spot images and shapes of A
    and B, mode overlap, multi-spot frames, the phase-step data and fits."""
    n = len(spots)
    rows = []
    cropsA, cropsB = [], []
    for i in range(n):
        a, b = _shape(imgsA[i], pos[i]), _shape(imgsB[i], posB[i])
        ca = _crop(imgsA[i], pos[i]) - a["bg"]
        cb = _crop(imgsB[i], pos[i]) - b["bg"]          # same grid (centred on A) -> includes offset
        ca, cb = np.clip(ca, 0, None), np.clip(cb, 0, None)
        eta = float(np.sum(np.sqrt(ca * cb)) / np.sqrt(max(ca.sum() * cb.sum(), 1e-12)))
        cropsA.append(ca)
        cropsB.append(cb)
        rows.append(dict(spot=spots[i]["n"], A=a, B=b, offset_px=float(np.hypot(*(pos[i] - posB[i]))),
                         mode_overlap=eta, sat_A=a["peak_raw"] >= 0.95 * fs, sat_B=b["peak_raw"] >= 0.95 * fs,
                         vis_raw=float(fits["raw"]["vis"][i]), vis_norm=float(fits["norm"]["vis"][i]),
                         fit_rms_raw=float(fits["raw"]["rms"][i]),
                         B_period=[spots[i]["Bx"], spots[i]["By"]], A_period=[spots[i]["Ax"], spots[i]["Ay"]]))
    print("\n  spot | A sigma x,y (px) | B sigma x,y (px) | B/A width | offset | mode overlap | visibility (raw) | sat")
    for rw in rows:
        a, b = rw["A"], rw["B"]
        wr = np.sqrt(b["sigma_x"] * b["sigma_y"] / max(a["sigma_x"] * a["sigma_y"], 1e-9))
        print(f"   {rw['spot']:>2}  |   {a['sigma_x']:.2f}, {a['sigma_y']:.2f}      |   {b['sigma_x']:.2f}, "
              f"{b['sigma_y']:.2f}      |   {wr:.2f}    | {rw['offset_px']:.2f}  |     {rw['mode_overlap']:.2f}     "
              f"|      {rw['vis_raw']:.2f}        | {'A' if rw['sat_A'] else ''}{'B' if rw['sat_B'] else ''}")
    print("  (mode overlap = max. visibility A and B could give if balanced; well below it = phase "
          "noise / spot-to-spot cross-talk, not shape)")
    with open(os.path.join(folder, "calibration_diagnostics.json"), "w") as f:
        json.dump(dict(spots=rows, exposure_us=exposure, steps_rad=steps.tolist(),
                       I_raw=Iraw.tolist()), f, indent=1, default=float)
    np.savez_compressed(os.path.join(folder, "calibration_images.npz"),
                        single_A=np.array(imgsA, np.float32), single_B=np.array(imgsB, np.float32),
                        all_A=np.asarray(imA, np.float32), all_B=np.asarray(imB, np.float32),
                        phase_steps=np.array(ims, np.float32), steps_rad=steps,
                        pos_A=pos, pos_B=posB, I_raw=Iraw)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(n, 4, figsize=(11, 2.3 * n))
        dd = np.linspace(0, 2 * np.pi, 200)
        for i in range(n):
            ca, cb = cropsA[i], cropsB[i]
            axs[i, 0].imshow(ca, cmap="gray"); axs[i, 0].set_title(f"spot {spots[i]['n']}: A", fontsize=8)
            axs[i, 1].imshow(cb, cmap="gray"); axs[i, 1].set_title("B (same window)", fontsize=8)
            diff = ca / max(ca.sum(), 1e-9) - cb / max(cb.sum(), 1e-9)
            v = np.abs(diff).max()
            axs[i, 2].imshow(diff, cmap="bwr", vmin=-v, vmax=v)
            axs[i, 2].set_title(f"A-B norm. diff, overlap {rows[i]['mode_overlap']:.2f}", fontsize=8)
            for k in range(3):
                axs[i, k].plot([15], [15], "+", c="y", ms=6)
                axs[i, k].set_xticks([]); axs[i, k].set_yticks([])
            c = fits["raw"]["coef"][:, i]
            axs[i, 3].plot(np.degrees(steps), Iraw[:, i], "o")
            axs[i, 3].plot(np.degrees(dd), c[0] + c[1] * np.cos(dd) + c[2] * np.sin(dd), "-")
            axs[i, 3].set_title(f"fringe: vis {rows[i]['vis_raw']:.2f}, rms {rows[i]['fit_rms_raw'] * 100:.0f}%", fontsize=8)
            axs[i, 3].set_xlabel("A phase step (deg)", fontsize=7)
            axs[i, 3].tick_params(labelsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(folder, "calibration_diagnostics.png"), dpi=110)
        plt.close(fig)
        fig, axs = plt.subplots(1, 2, figsize=(10, 5))
        for ax, im, lab in ((axs[0], imA, "all A"), (axs[1], imB, "all B")):
            ax.imshow(im, cmap="gray")
            ax.plot(pos[:, 0], pos[:, 1], "r+", ms=8)
            ax.set_xlim(pos[:, 0].min() - 40, pos[:, 0].max() + 40)
            ax.set_ylim(pos[:, 1].max() + 40, pos[:, 1].min() - 40)
            ax.set_title(lab)
        fig.tight_layout()
        fig.savefig(os.path.join(folder, "all_A_all_B.png"), dpi=110)
        plt.close(fig)
    except Exception as e:
        print(f"  (diagnostic figure skipped: {e})")
    print(f"  diagnostics saved to {folder}")


def bisector_P(cal):
    from polMeasure import bisector_angle
    return bisector_angle(cal)


# =============================================================== the measurement
def plough_burst(gui, plm, camera, cal_path=CAL_FILE, patterns=None, cfg=None):
    from polMeasure import load_cal, _open_mounts, _park
    from referenceSpots import _builder, _holo, load_cfg as load_ref, estimate_phase
    cfg = dict(CFG, **(cfg or {}))
    if not os.path.exists(cal_path):
        raise RuntimeError("run 'Calibrate plough' first")
    pc = json.load(open(cal_path))
    spots = load_plough(pc["plough_file"])
    n = len(spots)
    for s, bp in zip(spots, pc.get("B_periods", [])):        # B tilts aligned at calibration
        s["Bx"], s["By"] = bp
    if n != pc["n_spots"]:
        raise RuntimeError("plough file changed since calibration - recalibrate")
    acal = load_cal()
    ref = load_ref()
    names = list(patterns or PATTERNS)
    if len(names) > len(SLOTS["patterns"]):
        raise RuntimeError(f"at most {len(SLOTS['patterns'])} patterns per run")
    targets = {nm: pattern_targets(nm, n) for nm in names}
    pos = np.array(pc["positions_px"])
    r, d0 = np.array(pc["r_BA"]), np.array(pc["delta0_rad"])

    # crop around the plough spots only (refs are read in their own crop at start/end)
    W, H = cfg["width"], cfg["height"]
    ox, oy = _crop_offsets(pos, W, H, camera)
    m = cfg["spot_roi_px"]
    bad = [i + 1 for i, p in enumerate(pos)
           if not (m <= p[0] - ox < W - m and m <= p[1] - oy < H - m)]
    span = pos.max(0) - pos.min(0) + 2 * m
    if bad:
        raise RuntimeError(f"spot(s) {bad} do not fit in the {W}x{H} crop (plough spans "
                           f"{span[0]:.0f} x {span[1]:.0f} px incl. ROI) - set CFG width/height to at "
                           f"least that (check in pylon Viewer it still runs at 1.44 kHz)")
    pos_crop = pos - [ox, oy]
    markers_crop = choose_markers(pos_crop, W, H)
    markers_full = markers_crop + [ox, oy]
    print(f"Crop {W}x{H} at offset ({ox},{oy}); marker spots at "
          + ", ".join(f"({x:.0f},{y:.0f})" for x, y in markers_full))
    spot_masks = _masks(pos_crop, (H, W), cfg["spot_roi_px"])
    marker_masks = _masks(markers_crop, (H, W), 7)
    ref_pts = np.array(ref.get("ref_positions_px", [])) if ref.get("calib") else np.zeros((0, 2))
    refs_ok = len(ref_pts) == 4
    if refs_ok:
        rox, roy = _crop_offsets(ref_pts, W, H, camera)
        refs_ok = all(9 <= p[0] - rox < W - 9 and 9 <= p[1] - roy < H - 9 for p in ref_pts)
    ref_crop = (ref_pts - [rox, roy]).tolist() if refs_ok else None
    if not refs_ok:
        print("  (reference spots not calibrated / do not fit a crop - no phase checks)")

    hb = _builder(gui)
    ref_holo = _holo(hb, ref) if ref.get("calib") else None
    blank = np.full((ROWS, COLS), 0.5, np.float32)
    EA, EB = spot_fields(gui, spots)
    holA = hologram(EA, EB, spots, only(n, "A"))
    holB = hologram(EA, EB, spots, only(n, "B"))
    holM = marker_hologram(EA, EB, spots, pos, markers_full)
    exp0 = camera.ExposureTimeAbs.GetValue()

    pol = qwp = None
    log = dict(settings=[], phase_checks=[])
    bursts = {nm: [] for nm in names}
    mean_imgs = {nm: [] for nm in names}
    t0 = time.time()
    try:
        pol, qwp = _open_mounts()
        _configure_hw(camera, W, H, ox, oy, cfg["exposure_us"])

        state = dict(plough_expo=float(cfg["exposure_us"]), ref_expo=None, extra=0.0)
        from referenceSpots import _ref_sums
        rc = dict(ref, ref_positions_px=ref_crop) if refs_ok else None

        def _ref_frames(expo):
            camera.ExposureTimeAbs.SetValue(expo)
            _show(plm, SLOTS["blank"], cfg["ref_settle_s"])
            rdark = _burst(camera, 48)[0].astype(np.float32).mean(0)
            _show(plm, SLOTS["refs"], cfg["ref_settle_s"])
            fr, _ = _burst(camera, 96)
            return fr, fr.astype(np.float32) - rdark[None]

        def phase_check(label):
            """A-B phase from the reference spots, analyser on the bisector, own crop and
            own exposure.  Returns None if the fits are unreliable."""
            if not refs_ok or ref_holo is None:
                return None
            _park(pol, qwp, acal)
            _configure_hw(camera, W, H, rox, roy, state["ref_expo"] or cfg["exposure_us"])
            if state["ref_expo"] is None:                 # first call: set the exposure
                expo = float(cfg["exposure_us"])
                for _ in range(4):
                    raw, f = _ref_frames(expo)
                    m = np.zeros((H, W), bool)
                    for mk in _masks(ref_crop, (H, W), 4):
                        m |= mk
                    pk = float(np.percentile(raw[:, m].max(1), 95))
                    if 100 <= pk <= 220:
                        break
                    try:
                        emin = float(camera.ExposureTimeAbs.Min)
                    except Exception:
                        emin = 80.0
                    # the refs slot shows 24 identical sub-holograms, so the exposure may be
                    # longer than one sub-hologram (the camera then skips some triggers)
                    new = min(max(expo * 160.0 / max(pk, 1.0), emin), 3000.0)
                    if abs(new - expo) < 1:
                        break
                    expo = new
                state["ref_expo"] = expo
                print(f"  reference spots: exposure {expo:.0f} us (peak {pk:.0f} DN)")
            raw, f = _ref_frames(state["ref_expo"])
            _configure_hw(camera, W, H, ox, oy, state["plough_expo"])          # back to the plough
            ph = [estimate_phase(_ref_sums(x, rc), ref["calib"]) for x in f]
            good = [p for p in ph if p[3] < 0.05]
            ok = len(good) >= len(ph) // 2
            use = good if ok else ph
            z = np.mean([np.exp(1j * p[0]) for p in use])
            out = dict(label=label, phase_deg=float(np.degrees(np.angle(z))),
                       spread_deg=float(np.degrees(np.sqrt(-2 * np.log(max(abs(z), 1e-9))))),
                       n_good=len(good), reliable=ok, time_s=time.time() - t0)
            log["phase_checks"].append(out)
            print(f"  phase check ({label}): {out['phase_deg']:+.1f} deg (spread {out['spread_deg']:.1f}, "
                  f"{len(good)}/{len(ph)} good fits){'' if ok else '  UNRELIABLE - not used'}")
            return out if ok else None

        coeffs = {nm: design(targets[nm], r, d0) for nm in names}

        def upload_patterns(extra):
            plm.pause_ui()
            try:
                for nm, slot in zip(names, SLOTS["patterns"]):
                    hp = hologram(EA, EB, spots, coeffs[nm], extra_A_phase=extra)
                    plm.bitpack_and_insert_gpu(_upload24(plm, [hp, holA, holB, holM]), slot)
            finally:
                plm.resume_ui()
            state["extra"] = extra

        def correct_phase(chk, label):
            """Re-upload the patterns if the A-B phase moved > 3 deg from the calibration."""
            if chk is None or pc.get("ref_phase_rad") is None:
                return
            drift = (np.radians(chk["phase_deg"]) - pc["ref_phase_rad"] + np.pi) % (2 * np.pi) - np.pi
            if abs(np.degrees(-drift - state["extra"])) > 3.0 or label == "start":
                upload_patterns(-drift)
                print(f"  A-B phase drift since plough calibration {np.degrees(drift):+.1f} deg "
                      f"-> patterns re-made with {np.degrees(-drift):+.1f} deg on Beam A")
                log.setdefault("corrections", []).append((label, float(np.degrees(-drift))))

        # uploads: refs-only and blank first (dark + start phase check), patterns after
        plm.pause_ui()
        try:
            if ref_holo is not None:
                plm.bitpack_and_insert_gpu(_upload24(plm, [ref_holo]), SLOTS["refs"])
            plm.bitpack_and_insert_gpu(_upload24(plm, [blank]), SLOTS["blank"])
        finally:
            plm.resume_ui()
        _park(pol, qwp, acal)
        print("Uploading patterns ...")
        upload_patterns(0.0)
        start = phase_check("start")
        if start is None:
            print("  no reliable start phase - patterns use the calibration phases unchanged")
        correct_phase(start, "start")

        # ---- auto-exposure: the brightest any spot pixel can get is when the analyser
        # passes everything; bound it by (peak through A-pass) + (peak through B-pass).
        expo = _auto_exposure(camera, plm, pol, qwp, acal, names, cfg, spot_masks, W, H, ox, oy)
        log["exposure_us"] = expo
        state["plough_expo"] = expo
        _show(plm, SLOTS["blank"], cfg["ref_settle_s"])                 # dark at the new exposure
        dark = _burst(camera, 96)[0].astype(np.float32).mean(0)

        # ---- refine spot positions in THIS crop (calibration positions are from full-frame
        # software-triggered images; a few px offset would put part of each spot outside its
        # ROI).  Uses the A-only + B-only frames of the first pattern: always bright.
        _show(plm, SLOTS["patterns"][0], cfg["ref_settle_s"])
        fr, ids = _burst(camera, 192)
        _, _, im0 = sort_and_sum(fr, ids, dark, spot_masks, marker_masks)
        ab = im0["A"] + im0["B"]
        newpos = np.array([_centroid_local(ab, p, 6) for p in pos_crop])
        shift = newpos - pos_crop
        print(f"  spot positions in the crop moved by mean ({shift[:, 0].mean():+.1f}, "
              f"{shift[:, 1].mean():+.1f}) px, max {np.abs(shift).max():.1f} px - ROIs updated")
        log["position_shift_px"] = shift.tolist()
        pos_crop[:] = newpos
        spot_masks[:] = _masks(pos_crop, (H, W), cfg["spot_roi_px"])

        settings = [(off, q) for k, off in enumerate(cfg["lp_offsets"])
                    for q in (cfg["qwp_angles"] if k % 2 == 0 else cfg["qwp_angles"][::-1])]
        phiA = (acal["psiQ_A_deg"] - acal["theta0_deg"]) % 180
        print(f"Acquiring {len(settings)} analyser settings x {len(names)} patterns, "
              f"{cfg['frames_per_burst']} frames each")
        lastP = None
        for si, (off, q) in enumerate(settings):
            if lastP != off:
                if lastP is not None:                    # between polariser groups: phase check
                    correct_phase(phase_check(f"before P+{off}"), "group")
                Pk = pol.move_abs(phiA + off)
                lastP = off
            Qk = qwp.move_abs(q)
            log["settings"].append((float(Pk), float(Qk)))
            for nm, slot in zip(names, SLOTS["patterns"]):
                _show(plm, slot, cfg["ref_settle_s"])
                fr, ids = _burst(camera, cfg["frames_per_burst"])
                res, ph, imgs = sort_and_sum(fr, ids, dark, spot_masks, marker_masks)
                if ph["quality"] < 0.3:
                    print(f"  WARNING: frame identification uncertain (setting {si + 1}, '{nm}', "
                          f"quality {ph['quality']:.2f})")
                log.setdefault("frame_phase", []).append((si, nm, ph["marker"], ph["quality"]))
                # saturation that matters: inside the spot ROIs of plough / A / B frames
                # (the marker spots are allowed to saturate - they only identify frames)
                anym = np.zeros((H, W), bool)
                for mk in spot_masks:
                    anym |= mk
                fsel = fr[:, anym]
                kk = (ids - ids[0]) % 4
                sat = [key for key in ("P", "A", "B") if fsel[kk == ph[key]].max() >= 254]
                if sat:
                    print(f"  WARNING: saturated spot pixels in setting {si + 1} pattern '{nm}' "
                          f"({', '.join(sat)} frames)")
                    log.setdefault("saturated", []).append((si, nm, sat))
                bursts[nm].append(res)
                mean_imgs[nm].append(imgs["P"])
            print(f"  setting {si + 1}/{len(settings)}: P {Pk:.1f}, Q {Qk:.1f} deg "
                  f"({time.time() - t0:.0f} s)")
        end = phase_check("end")
        if start is not None and end is not None:
            dd = (end["phase_deg"] - start["phase_deg"] + 180) % 360 - 180
            log["phase_change_deg"] = dd
            flag = "  <-- more than 5 deg: treat results with care" if abs(dd) > 5 else ""
            print(f"A-B phase changed {dd:+.1f} deg during the measurement{flag}")
        _park(pol, qwp, acal)
    finally:
        for d in (pol, qwp):
            if d is not None:
                d.release()
        try:
            camera.ExposureTimeAbs.SetValue(exp0)
        except Exception:
            pass
        if hasattr(gui, "switch_to_free_streaming"):
            gui.switch_to_free_streaming()

    # sanity check on the A/B frame assignment: A-frames must follow T_A across settings
    P = np.array([s[0] for s in log["settings"]])
    Q = np.array([s[1] for s in log["settings"]])
    TA, TB = channel_T(acal, P, Q)
    nm0 = names[0]
    a = np.array([bb["A"].sum(1).mean() for bb in bursts[nm0]])
    if np.corrcoef(a, TA)[0, 1] < np.corrcoef(a, TB)[0, 1]:
        print("WARNING: A-only and B-only frames look swapped - swapping")
        for nm in names:
            for bb in bursts[nm]:
                bb["A"], bb["B"] = bb["B"], bb["A"]

    results = analyse(bursts, log["settings"], acal, targets)
    folder = _save(results, bursts, mean_imgs, log, targets, pos_crop, acal, cfg, names)
    _print_table(results, names)
    print(f"Saved {folder}")
    return results, folder


# =============================================================== refine from a burst
def _latest_burst(root=None):
    import glob
    root = root or os.path.join(os.getcwd(), "Data")
    c = sorted(glob.glob(os.path.join(root, "*", "* plough burst", "plough_burst_results.json")),
               key=os.path.getmtime)
    if not c:
        raise RuntimeError("no plough burst results found under " + root)
    return c[-1]


def refine_calibration(results_path=None, cal_path=CAL_FILE, max_phase_deg=30.0, gain=1.0):
    """Correct each spot's A-B phase offset and B/A power ratio from the '+/-45' pattern of
    a burst: chi -> phase error (eps = 2 sgn chi), azimuth -> B/A field ratio tan|az|.
    Keeps a backup of the old calibration."""
    import shutil
    results_path = results_path or _latest_burst()
    res = json.load(open(results_path))["results"]
    if "+/-45" not in res:
        raise RuntimeError("burst has no '+/-45' pattern")
    pc = json.load(open(cal_path))
    d0, r = np.array(pc["delta0_rad"]), np.array(pc["r_BA"])
    print(f"Refining {cal_path} from {results_path}")
    print("  spot | target | az / chi measured | phase corr (deg) | B/A power corr")
    for i, s in enumerate(res["+/-45"]):
        sgn = 1.0 if s["target_azimuth"] > 0 else -1.0
        az, chi = s["norm"]["azimuth"], s["norm"]["chi"]
        eps = np.clip(2 * sgn * chi, -max_phase_deg, max_phase_deg)
        k = np.clip(np.tan(np.radians(min(abs(az), 89.0))) ** 2, 0.5, 2.0)
        d0[i] = d0[i] - gain * np.radians(eps)
        r[i] = r[i] * k ** gain
        print(f"   {i + 1:>2}  |  {s['target_azimuth']:+.0f}   |  {az:+6.1f} / {chi:+5.1f}     |"
              f"     {-gain * eps:+6.1f}       |     x{k ** gain:.3f}")
    shutil.copy(cal_path, cal_path + ".bak")
    pc.update(delta0_rad=d0.tolist(), r_BA=r.tolist(),
              refined_from=results_path, refined=datetime.now().isoformat(timespec="seconds"))
    with open(cal_path, "w") as f:
        json.dump(pc, f, indent=2)
    print(f"Saved {cal_path} (previous version in {cal_path}.bak)")
    return pc


# =============================================================== analyser calibration from a burst
def fit_analyser(A, B, P_deg, Q_deg, cal0, fit_chi=True):
    """A, B: (n_obs,) channel-A-only and channel-B-only spot sums, P/Q: analyser stage
    angles, plus a spot index array in cal0['_spot'] (n_obs,).  Fits theta0, delta, the
    stage-frame azimuths and ellipticities of channels A and B, and one B/A power ratio per
    spot to f = A/(A+B) = T_A / (T_A + rho T_B).  Laser power cancels in f because A and B
    are 0.7 ms apart."""
    from scipy.optimize import least_squares
    from polMeasure import analyser_rows
    spot = cal0["_spot"]
    ns = int(spot.max()) + 1
    P, Q = np.radians(P_deg), np.radians(Q_deg)
    f = A / np.maximum(A + B, 1e-9)
    w = np.sqrt(np.maximum(A + B, 0) / np.mean(A + B))          # brighter points count more

    def S(psi, chi):
        return np.array([1, np.cos(2 * chi) * np.cos(2 * psi), np.cos(2 * chi) * np.sin(2 * psi),
                         np.sin(2 * chi)])

    def model(p):
        th0, dl, pa, pb, ca, cb = p[:6]
        rho = np.exp(p[6:6 + ns])
        rows = analyser_rows(P, Q, th0, dl)
        TA, TB = rows @ S(pa, ca), rows @ S(pb, cb)
        return TA / np.maximum(TA + rho[spot] * TB, 1e-12)

    def resid(p):
        return w * (model(p) - f)

    th0 = np.radians(cal0["theta0_deg"])
    pa0 = np.radians(cal0["psiQ_A_deg"] - cal0["theta0_deg"])
    pb0 = np.radians(cal0["psiQ_B_deg"] - cal0["theta0_deg"])
    lim = np.radians(30) if fit_chi else 1e-6
    lb = [-np.inf, np.radians(60), -np.inf, -np.inf, -lim, -lim] + [-3] * ns
    ub = [np.inf, np.radians(120), np.inf, np.inf, lim, lim] + [3] * ns
    best = None
    for dth in np.radians([-15, -7, 0, 7, 15]):
        for dl0 in np.radians([88, 92]):
            p0 = [th0 + dth, dl0, pa0, pb0, 0.0, 0.0] + [np.log(0.6)] * ns
            r = least_squares(resid, p0, bounds=(lb, ub))
            if best is None or r.cost < best.cost:
                best = r
    p = best.x
    J = best.jac
    cov = np.linalg.pinv(J.T @ J) * 2 * best.cost / max(len(f) - len(p), 1)
    err = np.sqrt(np.diag(cov))
    th0, dl, pa, pb, ca, cb = p[:6]
    # the (theta0, chi) <-> (theta0 + 90, -chi) ambiguity: keep theta0 near the old value
    d = (th0 - np.radians(cal0["theta0_deg"]) + np.pi / 2) % np.pi - np.pi / 2
    th0 = np.radians(cal0["theta0_deg"]) + d
    out = dict(theta0_deg=float(np.degrees(th0) % 180), delta_deg=float(np.degrees(dl)),
               phiA_stage_deg=float(np.degrees(pa) % 180), phiB_stage_deg=float(np.degrees(pb) % 180),
               chi_A_deg=float(np.degrees(ca)), chi_B_deg=float(np.degrees(cb)),
               rho=np.exp(p[6:6 + ns]).tolist(),
               err=dict(theta0=float(np.degrees(err[0])), delta=float(np.degrees(err[1])),
                        phiA=float(np.degrees(err[2])), phiB=float(np.degrees(err[3])),
                        chiA=float(np.degrees(err[4])), chiB=float(np.degrees(err[5]))),
               rms=float(np.sqrt(np.mean((model(p) - f) ** 2))), n=int(len(f)))
    return out


def calibrate_analyser_from_burst(folder=None, cal_path="analyser_cal.json", apply=True):
    """Analyser calibration (theta0, delta, channel azimuths/ellipticities) from the A-only
    and B-only frames of a plough burst (all patterns, all settings, all spots)."""
    import shutil
    from polMeasure import load_cal
    if folder is None:
        folder = os.path.dirname(_latest_burst())
    d = np.load(os.path.join(folder, "plough_burst_data.npz"))
    sett = d["settings_deg"]
    keys = sorted({k[:-2] for k in d.files if k.endswith("_A")})
    A, B, P, Q, spot = [], [], [], [], []
    for k in keys:
        a, b = d[k + "_A"], d[k + "_B"]                     # (n_settings, n_spots)
        for i in range(a.shape[1]):
            A += list(a[:, i]); B += list(b[:, i])
            P += list(sett[:, 0]); Q += list(sett[:, 1]); spot += [i] * len(sett)
    A, B, P, Q, spot = map(np.asarray, (A, B, P, Q, spot))
    good = (A + B) > 0.05 * np.median(A + B)
    cal0 = load_cal(cal_path)
    cal0["_spot"] = spot[good]
    r = fit_analyser(A[good], B[good], P[good], Q[good], cal0)
    e = r["err"]
    print(f"Analyser from burst {os.path.basename(folder)} ({r['n']} points, {len(keys)} patterns):")
    print(f"  theta0 {r['theta0_deg']:.2f} +/- {e['theta0']:.2f} deg   (was {cal0['theta0_deg']:.2f})")
    print(f"  delta  {r['delta_deg']:.2f} +/- {e['delta']:.2f} deg   (was {cal0['delta_deg']:.2f})")
    psiA = (r["phiA_stage_deg"] + r["theta0_deg"]) % 180
    psiB = (r["phiB_stage_deg"] + r["theta0_deg"]) % 180
    print(f"  channel A: psiQ {psiA:.2f} +/- {e['phiA']:.2f} deg (was {cal0['psiQ_A_deg']:.2f}), "
          f"chi {r['chi_A_deg']:+.2f} +/- {e['chiA']:.2f}")
    print(f"  channel B: psiQ {psiB:.2f} +/- {e['phiB']:.2f} deg (was {cal0.get('psiQ_B_deg', float('nan')):.2f}), "
          f"chi {r['chi_B_deg']:+.2f} +/- {e['chiB']:.2f}")
    print(f"  A-B angle {((psiA - psiB) % 180):.2f} deg; fit rms of A/(A+B) {r['rms'] * 100:.2f}%")
    print("  B/A power per spot: " + ", ".join(f"{x:.2f}" for x in r["rho"]))
    if apply:
        shutil.copy(cal_path, cal_path + ".bak")
        cal = load_cal(cal_path)
        cal.update(theta0_deg=r["theta0_deg"], delta_deg=r["delta_deg"], psiQ_A_deg=psiA, psiQ_B_deg=psiB,
                   phi_A_deg=r["phiA_stage_deg"], chi_A_deg=r["chi_A_deg"], chi_B_deg=r["chi_B_deg"],
                   burst_cal_from=folder, burst_cal_date=datetime.now().isoformat(timespec="seconds"))
        with open(cal_path, "w") as f:
            json.dump(cal, f, indent=2)
        print(f"Updated {cal_path} (previous in {cal_path}.bak).  Re-analyse with 'Re-analyse last "
              f"burst', and redo the reference-spot 'Phase calibration' (bisector may have moved).")
    return r


def reanalyse_burst(folder=None, cal_path="analyser_cal.json"):
    """Recompute the Stokes table/figure of a saved burst with the current analyser_cal.json.
    (Uses the per-setting means, so the within-burst normalisation is approximate.)"""
    from polMeasure import load_cal
    if folder is None:
        folder = os.path.dirname(_latest_burst())
    d = np.load(os.path.join(folder, "plough_burst_data.npz"))
    meta = json.load(open(os.path.join(folder, "plough_burst_results.json")))
    names = list(meta["results"])
    targets = {nm: [tuple(x) for x in meta["targets"][nm]] for nm in names}
    bursts = {}
    for nm in names:
        key = nm.replace("/", "").replace(" ", "_").replace("+", "pm")
        bursts[nm] = [dict(P=d[key + "_P"][s][None], A=d[key + "_A"][s][None], B=d[key + "_B"][s][None])
                      for s in range(len(d["settings_deg"]))]
    acal = load_cal(cal_path)
    results = analyse(bursts, [tuple(x) for x in d["settings_deg"]], acal, targets)
    _print_table(results, names)
    try:
        imgs = {nm: list(d[nm.replace("/", "").replace(" ", "_").replace("+", "pm") + "_images"]) for nm in names}
        _figure(folder, results, imgs, [tuple(x) for x in d["settings_deg"]], acal,
                np.array(meta["spot_positions_crop"]), names)
        os.replace(os.path.join(folder, "plough_burst.png"), os.path.join(folder, "plough_burst_reanalysed.png"))
    except Exception as e:
        print(f"(figure skipped: {e})")
    with open(os.path.join(folder, "plough_burst_results_reanalysed.json"), "w") as f:
        json.dump(dict(results=results, cal=acal), f, indent=1, default=float)
    print(f"Saved re-analysis in {folder}")
    return results


# =============================================================== output
def _print_table(results, names):
    if "+/-45" in results:
        e = []
        for s in results["+/-45"]:
            if np.isfinite(s["target_azimuth"]):
                sgn = 1 if s["target_azimuth"] > 0 else -1
                e.append(-2 * sgn * s["norm"]["chi"])
        if e:
            print(f"\n+/-45 pattern: ellipticities imply a common A-B phase error of "
                  f"{np.mean(e):+.1f} +/- {np.std(e):.1f} deg (spot-to-spot spread = per-spot "
                  f"calibration error)")
    for nm in names:
        print(f"\nPattern '{nm}'   azimuth rel. A / chi / DOP   (raw -> normalised)")
        for i, s in enumerate(results[nm]):
            tgt = (f"lin {s['target_azimuth']:+.0f}" if np.isfinite(s["target_azimuth"])
                   else f"circ {'R' if s['target_chi'] > 0 else 'L'}")
            rw, nr = s["raw"], s["norm"]
            print(f"  spot {i + 1}  target {tgt:>8}:  az {rw['azimuth']:+6.1f} -> {nr['azimuth']:+6.1f}   "
                  f"chi {rw['chi']:+5.1f} -> {nr['chi']:+5.1f}   DOP {rw['dop']:.3f} -> {nr['dop']:.3f}   "
                  f"fit rms {rw['fit_rms'] * 100:.1f}% -> {nr['fit_rms'] * 100:.1f}%")


def _save(results, bursts, mean_imgs, log, targets, pos_crop, acal, cfg, names):
    folder = os.path.join(os.getcwd(), "Data", datetime.now().strftime("%Y_%m_%d"),
                          datetime.now().strftime("%H_%M_%S") + " plough burst")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "plough_burst_results.json"), "w") as f:
        json.dump(dict(results=results, log=log, targets={k: v for k, v in targets.items()},
                       cfg={k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
                       spot_positions_crop=np.asarray(pos_crop).tolist()), f, indent=1, default=float)
    arrs = {}
    for nm in names:
        key = nm.replace("/", "").replace(" ", "_").replace("+", "pm")
        for x in ("P", "A", "B"):
            arrs[f"{key}_{x}"] = np.array([b[x].mean(0) for b in bursts[nm]])
        arrs[f"{key}_images"] = np.array(mean_imgs[nm], np.float32)
    arrs["settings_deg"] = np.array(log["settings"])
    np.savez_compressed(os.path.join(folder, "plough_burst_data.npz"), **arrs)
    try:
        _figure(folder, results, mean_imgs, log["settings"], acal, pos_crop, names)
    except Exception as e:
        print(f"(figure skipped: {e})")
    return folder


def _figure(folder, results, mean_imgs, settings, acal, pos, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse
    from polMeasure import analyser_rows
    P = np.radians([s[0] for s in settings])
    Q = np.radians([s[1] for s in settings])
    A = analyser_rows(P, Q, np.radians(acal["theta0_deg"]), np.radians(acal["delta_deg"]))
    fig, axs = plt.subplots(1, len(names), figsize=(4 * len(names), 3.2))
    for ax, nm in zip(np.atleast_1d(axs), names):
        stack = np.array(mean_imgs[nm])
        S0 = np.linalg.lstsq(A, stack.reshape(len(stack), -1), rcond=None)[0][0].reshape(stack.shape[1:])
        ax.imshow(S0, cmap="gray", vmin=0)
        for (x, y), s in zip(pos, results[nm]):
            x, y = _centroid_local(np.clip(S0, 0, None), (x, y), 5)    # centre on the spot seen
            az, chi = s["norm"]["azimuth"], s["norm"]["chi"]
            L = 9.0
            # channel A drawn vertical: angle from vertical = azimuth rel. A
            # handedness colour for elliptical/circular spots: chi > 0 red, chi < 0 blue
            # (chi > 0 = "circ +1" = right in polMeasure's S3 convention); linear spots red
            col = "red" if (abs(chi) < CIRC_COLOUR_DEG or chi > 0) else "deepskyblue"
            e = Ellipse((x, y), width=max(2 * L * abs(np.sin(np.radians(chi))), 0.6),
                        height=2 * L * np.cos(np.radians(chi)), angle=-az, fill=False, ec=col, lw=1.3)
            ax.add_patch(e)
        ax.set_title(nm, fontsize=10)
        ax.axis("off")
    fig.suptitle("Normalised Stokes per spot (channel A drawn vertical)\n"
                 f"|chi| > {CIRC_COLOUR_DEG:.0f} deg: red = right (chi > 0), blue = left (chi < 0)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "plough_burst.png"), dpi=150)
    plt.close(fig)
