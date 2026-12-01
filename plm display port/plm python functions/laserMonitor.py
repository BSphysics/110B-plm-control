"""
laserMonitor.py - reference photodiode on the NI card for laser-power normalisation
==========================================================================================

Two modes
---------
1. Continuous, internal clock (default 10 kHz).  A background thread keeps the most
   recent `history_s` seconds of photodiode samples, each with a PC time stamp
   (time.perf_counter).  Software-triggered measurements (Stokes scans, optimiser,
   Grab 50) record perf_counter() just before each camera trigger and ask for the mean
   photodiode voltage over that exposure:  mon.mean_between(t0, t0 + exposure_s).

2. PLM-clocked (later, for the 1.44 kHz hardware-triggered acquisitions).  One sample
   per PLM trigger edge (PLM trigger teed into a PFI pin), optionally armed by the same
   Line-3 start TTL as the camera, so sample i <-> camera frame i exactly.

Wiring: photodiode BNC -> AI0 on the BNC-2110 of Dev1 (PCI-6110), switch set to GS
(ground-referenced source), pseudo-differential.  The 6110 runs ONE analogue-input
task at a time, so the GUI's own Dev1/ai1 task must not be open while this runs (the
GUI patch replaces it: the live DAQ panel then shows this photodiode).

Quick test from an Anaconda prompt:
    python laserMonitor.py            # 10 s of readings, prints mean / noise / range
"""
import threading
import time
from collections import deque

import numpy as np

try:
    import nidaqmx
    from nidaqmx.constants import TerminalConfiguration, AcquisitionType, Edge
    from nidaqmx.stream_readers import AnalogSingleChannelReader
except ImportError:                                   # lets the module import off-rig
    nidaqmx = None

DEVICE_CHANNEL = "Dev1/ai0"
DEVICE = DEVICE_CHANNEL.split("/")[0]


def _terminal(name):
    tc = TerminalConfiguration
    if name == "diff":
        return getattr(tc, "DIFF", None) or getattr(tc, "DIFFERENTIAL")
    if name == "pseudo_diff":
        return tc.PSEUDO_DIFF if hasattr(tc, "PSEUDO_DIFF") else tc.PSEUDODIFFERENTIAL
    return tc.RSE


class LaserMonitor:
    def __init__(self, channel=DEVICE_CHANNEL, rate=10000.0, history_s=120.0,
                 vmin=-10.0, vmax=10.0, terminal="pseudo_diff"):
        if nidaqmx is None:
            raise RuntimeError("nidaqmx not available")
        self.channel, self.rate = channel, float(rate)
        self.vmin, self.vmax = vmin, vmax
        self.terminal = _terminal(terminal)
        n = int(history_s * rate)
        self._t = deque(maxlen=n)
        self._v = deque(maxlen=n)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self.task = None
        self.error = None

    # ------------------------------------------------------------- continuous mode
    def start(self):
        self.task = nidaqmx.Task()
        self.task.ai_channels.add_ai_voltage_chan(self.channel, terminal_config=self.terminal,
                                                  min_val=self.vmin, max_val=self.vmax)
        self.task.timing.cfg_samp_clk_timing(rate=self.rate, sample_mode=AcquisitionType.CONTINUOUS,
                                             samps_per_chan=int(self.rate * 10))
        self._reader = AnalogSingleChannelReader(self.task.in_stream)
        self.task.start()
        self._t0 = time.perf_counter()
        self._n = 0
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self):
        chunk = max(1, int(self.rate / 100))           # 10 ms chunks
        buf = np.zeros(chunk)
        while not self._stop.is_set():
            try:
                self._reader.read_many_sample(buf, number_of_samples_per_channel=chunk, timeout=2.0)
            except Exception as e:                      # keep the GUI alive; report later
                self.error = e
                time.sleep(0.05)
                continue
            # sample k of the stream was taken at t0 + k/rate (DAQ clock; drift is ppm)
            t = self._t0 + (self._n + np.arange(chunk)) / self.rate
            self._n += chunk
            with self._lock:
                self._t.extend(t)
                self._v.extend(buf)

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        if self.task is not None:
            try:
                self.task.stop()
            finally:
                self.task.close()
        self.task = None

    def mean_between(self, t_start, t_end, wait=True, pad_s=0.002):
        """Mean photodiode voltage between two perf_counter() times.  The window is
        padded by pad_s at the end to cover camera trigger latency.  Waits (up to 1 s)
        until the samples have arrived."""
        t_end = t_end + pad_s
        deadline = time.perf_counter() + 1.0
        while wait and time.perf_counter() < deadline:
            with self._lock:
                if self._t and self._t[-1] >= t_end:
                    break
            time.sleep(0.005)
        with self._lock:
            t = np.fromiter(self._t, float)
            v = np.fromiter(self._v, float)
        sel = (t >= t_start) & (t <= t_end)
        if not sel.any():
            raise RuntimeError(f"no photodiode samples between {t_start:.3f} and {t_end:.3f} "
                               f"(have {t[0] if len(t) else None} .. {t[-1] if len(t) else None})"
                               + (f"; last DAQ error: {self.error}" if self.error else ""))
        return float(v[sel].mean())

    def latest(self, seconds=0.1):
        with self._lock:
            v = np.fromiter(self._v, float)
        n = max(1, int(seconds * self.rate))
        return float(v[-n:].mean()) if len(v) else float("nan")

    def history(self):
        with self._lock:
            return np.fromiter(self._t, float), np.fromiter(self._v, float)

    def __enter__(self):
        return self.start()

    def __exit__(self, *a):
        self.stop()


# ---------------------------------------------------------------- PLM-clocked mode
def acquire_plm_clocked(n_samples, clock_pfi="/Dev1/PFI0", start_pfi=None,
                        channel=DEVICE_CHANNEL, max_rate=2000.0, timeout=30.0,
                        terminal="pseudo_diff"):
    """Finite acquisition: one sample per rising edge on clock_pfi (the PLM trigger).
    If start_pfi is given (e.g. "/Dev1/PFI1" wired to the Line-3 start TTL) the task
    arms and waits for that edge, so sample i corresponds to camera frame i.
    Call BEFORE sending the start TTL; returns a task - call read_plm_clocked(task)."""
    task = nidaqmx.Task()
    task.ai_channels.add_ai_voltage_chan(channel, terminal_config=_terminal(terminal),
                                         min_val=-10.0, max_val=10.0)
    task.timing.cfg_samp_clk_timing(rate=max_rate, source=clock_pfi, active_edge=Edge.RISING,
                                    sample_mode=AcquisitionType.FINITE, samps_per_chan=int(n_samples))
    if start_pfi:
        task.triggers.start_trigger.cfg_dig_edge_start_trig(start_pfi, trigger_edge=Edge.RISING)
    task.start()
    task._n_expected = int(n_samples)
    task._timeout = timeout
    return task


def read_plm_clocked(task):
    try:
        v = np.array(task.read(number_of_samples_per_channel=task._n_expected,
                               timeout=task._timeout))
    finally:
        task.close()
    return v


# ----------------------------------------------------------------------- validation
def validate_with_camera(camera, n_frames=300, exposure_us=None, monitor=None,
                         roi_radius=12, save_folder=None):
    """Static hologram, analyser passing one channel (or both spots on screen).
    Software-triggers n_frames, records the mean photodiode voltage during each
    exposure, and compares the camera spot sums with the photodiode.  Prints the
    correlation and the residual fluctuation after normalisation."""
    from pypylon import pylon
    from scipy.ndimage import gaussian_filter
    own = monitor is None
    mon = monitor or LaserMonitor().start()
    time.sleep(0.3)
    try:
        if camera.IsGrabbing():
            camera.StopGrabbing()
        if exposure_us is not None:
            camera.ExposureTimeAbs.SetValue(float(exposure_us))
        exp_s = camera.ExposureTimeAbs.GetValue() * 1e-6
        camera.TriggerSelector.SetValue("FrameStart")
        camera.TriggerMode.SetValue("On")
        camera.TriggerSource.SetValue("Software")
        camera.StartGrabbingMax(n_frames)
        frames, pd, ts = [], [], []
        for _ in range(n_frames):
            camera.WaitForFrameTriggerReady(1000, pylon.TimeoutHandling_ThrowException)
            t0 = time.perf_counter()
            camera.TriggerSoftware.Execute()
            r = camera.RetrieveResult(5000, pylon.TimeoutHandling_ThrowException)
            frames.append(r.Array.astype(float))
            r.Release()
            pd.append(mon.mean_between(t0, t0 + exp_s))
            ts.append(t0)
        camera.StopGrabbing()
    finally:
        camera.TriggerMode.SetValue("Off")
        camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
        if own:
            mon.stop()
    a = np.array(frames)
    pd = np.array(pd)
    ts = np.array(ts) - ts[0]
    ref = gaussian_filter(a.mean(0), 1.5)
    cy, cx = np.unravel_index(np.argmax(ref), ref.shape)
    yy, xx = np.indices(ref.shape)
    r = np.hypot(yy - cy, xx - cx)
    roi, ring = r <= roi_radius, (r > roi_radius + 3) & (r <= roi_radius + 13)
    S = np.array([(f[roi] - np.median(f[ring])).sum() for f in a])
    corr = np.corrcoef(S, pd)[0, 1]
    norm = S / pd
    noise = np.sqrt(roi.sum()) * 1.2 / S.mean()
    out = dict(corr=float(corr), cv_raw=float(S.std() / S.mean()),
               cv_norm=float(norm.std() / norm.mean()), cv_pd=float(pd.std() / pd.mean()),
               camera_noise_floor=float(noise), pd_mean_V=float(pd.mean()),
               peak_DN=float(a[:, roi].max()))
    print(f"Photodiode {out['pd_mean_V']:.3f} V; camera peak {out['peak_DN']:.0f} DN")
    print(f"camera spot sum fluctuation {out['cv_raw'] * 100:.2f} %, photodiode {out['cv_pd'] * 100:.2f} %, "
          f"correlation {corr:.3f}")
    print(f"after dividing by the photodiode: {out['cv_norm'] * 100:.2f} % "
          f"(camera noise floor ~{noise * 100:.2f} %)")
    if save_folder:
        import os
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        os.makedirs(save_folder, exist_ok=True)
        fig, ax = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
        ax[0].plot(ts, S / S.mean(), label="camera spot sum")
        ax[0].plot(ts, pd / pd.mean(), label="photodiode")
        ax[0].legend(); ax[0].set_ylabel("relative")
        ax[1].plot(ts, norm / norm.mean(), color="k")
        ax[1].set_ylabel("camera / photodiode"); ax[1].set_xlabel("time (s)")
        fig.tight_layout(); fig.savefig(os.path.join(save_folder, "photodiode_validation.png"))
        plt.close(fig)
        np.savez(os.path.join(save_folder, "photodiode_validation.npz"), t=ts, S=S, pd=pd)
    return out


if __name__ == "__main__":
    with LaserMonitor() as mon:
        time.sleep(10.5)
        t, v = mon.history()
    print(f"{len(v)} samples over {t[-1] - t[0]:.1f} s")
    print(f"mean {v.mean():.4f} V, rms {v.std() * 1e3:.2f} mV ({v.std() / abs(v.mean()) * 100:.2f} %), "
          f"min {v.min():.4f}, max {v.max():.4f} V")
    if v.max() > 9.5:
        print("WARNING: near the +10 V input limit - lower the photodiode gain")
    sl = v[: len(v) // 100 * 100].reshape(-1, 100).mean(axis=1)      # 10 ms means
    print(f"10 ms averages: rms {sl.std() / abs(sl.mean()) * 100:.2f} %")
