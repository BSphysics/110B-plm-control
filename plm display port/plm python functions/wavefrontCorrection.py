
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter


class SuperPixelScanError(RuntimeError):
    pass


def _find_marker(all_images, search=400, n_marker=24):
    """Locate the 24-frame ON/OFF/ON/OFF start marker (superPixelSetInit) from the
    frame-total intensity.  Saturation does not matter: the test is only that the
    12 OFF frames are dark (PLM showing a flat phase, no light in the spot) and the
    12 ON frames are clearly brighter.  The first window that passes is used.

    Returns (k, on, off, S): k is the first marker frame, so the super-pixel scan
    starts at k + n_marker."""
    n = min(search, len(all_images) - n_marker)
    S = all_images[:n + n_marker].reshape(n + n_marker, -1).astype(float).sum(axis=1)
    npix = all_images[0].size
    darkest = np.sort(S)[:12]
    dark = np.median(darkest)
    pix_sd = np.std(all_images[int(np.argmin(S))].astype(float))
    sd = max(np.std(darkest), pix_sd * np.sqrt(npix), 1.0)
    best = None
    for k in range(n):
        on, off = S[k:k + n_marker:2], S[k + 1:k + n_marker:2]
        contrast = on.min() - dark
        c = contrast - 5 * (off.max() - dark)
        if best is None or c > best[1]:
            best = (k, c)
        # ON frames well above the dark level; OFF frames need not be perfectly dark
        # (a faint residual spot is fine) but must stay below 20 % of the ON contrast
        if contrast > 10 * sd and (off.max() - dark) < 0.2 * contrast:
            return k, on, off, S
    raise SuperPixelScanError(
        f"start marker not found: no 24-frame window with 12 dark OFF frames and 12 bright ON "
        f"frames (best score {best[1]:.0f} counts at image {best[0]}; dark level {dark:.0f}, "
        f"frame noise {sd:.0f}).  Signal too dim, or the PLM sequence did not start.")


def wavefront_correction(all_images, saveFolder, beamName, phase_window=1):
    """Super-pixel phase retrieval.

    phase_window: half-width (px) of the box around the spot centre averaged for the
    phase-stepping signal (1 -> 3x3).  Averaging a few pixels improves dim scans;
    the reference/test interference is uniform over this small region."""
    print('\nCalculating phase correction pattern...')
    superPixelSize = 64
    xSuperPixels = int(np.ceil(1358 / superPixelSize))
    ySuperPixels = int(np.ceil(800 / superPixelSize))
    totalNumberofSuperPixels = xSuperPixels * ySuperPixels

    referenceSuperPixel_yPosition = 6
    referenceSuperPixel_xPosition = 10

    all_images = np.asarray(all_images)
    full = 255.0 if all_images.max() <= 255 else 4095.0

    # --- 1. sequence start from the ON/OFF marker (robust to saturation) ----------
    k, on, off, S_all = _find_marker(all_images)
    first = k + 24
    print(f'Start marker found at image {k}; first image used in sequence = {first}')

    plt.figure(figsize=(8, 3))
    S = all_images[:min(len(all_images), first + 60)].reshape(-1, all_images[0].size).sum(axis=1)
    plt.plot(S, '.-', ms=3)
    plt.axvspan(k, first - 0.5, color='orange', alpha=0.3, label='marker')
    plt.axvline(first, color='r', label='scan start')
    plt.xlabel('image index'); plt.ylabel('frame total (DN)'); plt.legend()
    plt.tight_layout(); plt.savefig(saveFolder + r'\Marker detection.png'); plt.close('all')

    spScan = all_images[first:]
    need = 5 * totalNumberofSuperPixels
    if len(spScan) < need:
        raise SuperPixelScanError(f"only {len(spScan)} images after the marker, need {need} - "
                                  f"increase countOfImagesToGrab or check for missed triggers")
    spScan = spScan[:need]

    int_imgs = spScan[0::5]                                            # test super-pixel alone
    phase_step_imgs = spScan.reshape(totalNumberofSuperPixels, 5, *spScan.shape[1:])[:, 1:]

    # --- 2. spot centre from the mean ON marker frame ----------------------------------
    marker_on = all_images[k:first:2].astype(float).mean(axis=0)
    sm = gaussian_filter(marker_on, 3)
    mask = sm > max(5.0, 0.2 * sm.max())
    if mask.sum() == 0:
        raise SuperPixelScanError("marker frames contain no spot - signal too dim")
    rows, cols = np.indices(sm.shape)
    centroid_x = np.sum(cols * sm * mask) / np.sum(sm * mask)
    centroid_y = np.sum(rows * sm * mask) / np.sum(sm * mask)
    cx, cy = int(np.round(centroid_x)), int(np.round(centroid_y))

    plt.figure()
    plt.imshow(marker_on, cmap='gray')
    plt.scatter(centroid_x, centroid_y, color='red', s=5, label="Centroid")
    plt.legend(); plt.title("Centroid test (mean ON marker frame)")
    plt.savefig(saveFolder + r'\Centroid test.png'); plt.close('all')

    # --- 3. signal-level diagnostics ------------------------------------------------
    w = phase_window
    ys = slice(max(cy - w, 0), cy + w + 1)
    xs = slice(max(cx - w, 0), cx + w + 1)
    steps = phase_step_imgs[:, :, ys, xs].astype(float)              # (nSP, 4, h, w)
    sat_frac = np.mean(steps >= 0.98 * full)
    peak_steps = steps.max()
    trace = steps.mean(axis=(2, 3))                                    # (nSP, 4)
    F = np.fft.fft(trace, axis=1)
    modulation = 2 * np.abs(F[:, 1]) / 4                               # fringe amplitude (DN)
    # noise of a 4-step fit from the component that should be ~0 for a sinusoid
    noise = np.median(np.abs(F[:, 2])) / 4 + 1e-9
    snr = np.median(modulation) / noise
    print(f"Phase-step signal at spot centre: peak {peak_steps:.0f} DN, "
          f"median fringe amplitude {np.median(modulation):.1f} DN, SNR ~{snr:.1f}, "
          f"saturated samples {sat_frac * 100:.1f} %")
    if sat_frac > 0.01:
        print("WARNING: phase-step frames saturate at the spot centre - the phases of the "
              "brightest super-pixels are biased.  Reduce exposure / add attenuation.")
    if snr < 3 and sat_frac <= 0.01:
        print("WARNING: phase-step signal is close to the noise - the phase map will be noisy. "
              "Increase exposure / remove attenuation.")
    if on.max() / all_images[k].size >= 0.9 * full:
        print("Note: marker frames are near saturation (does not affect the start detection).")

    fig, axes = plt.subplots(4, 5, figsize=(15, 12))
    for i, ax in enumerate(axes.flat):
        j = min(100 + i // 4, len(phase_step_imgs) - 1)
        ax.imshow(phase_step_imgs[j, i % 4], cmap='gray')
        ax.set_title(f"SP {j} step {i % 4}"); ax.axis('off')
    plt.tight_layout(); plt.savefig(saveFolder + r'\Phase stepping images.png'); plt.close('all')

    fig, axes = plt.subplots(4, 5, figsize=(15, 12))
    for i, ax in enumerate(axes.flat):
        j = min(i + 50, len(int_imgs) - 1)
        ax.imshow(int_imgs[j], cmap='gray'); ax.set_title(f"SP {j}"); ax.axis('off')
    plt.tight_layout(); plt.savefig(saveFolder + r'\Intensity images.png'); plt.close('all')

    # --- 4. intensity map ------------------------------------------------------------
    window_size = 10
    x_min = max(cx - window_size, 0); x_max = min(cx + window_size + 1, sm.shape[1])
    y_min = max(cy - window_size, 0); y_max = min(cy + window_size + 1, sm.shape[0])
    spIntensities1D = np.sum(int_imgs[:, y_min:y_max, x_min:x_max].astype(float), axis=(1, 2))
    spIntensities = spIntensities1D.reshape(ySuperPixels, xSuperPixels)

    # --- 5. phase map ------------------------------------------------------------------
    phase_array = np.angle(F[:, 1]).reshape(ySuperPixels, xSuperPixels)
    phase_array[referenceSuperPixel_yPosition, referenceSuperPixel_xPosition + 1] = 0

    from mpl_toolkits.axes_grid1 import make_axes_locatable
    fig, axes = plt.subplots(1, 2, figsize=(10, 6))
    axes[0].imshow(spIntensities, cmap='gray'); axes[0].set_title('Intensity map'); axes[0].axis('off')
    im = axes[1].imshow(phase_array, cmap='jet')
    cax = make_axes_locatable(axes[1]).append_axes("right", size="5%", pad=0.05)
    fig.colorbar(im, cax=cax).set_label("Phase (Rads)")
    axes[1].set_title(f'Phase map (fringe SNR ~{snr:.1f})'); axes[1].axis('off')
    plt.savefig(saveFolder + r'\amplitude and phase maps.png'); plt.close('all')

    PLM_phase_array = np.kron(phase_array, np.ones((superPixelSize, superPixelSize),
                                                   dtype=phase_array.dtype))[:800, :1358]
    np.savetxt(saveFolder + r'\_' + beamName + 'correction_phase_array.csv',
               PLM_phase_array, delimiter=',', fmt='%.8f')
    return phase_array, dict(first_image=first, snr=float(snr),
                             saturated_fraction=float(sat_frac), peak_DN=float(peak_steps))
