#!/usr/bin/env python
"""
Generate 2FSK, 4FSK, and MSK signals matching RML2018.01A format.

Channel model (from GNU Radio benchmark used for RML2018):
  - Rician multipath fading (K=10dB, 6 taps, exponential decay)
  - Carrier frequency offset (±1% of symbol rate)
  - Sample timing drift
  - AWGN at specified SNR

Each modulation: 4096 samples × 26 SNR levels (-20..+30 dB, step 2)
Total: 3 × 4096 × 26 = 319,488 samples

Output HDF5 format (matching RML2018):
  X: (n, 1024, 2) float32  — I/Q samples
  Y: (n, 3) int64 one-hot   — [2FSK, 4FSK, MSK]
  Z: (n, 1) int64           — SNR in dB

Optimized: batch preprocessing, vectorized per-sample per-SNR loops.
"""

import os
import sys
import time
import numpy as np
from scipy import signal

try:
    import h5py
except ImportError:
    print("Need h5py. Run: pip install h5py")
    sys.exit(1)

# ─── Constants ─────────────────────────────────
N_SAMPLES = 1024
SPS = 8                     # samples per symbol
N_SYMBOLS = N_SAMPLES // SPS  # 128

SNR_MIN, SNR_MAX, SNR_STEP = -20, 30, 2
SNR_LIST = list(range(SNR_MIN, SNR_MAX + 1, SNR_STEP))  # 26
EXAMPLES_PER_CLASS_SNR = 4096

# Symbol rate normalized to 1.0
SYMBOL_RATE = 1.0
FS = SYMBOL_RATE * SPS

# RML2018 channel parameters
RICIAN_K_DB = 10.0
NUM_TAPS = 6
CFO_MAX = 0.01              # max CFO as fraction of symbol rate
TIMING_DRIFT_MAX = 0.5      # max timing offset in samples

# Modulation indices
FSK_H = 1.0                 # modulation index for FSK
MSK_H = 0.5                 # MSK = CPFSK with h=0.5

OUTPUT_PATH = r"E:\datasets\RML2018_FSK_MSK_supplement.hdf5"
RNG = np.random.RandomState(42)


# ─── FSK Baseband Generation ───────────────────

def cpfsk_modulate(symbols, h, sps):
    """
    CPFSK modulation: phase-continuous frequency shift keying.
    symbols: array of ±1 (binary) or multi-level values
    h: modulation index (= Δf × T)
    sps: samples per symbol
    """
    n = len(symbols)
    t = np.arange(n * sps) / (sps * SYMBOL_RATE)
    freq_dev = h / (2.0 * SYMBOL_RATE)

    upsampled = np.repeat(symbols, sps)
    phase = 2 * np.pi * freq_dev * np.cumsum(upsampled) / FS
    phase = np.concatenate([[0], phase[:-1]])

    return np.exp(1j * phase)


def generate_batch_cpfsk(mod_type, n_examples, rng):
    """
    Generate n_examples baseband signals of given mod_type.
    Returns: (n_examples, N_SAMPLES) complex array
    """
    # Pre-generate all bits at once
    n_symbols_total = n_examples * (N_SYMBOLS + 4)  # +4 guard
    
    if mod_type == '2FSK':
        bits = rng.randint(0, 2, size=n_symbols_total)
        symbols = 2 * bits - 1  # {-1, +1}
        h = FSK_H
    elif mod_type == '4FSK':
        bits2 = rng.randint(0, 2, size=n_symbols_total * 2)
        # Enforce even length
        bits2 = bits2[:2 * (len(bits2) // 2)]
        dibits = bits2[::2] * 2 + bits2[1::2]
        symbols = 2 * dibits - 3  # {-3, -1, +1, +3}
        h = FSK_H
    elif mod_type == 'MSK':
        bits = rng.randint(0, 2, size=n_symbols_total)
        symbols = 2 * bits - 1  # {-1, +1}
        h = MSK_H
    else:
        raise ValueError(f"Unknown: {mod_type}")
    
    # Modulate the entire long sequence
    full_sig = cpfsk_modulate(symbols, h, SPS)
    
    # Slice into windows (staggered starting positions for diversity)
    sigs = np.zeros((n_examples, N_SAMPLES), dtype=complex)
    for i in range(n_examples):
        start = rng.randint(0, len(full_sig) - N_SAMPLES)
        sigs[i] = full_sig[start:start + N_SAMPLES]
    
    return sigs


# ─── Channel Model ─────────────────────────────

def rician_multipath_batch(sigs, rician_k_db, num_taps, rng):
    """
    Apply Rician multipath fading to a batch of signals.
    sigs: (n, N_SAMPLES) complex array
    """
    n, ns = sigs.shape
    K_lin = 10 ** (rician_k_db / 10.0)
    los_power = K_lin / (K_lin + 1.0)
    scat_power = 1.0 / (K_lin + 1.0)
    tap_power = scat_power / num_taps
    
    out = np.zeros_like(sigs)
    
    for i in range(n):
        # LOS path (deterministic)
        out[i] = np.sqrt(los_power) * sigs[i]
        
        # Multipath taps with Rayleigh fading and exponential decay
        for t in range(num_taps):
            decay = np.exp(-t / (num_taps * 0.3))
            tap = np.sqrt(tap_power) * (rng.randn(ns) + 1j * rng.randn(ns))
            
            if t == 0:
                out[i] += decay * tap * sigs[i]
            else:
                delayed = np.zeros(ns, dtype=complex)
                delayed[t:] = sigs[i, :-t]
                out[i] += decay * tap * delayed
    
    return out


def apply_cfo_batch(sigs, cfo_range, rng, fs):
    """Apply random CFO to each signal in batch."""
    n, ns = sigs.shape
    t = np.arange(ns) / fs
    
    out = np.zeros_like(sigs)
    for i in range(n):
        cfo = rng.uniform(-cfo_range, cfo_range)
        rotation = np.exp(1j * 2 * np.pi * cfo * t)
        out[i] = sigs[i] * rotation
    
    return out


def apply_timing_drift_batch(sigs, drift_max, rng):
    """Apply random timing drift (linear interpolation)."""
    n, ns = sigs.shape
    out = np.zeros_like(sigs)
    
    for i in range(n):
        drift = rng.uniform(-drift_max, drift_max)
        if abs(drift) < 1e-8:
            out[i] = sigs[i].copy()
            continue
        
        t_out = np.arange(ns)
        t_in = t_out - drift
        t_in = np.clip(t_in, 0, ns - 1)
        fl = np.floor(t_in).astype(int)
        cl = np.minimum(fl + 1, ns - 1)
        frac = t_in - fl
        
        out[i] = (1 - frac) * sigs[i, fl] + frac * sigs[i, cl]
    
    return out


def add_awgn_batch(sigs, snr_db):
    """Add AWGN at specified SNR (same SNR for entire batch)."""
    # Signal power per sample
    sig_power = np.mean(np.abs(sigs) ** 2, axis=1, keepdims=True)
    snr_lin = 10 ** (snr_db / 10.0)
    noise_power = sig_power / snr_lin
    
    noise = np.sqrt(noise_power / 2) * (
        np.random.randn(*sigs.shape) +
        1j * np.random.randn(*sigs.shape)
    )
    
    return sigs + noise


def normalize_batch(sigs):
    """Normalize each signal to unit power."""
    power = np.mean(np.abs(sigs) ** 2, axis=1, keepdims=True)
    power = np.where(power < 1e-12, 1.0, power)
    return sigs / np.sqrt(power)


# ─── Main Generation ──────────────────────────

def generate_mod_snr(mod_type, snr_db, n_examples, rng):
    """
    Generate n_examples for one (modulation, SNR) pair.
    Returns: (n_examples, N_SAMPLES) complex array
    """
    # Generate baseband
    sigs = generate_batch_cpfsk(mod_type, n_examples, rng)
    
    # Normalize to unit power
    sigs = normalize_batch(sigs)
    
    # Channel impairments (order matters, matching GNU Radio)
    sigs = rician_multipath_batch(sigs, RICIAN_K_DB, NUM_TAPS, rng)
    sigs = apply_cfo_batch(sigs, CFO_MAX, rng, FS)
    sigs = apply_timing_drift_batch(sigs, TIMING_DRIFT_MAX, rng)
    sigs = normalize_batch(sigs)  # re-normalize after channel
    sigs = add_awgn_batch(sigs, snr_db)
    
    return sigs


def generate():
    mods = ['2FSK', '4FSK', 'MSK']
    n_mods = len(mods)
    n_snrs = len(SNR_LIST)
    total = n_mods * n_snrs * EXAMPLES_PER_CLASS_SNR
    
    print(f"Generate {total} samples:")
    print(f"  Modulations: {mods}")
    print(f"  SNR: {SNR_MIN} to {SNR_MAX} dB ({n_snrs} levels)")
    print(f"  Per (mod, SNR): {EXAMPLES_PER_CLASS_SNR}")
    print(f"  Samples: {N_SAMPLES} I/Q × {SPS} SPS = {N_SYMBOLS} symbols")
    print(f"  Output: {OUTPUT_PATH}")
    
    # Pre-allocate
    X = np.zeros((total, N_SAMPLES, 2), dtype=np.float32)
    Y = np.zeros((total, n_mods), dtype=np.int64)
    Z = np.zeros((total, 1), dtype=np.int64)
    
    idx = 0
    t_start = time.perf_counter()
    
    for mi, mod in enumerate(mods):
        for si, snr in enumerate(SNR_LIST):
            # Generate batch
            sig_c = generate_mod_snr(mod, snr, EXAMPLES_PER_CLASS_SNR, RNG)
            
            # Write to output arrays
            end = idx + EXAMPLES_PER_CLASS_SNR
            X[idx:end, :, 0] = sig_c.real.astype(np.float32)
            X[idx:end, :, 1] = sig_c.imag.astype(np.float32)
            Y[idx:end, mi] = 1
            Z[idx:end, 0] = snr
            
            idx = end
            
            # Progress
            if si % 5 == 4 or si == n_snrs - 1:
                elapsed = time.perf_counter() - t_start
                done = idx
                rate = done / elapsed if elapsed > 0 else 0
                pct = 100.0 * done / total
                eta = (total - done) / rate if rate > 0 else 0
                
                mod_pct = 100.0 * (mi * n_snrs + si + 1) / (n_mods * n_snrs)
                print(f"  [{mod}] SNR={snr:+3d}dB  "
                      f"| total: {done:>7d}/{total} ({pct:.1f}%) "
                      f"| {rate:.0f} samples/s "
                      f"| ETA: {eta/60:.1f}min")
    
    elapsed = time.perf_counter() - t_start
    print(f"\n++ Generation complete in {elapsed/60:.1f} min!")
    print(f"   X: {X.shape}  Y: {Y.shape}  Z: {Z.shape}")
    
    # Save with compression
    print(f"\nSaving to {OUTPUT_PATH}...")
    save_start = time.perf_counter()
    with h5py.File(OUTPUT_PATH, 'w') as f:
        f.create_dataset('X', data=X, compression='gzip', compression_opts=6,
                         chunks=(4096, N_SAMPLES, 2))
        f.create_dataset('Y', data=Y, compression='gzip', compression_opts=6,
                         chunks=(4096, n_mods))
        f.create_dataset('Z', data=Z, compression='gzip', compression_opts=6,
                         chunks=(4096, 1))
    
    save_time = time.perf_counter() - save_start
    file_size = os.path.getsize(OUTPUT_PATH)
    print(f"++ Saved! {file_size / 1024**3:.2f} GB (save: {save_time:.1f}s)")
    
    # Validation
    print(f"\nValidation:")
    with h5py.File(OUTPUT_PATH, 'r') as f:
        print(f"  X: {f['X'].shape}, dtype={f['X'].dtype}")
        print(f"  Y: {f['Y'].shape}, dtype={f['Y'].dtype}")
        print(f"  Z: {f['Z'].shape}, dtype={f['Z'].dtype}")
        
        y_flat = np.argmax(f['Y'][:], axis=1)
        for mi, mod in enumerate(mods):
            cnt = int(np.sum(y_flat == mi))
            print(f"  {mod}: {cnt}")
        
        z_vals = np.unique(f['Z'][:])
        print(f"  SNR: {z_vals.tolist()}")
        print(f"  SNR count: {len(z_vals)}")
    
    print(f"\nDone!")


if __name__ == '__main__':
    t0 = time.perf_counter()
    generate()
    print(f"Total wall time: {(time.perf_counter() - t0)/60:.1f} min")
