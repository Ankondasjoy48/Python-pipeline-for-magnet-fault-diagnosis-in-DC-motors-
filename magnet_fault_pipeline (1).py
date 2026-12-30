"""
================================================================================
Cross-Modality Magnet-Fault Diagnosis -- v14 (paper-ready export)
================================================================================
Acoustic (smartphone, brushed PM DC motor, magnet debonding)
  + Electrical (DUDU-BLDC current/tachometer features, 4 fault classes)

--------------------------------------------------------------------------
WHAT v11 MERGES, AND WHAT IT CORRECTS IN v10
--------------------------------------------------------------------------
v11 = v9's confound machinery + the three things v10 added that are worth
keeping, with three corrections.

KEPT FROM v10
  * 64 mel bands instead of 32.
  * A convolutional embedding of the log-mel patch, which is a genuinely
    different representation from pooled mel statistics.
  * Deep CORAL (a trained non-linear alignment) alongside the closed-form
    CORAL, and a DUDU loader that can assemble the dataset from
    healthy.csv + faulty.csv when motors.csv is absent.

CORRECTED IN v10
  1. `FrozenPANNsBackbone` is NOT PANNs and is not pretrained. It is three
     randomly-initialised Conv2d blocks with `eval()` and `no_grad()`, so
     its output is a RANDOM (if nonlinear) projection of the log-mel
     patch. Random convolutional features are a legitimate baseline --
     they are not nothing -- but calling them PANNs in a paper would be a
     false claim, and a reviewer who checked the code would find it
     immediately. v11 renames the class `RandomConvEncoder`, documents
     what it is, and provides an explicit hook for loading real pretrained
     weights if you install a PANNs/CED checkpoint.
  2. v10 DROPS the `Experiment ID` column as junk. That column is the run
     identifier this project has needed since the 0.957-vs-0.630 leakage
     gap appeared: it is the only way to group DUDU rows by physical run
     instead of by my arbitrary chunk heuristic. v11 recovers it from
     healthy.csv / faulty.csv by matching feature rows, and uses it as the
     CV group when the match succeeds.
  3. v10 reports transfer AUC with no permutation null and no confound
     stage at all. Its headline result -- log-mel classifying 20/20
     recordings while the physics-informed envelope representation manages
     0.600 -- is the exact signature of a session confound, and v10 has no
     way to detect one. v9's session inference, quiet-window probe,
     out-of-band probe and session-level nulls are therefore retained as
     the stages that run FIRST.

Also note about Deep CORAL: it uses the unlabelled acoustic features
during training (transductive adaptation). That is standard for CORAL and
no labels leak, but it must be stated in the methods section.

--------------------------------------------------------------------------
WHY v9 EXISTS
--------------------------------------------------------------------------
The v8 run produced a result that is too good to accept at face value:
generic log-mel statistics classified all 20 recordings correctly
(per-recording 1.000, permutation p = 0.005), while the physics-informed
envelope representation -- the one built specifically to detect air-gap
modulation -- reached only 0.600.

That ordering is backwards. If debonding produced a mechanical signature,
the demodulated representation should beat a generic mel filterbank, not
lose to it by 0.4. The pattern instead fits a SESSION CONFOUND: if all
ten debonded recordings were captured in one sitting and all ten repaired
in another, then room tone, phone placement and background noise predict
the label perfectly, and log-mel is an excellent room-tone detector.
Recording-grouped CV does not protect against this, because the confound
lives one level above the recording.

v9 therefore adds, as first-class stages:

  * SESSION INFERENCE from file timestamps (and the vibration tables'
    "Date & Time" column), with a session x label contingency report. If
    session predicts condition perfectly, the acoustic result is
    UNIDENTIFIABLE from this corpus and v9 says so in plain terms rather
    than reporting an accuracy.
  * QUIET-WINDOW PROBE: classify using only the lowest-energy windows,
    where the motor contributes least. Room tone that predicts the magnet
    state is not the magnet state.
  * OUT-OF-BAND PROBE: classify using only mel bands far from the
    commutation region. Same logic, frequency-domain version.
  * SESSION-LEVEL PERMUTATION NULL, used automatically whenever sessions
    are detected, because a recording-level null is anti-conservative
    when the true unit of independence is the session.

It also adds the two capabilities the externally-written "v10" run
demonstrated, so they can be evaluated under this file's protocol:

  * LEARNED EMBEDDING representation (`deep_emb`): an UNSUPERVISED
    autoencoder bottleneck over the log-mel block (torch if available,
    PCA otherwise). Unsupervised matters -- it never sees a label, so it
    cannot be tuned into the confound.
  * DEEP CORAL transfer alongside the closed-form CORAL of v8.

A caution carried over from v8: any permutation test must recompute its
CV folds for each shuffled labelling. Folds stratified on the true labels
give the real run balanced folds and every permuted run whatever the
shuffle produced, which depresses the null and manufactures significance.
p-values sitting exactly at the 1/(n+1) floor are the symptom.

--------------------------------------------------------------------------
INHERITED FROM v8
--------------------------------------------------------------------------
The v5-v7 runs on the real data established four things:

  (1) leave-one-recording-out debonding accuracy 0.668 sits INSIDE its
      group-level permutation null (p = 0.0597);
  (2) a single 0.8 s window identifies its source recording with 0.983
      accuracy, and recording identity is perfectly confounded with the
      condition label (one recording per condition);
  (3) NO recording shows a spectral peak at order 1.0 (median peak order
      1.23, prominence 1.2x), so the "order tracking" of Section 5.1 was
      a no-op and every 1x/2x/3x feature was reading noise;
  (4) DUDU 4-class accuracy falls 0.957 -> 0.630 between a random split
      and an order-preserving block split.

Each of these has a standard answer in the literature, and none of the
answers is "tune the classifier". This file implements the answers.

--------------------------------------------------------------------------
WHAT THE LITERATURE CHANGED, POINT BY POINT
--------------------------------------------------------------------------
1. PHYSICS: this is a BRUSHED motor. Its dominant periodicity is
   commutation -- one ripple per commutator segment per revolution -- not
   shaft rotation. Looking for a 1x peak was looking in the wrong place.
   v8 estimates the shaft rate with a many-harmonic comb search (so the
   strong K-th commutation tooth anchors the estimate), identifies the
   dominant order K, and then looks for debonding where an air-gap
   asymmetry actually shows up: as SIDEBANDS at K +/- 1x, K +/- 2x.

2. DEMODULATION: rotating-machinery practice for "the fault frequency is
   not visible in the raw spectrum" is not to give up but to select a
   resonant band (kurtogram / Fast Kurtogram, Antoni & Randall) and take
   the SQUARED ENVELOPE SPECTRUM of that band. v8 implements a small
   kurtogram and computes envelope-order features from the selected band.
   Following the cyclostationarity literature, CYCLIC kurtosis (kurtosis
   of the envelope) is preferred over raw impulsiveness, which "is
   potentially misleading and not uniquely attributable" to the fault.

3. PROBLEM FRAMING: with 10 healthy and 10 faulty recordings, supervised
   binary classification lets the model exploit the recording
   fingerprint. The machine-condition-monitoring literature (DCASE Task 2
   since 2020) instead models NORMAL data and scores deviation. v8's
   primary acoustic experiment is one-class: fit on re-bonded recordings
   only, score every recording leave-one-recording-out, and evaluate a
   recording-level AUC over n = 20. A recording fingerprint cannot help
   a detector that never saw a fault label to correlate it with.

4. RECORDING = DOMAIN: DCASE treats recording-device/placement change as
   a domain shift to be generalized over, not as noise. v8 offers
   per-recording feature normalization (the analogue of cepstral mean
   normalization), which removes any constant per-recording offset,
   and reports every result with and without it.

5. REPRESENTATION ABLATION: "were the 13 summary features too coarse?"
   is answered by running FOUR representations through one identical
   protocol -- shared stats, order-spectrum bands, envelope-order bands
   (+ physical sideband ratios), and log-mel statistics -- rather than by
   arguing. An optional hook is provided for pretrained audio embeddings
   (PANNs/CED-style), which the ASD literature reports as the strongest
   front end in data-limited regimes.

6. EVALUATION: recording-level splits, group-level permutation nulls and
   bootstrap confidence intervals are now the standard in leakage-aware
   fault-diagnosis benchmarking. For the electrical branch, the
   order-preserving BLOCK split is reported as the headline number
   because it is the only one that answers "will this work on a new run".

7. TRANSFER, MADE ANSWERABLE: the two datasets have disjoint label sets,
   so "train on one, test on the other" was undefined. Binarizing DUDU
   (Healthy vs. any damage) gives both domains the SAME binary task,
   healthy vs. faulty. v8 therefore performs a genuine cross-domain
   test: train on electrical, align with CORAL, evaluate on acoustic
   recordings -- with its own permutation null.

--------------------------------------------------------------------------
OUTPUTS
--------------------------------------------------------------------------
results/
  data_audit.txt              what was found on disk
  acoustic_frontend.csv       per-recording speed/K/kurtogram diagnostics
  features_<repr>.csv         each representation
  supervised_<repr>.csv       grouped-CV results per representation
  oneclass_scores.csv         recording-level anomaly scores
  dudu_results.csv            grouped + block-split + baseline models
  transfer_results.json       cross-domain (binarized) transfer
  REPORT.md                   everything, with p-values and CIs

Usage
    python magnet_pipeline_v8.py --stage audit  --root "e:/Research/Haider Sir"
    python magnet_pipeline_v8.py --stage all    --root "e:/Research/Haider Sir"
    python magnet_pipeline_v8.py --stage all    --root "..." --recording_norm

Dependencies: numpy pandas scipy scikit-learn matplotlib
              (optional: soundfile/librosa for non-WAV, xlrd for .xls,
               torch only if you enable the embedding hook)
================================================================================
"""

from __future__ import annotations

import os
import re
import sys
import json
import math
import time
import argparse
import warnings
import traceback
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as sstats
from scipy.fft import rfft, rfftfreq, irfft
from scipy.signal import hilbert, resample_poly

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             cohen_kappa_score, confusion_matrix)
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")

try:
    from sklearn.model_selection import StratifiedGroupKFold
    SGKF_OK = True
except Exception:
    SGKF_OK = False

try:
    import soundfile as sf
    SF_OK = True
except Exception:
    SF_OK = False

try:
    import librosa
    LIBROSA_OK = True
except Exception:
    LIBROSA_OK = False

from scipy.io import wavfile as scipy_wav

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ==========================================================================
# CONFIG
# ==========================================================================

@dataclass
class Config:
    seed: int = 42
    out_dir: str = "./v8_out"
    root: str = ""
    metadata_csv: str = ""
    motors_csv: str = ""

    # --- acoustic front end ---
    fs_target: int = 22050
    window_sec: float = 0.8
    hop_sec: float = 0.4
    min_window_rms: float = 1e-5

    speed_search: float = 0.35     # +/- fraction around nominal rpm
    n_comb_harmonics: int = 40     # comb teeth used for speed estimation
    max_order: float = 60.0        # order axis upper limit
    n_order_bands: int = 48        # log order-spectrum bands
    n_env_bands: int = 32          # envelope-order-spectrum bands
    env_max_order: float = 12.0    # envelope spectrum order range
    kurtogram_levels: int = 4      # binary-tree depth for band selection
    n_mels: int = 64

    # --- protocol ---
    n_folds: int = 5
    n_permutations: int = 200
    n_bootstrap: int = 2000
    recording_norm: bool = False   # per-recording feature normalization
    n_jobs: int = -1

    # --- electrical branch ---
    dudu_chunks: int = 8
    session_gap_min: float = 30.0   # minutes of silence that starts a new session
    quiet_quantile: float = 0.25    # lowest-energy fraction used by the quiet probe
    embed_dim: int = 16             # unsupervised bottleneck width
    embed_epochs: int = 60
    conv_embed: bool = True         # random-conv embedding of the mel patch
    coral_epochs: int = 120
    coral_lr: float = 1e-3
    coral_lambda: float = 10.0
    coral_hidden: int = 64
    coral_batch: int = 32

    use_cache: bool = True


CFG = Config()

DEBOND_MAP = {"debonded": 1, "debond": 1, "detached": 1, "faulty": 1, "fault": 1,
              "repaired": 0, "rebonded": 0, "re_bonded": 0, "healthy": 0, "normal": 0}
DUDU_MAP = {"healthy": 0, "mech_damage": 1, "elec_damage": 2,
            "mech_elec_damage": 3, "faulty": 1}
DUDU_NAMES = ["Healthy", "Mech_Damage", "Elec_Damage", "Mech_Elec_Damage"]
AUDIO_EXTS = (".wav", ".flac", ".ogg", ".m4a", ".mp3", ".aac")

# The 13 statistics that both modalities can share (used ONLY for the
# cross-domain experiment; the acoustic-only work uses richer sets).
SHARED_STATS = ["mean", "std", "max", "rms", "p2p", "skew", "kurtosis",
                "crest_factor", "spectral_centroid", "spectral_area",
                "harm1x", "harm2x", "harm3x"]

CANON_ALIASES = {
    "mean": ["mean", "average"], "std": ["std", "standard_deviation"],
    "max": ["max", "maximum"], "rms": ["rms", "root_mean_square"],
    "p2p": ["p2p", "peak_to_peak", "ptp"], "skew": ["skew", "skewness"],
    "kurtosis": ["kurtosis", "kurt"], "crest_factor": ["crest_factor", "crest"],
    "spectral_centroid": ["spectral_centroid", "frequency_center", "centroid"],
    "spectral_area": ["spectral_area", "spectrum_area"],
    "harm1x": ["harm1x", "amp_@_1x", "1x_rpm", "1x"],
    "harm2x": ["harm2x", "amp_@_2x", "2x_rpm", "2x"],
    "harm3x": ["harm3x", "amp_@_3x", "3x_rpm", "3x"],
}


def set_seed(s):
    np.random.seed(s)


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p


def nk(s):
    """normalize a column/label string for fuzzy matching"""
    return re.sub(r"[\s\-]+", "_", str(s).strip().lower())


def jdump(obj, path):
    def d(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            v = float(o)
            return None if math.isnan(v) else v
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=d)


def fmt(v, nd=3):
    try:
        f = float(v)
        return "n/a" if not np.isfinite(f) else f"{f:.{nd}f}"
    except Exception:
        return "n/a"


# ==========================================================================
# 1. DISCOVERY + AUDIT
# ==========================================================================

_SKIP = {".git", "__pycache__", "node_modules", ".ipynb_checkpoints"}


def walk_files(root, names=None, exts=None, max_depth=8):
    hits = []
    root = os.path.abspath(root)
    base = root.rstrip(os.sep).count(os.sep)
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if d not in _SKIP and not d.startswith(".")]
        if dp.count(os.sep) - base >= max_depth:
            dn[:] = []
        for f in fn:
            low = f.lower()
            if names and low in names:
                hits.append(os.path.join(dp, f))
            elif exts and low.endswith(exts):
                hits.append(os.path.join(dp, f))
    return sorted(hits)


def _shallowest(paths):
    return sorted(paths, key=lambda p: (p.count(os.sep), len(p), p))[0] if paths else ""


def discover(cfg):
    roots = [r for r in (cfg.root, os.getcwd(),
                         os.path.dirname(os.path.abspath(__file__))) if r and os.path.isdir(r)]
    seen, order = set(), []
    for r in roots:
        a = os.path.abspath(r)
        if a not in seen:
            seen.add(a)
            order.append(a)
    meta, motors = [], []
    for r in order:
        meta += walk_files(r, names={"metadata.csv"})
        motors += walk_files(r, names={"motors.csv"})
        if meta and motors:
            break
    m = cfg.metadata_csv or _shallowest(meta)
    mo = cfg.motors_csv or _shallowest(motors)
    return {"metadata_csv": m, "motors_csv": mo,
            "acoustic_root": os.path.dirname(os.path.dirname(m)) if m else "",
            "dudu_root": os.path.dirname(mo) if mo else "",
            "search_roots": order,
            "meta_candidates": meta, "motors_candidates": motors}


def read_table_any(path, nrows=None):
    """CSV / XLSX / legacy-XLS reader that tries every engine, quietly."""
    import io, contextlib
    if path.lower().endswith((".csv", ".txt", ".tsv")):
        return pd.read_csv(path, nrows=nrows)
    sink, errs = io.StringIO(), []
    for kw in ({}, {"engine": "xlrd"}, {"engine": "openpyxl"}, {"engine": "calamine"}):
        try:
            with contextlib.redirect_stdout(sink):
                return pd.read_excel(path, nrows=nrows, **kw)
        except Exception as e:
            errs.append(f"{kw.get('engine','auto')}: {e}")
    try:
        t = pd.read_html(path)
        if t:
            return t[0]
    except Exception as e:
        errs.append(f"html: {e}")
    for sep in ("\t", ",", ";"):
        try:
            t = pd.read_csv(path, sep=sep, engine="python", nrows=nrows)
            if t.shape[1] > 1:
                return t
        except Exception as e:
            errs.append(f"sep{sep!r}: {e}")
    raise RuntimeError("no reader worked -- " + " | ".join(errs[:3]))


def audit(cfg, paths):
    L = []
    w = L.append
    w("=" * 78)
    w(" DATA AUDIT")
    w("=" * 78)
    w(f"metadata.csv : {paths['metadata_csv'] or '<NOT FOUND>'}")
    w(f"motors.csv   : {paths['motors_csv'] or '<NOT FOUND>'}")
    w(f"acoustic root: {paths['acoustic_root'] or '<n/a>'}")
    w("")
    if paths["metadata_csv"]:
        m = read_table_any(paths["metadata_csv"], nrows=200)
        w(f"metadata columns: {list(m.columns)}   rows(peek)={len(m)}")
        for c in m.columns:
            if m[c].nunique() <= 12:
                w(f"   {c:<24s} {sorted(map(str, m[c].dropna().unique()))}")
        idx = audio_index(paths["acoustic_root"])
        w(f"audio files indexed: {len(set(idx.values()))}")
    if paths["motors_csv"]:
        d = read_table_any(paths["motors_csv"], nrows=300)
        w("")
        w(f"motors.csv columns ({len(d.columns)}):")
        for i, c in enumerate(d.columns):
            w(f"   [{i:2d}] {c}")
        sib = os.path.dirname(paths["motors_csv"])
        w(f"siblings: {sorted(os.listdir(sib))}")
        # look for a run/segment id that would give honest CV grouping
        for f in sorted(os.listdir(sib)):
            if f.lower().endswith(".csv") and f.lower() != "motors.csv":
                try:
                    t = read_table_any(os.path.join(sib, f), nrows=5)
                    w(f"   {f}: columns={list(t.columns)[:12]}"
                      f"{' ...' if len(t.columns) > 12 else ''}")
                except Exception as e:
                    w(f"   {f}: unreadable ({e})")
    w("")
    w(f"runtime: soundfile={SF_OK} librosa={LIBROSA_OK} SGKF={SGKF_OK}")
    return "\n".join(L)


def audio_index(root):
    idx = {}
    if not root or not os.path.isdir(root):
        return idx
    for p in walk_files(root, exts=AUDIO_EXTS):
        idx.setdefault(os.path.basename(p).lower(), p)
        idx.setdefault(os.path.splitext(os.path.basename(p))[0].lower(), p)
    return idx


def resolve_audio(val, root, idx):
    if not isinstance(val, str) or not val.strip():
        return ""
    v = val.strip().replace("\\", "/")
    for c in (os.path.join(root, v), os.path.join(root, *v.split("/")),
              os.path.join(root, "TrimmedWav", *v.split("/"))):
        if os.path.exists(c):
            return c
    b = os.path.basename(v).lower()
    return idx.get(b) or idx.get(os.path.splitext(b)[0], "")


def read_audio(path, target_sr):
    if SF_OK:
        try:
            y, sr = sf.read(path, always_2d=False)
            y = np.asarray(y, float)
            if y.ndim > 1:
                y = y.mean(1)
            return resample(y, sr, target_sr), target_sr
        except Exception:
            pass
    if LIBROSA_OK:
        try:
            y, sr = librosa.load(path, sr=target_sr, mono=True)
            return np.asarray(y, float), sr
        except Exception:
            pass
    if path.lower().endswith(".wav"):
        sr, y = scipy_wav.read(path)
        y = np.asarray(y)
        if y.ndim > 1:
            y = y.mean(1)
        if np.issubdtype(y.dtype, np.integer):
            y = y.astype(float) / float(np.iinfo(y.dtype).max)
        return resample(y.astype(float), sr, target_sr), target_sr
    raise RuntimeError(f"cannot decode {path}; pip install soundfile")


def resample(y, sr_in, sr_out):
    if sr_in == sr_out or sr_in <= 0:
        return y
    g = math.gcd(int(sr_in), int(sr_out))
    return resample_poly(y, sr_out // g, sr_in // g)


# ==========================================================================
# 2. PHYSICS-INFORMED ACOUSTIC FRONT END
# ==========================================================================

def comb_speed_estimate(y, fs, nominal_hz, cfg: Config):
    """
    Estimate the true shaft rate of a BRUSHED motor from a many-tooth
    harmonic comb, and report which order carries the most energy.

    v5-v7 searched for a peak at order 1.0 and found none in any of the 20
    recordings. That is expected physics, not a broken recording: in a
    brush-commutated motor the loud, repeatable event is COMMUTATION -- one
    current/torque ripple each time a commutator segment passes a brush --
    so the dominant acoustic line sits at K x shaft rate, where K is the
    segment count, with the shaft line itself often buried.

    So instead of asking "is there a peak at f_rot?", we ask "which f_rot
    best explains a whole comb of harmonics up to order 40?". The strong
    K-th tooth then anchors the estimate even when the 1st is invisible.

    Returns dict with the estimated shaft rate, the dominant order K, and
    a confidence-like contrast score.
    """
    if not np.isfinite(nominal_hz) or nominal_hz <= 0 or len(y) < 4096:
        return {"shaft_hz": nominal_hz, "dominant_order": np.nan,
                "comb_contrast": np.nan, "shaft_ratio": np.nan}

    x = np.asarray(y, float) - np.mean(y)
    spec = np.abs(rfft(x * np.hanning(len(x))))
    freqs = rfftfreq(len(x), 1.0 / fs)
    df = freqs[1] - freqs[0]
    logspec = np.log1p(spec)
    # broadband floor for contrast: a wide median filter in the log domain
    floor = float(np.median(logspec[freqs > 20]))

    lo = nominal_hz * (1 - cfg.speed_search)
    hi = nominal_hz * (1 + cfg.speed_search)
    cands = np.linspace(lo, hi, 600)

    def tooth(f, k):
        t = k * f
        if t <= 0 or t >= freqs[-1]:
            return None
        j = int(round(t / df))
        w = max(1, int(round(0.03 * f / df)))
        s = slice(max(0, j - w), min(len(logspec), j + w + 1))
        return float(logspec[s].max())

    best_f, best_score = nominal_hz, -np.inf
    for f in cands:
        vals = [tooth(f, k) for k in range(1, cfg.n_comb_harmonics + 1)]
        vals = [v for v in vals if v is not None]
        if len(vals) < 5:
            continue
        score = float(np.mean(vals)) - floor
        if score > best_score:
            best_f, best_score = float(f), score

    # which harmonic is loudest -> commutator segment count estimate
    amps = []
    for k in range(1, cfg.n_comb_harmonics + 1):
        v = tooth(best_f, k)
        amps.append(v if v is not None else -np.inf)
    dominant_order = int(np.argmax(amps)) + 1 if np.isfinite(np.max(amps)) else np.nan

    return {"shaft_hz": best_f, "dominant_order": dominant_order,
            "comb_contrast": float(best_score),
            "shaft_ratio": float(best_f / nominal_hz)}


def kurtogram_band(x, fs, levels=4):
    """
    Miniature kurtogram: split the spectrum into 2^l equal bands for
    l = 1..levels, reconstruct each band, and keep the band whose ENVELOPE
    is most impulsive.

    This is the standard answer to "the fault frequency is invisible in the
    raw spectrum". Impacts ring the structure, so the fault information is
    carried as amplitude modulation inside some resonant band; the
    kurtogram finds that band, and the envelope spectrum of it then shows
    the modulating frequencies. Selecting on the ENVELOPE's kurtosis rather
    than the band signal's (a Protrugram-style criterion) targets
    modulation rather than one-off transients.
    """
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    if n < 256:
        return x, (0.0, fs / 2), 0.0
    X = rfft(x)
    freqs = rfftfreq(n, 1.0 / fs)
    best = (x, (0.0, fs / 2.0), -np.inf)
    for level in range(1, levels + 1):
        nb = 2 ** level
        edges = np.linspace(0, fs / 2.0, nb + 1)
        for b in range(nb):
            lo, hi = edges[b], edges[b + 1]
            mask = (freqs >= lo) & (freqs < hi)
            if mask.sum() < 16:
                continue
            Xb = np.zeros_like(X)
            Xb[mask] = X[mask]
            xb = irfft(Xb, n=n)
            env = np.abs(hilbert(xb))
            if np.std(env) < 1e-12:
                continue
            k = float(sstats.kurtosis(env))
            if k > best[2]:
                best = (xb, (float(lo), float(hi)), k)
    return best


def squared_envelope_spectrum(xb, fs, shaft_hz, cfg: Config):
    """
    Squared envelope spectrum of the selected band, expressed in ORDERS of
    shaft rotation. Peaks here are modulation rates: a magnet whose bond
    has failed perturbs the air gap once per revolution, so it modulates
    the commutation carrier and appears as energy at order 1 (and its
    harmonics) in THIS spectrum -- even though it is invisible in the raw
    spectrum, which is exactly what we observed.
    """
    env = np.abs(hilbert(np.asarray(xb, float))) ** 2
    env = env - env.mean()
    if len(env) < 64 or not np.isfinite(shaft_hz) or shaft_hz <= 0:
        return None, None
    spec = np.abs(rfft(env * np.hanning(len(env))))
    freqs = rfftfreq(len(env), 1.0 / fs)
    orders = freqs / shaft_hz
    grid = np.linspace(0, cfg.env_max_order, 1024)
    if orders[-1] < cfg.env_max_order * 0.5:
        return None, None
    return grid, np.interp(grid, orders, spec, left=0.0, right=0.0)


def _band_log_energies(grid, mag, n_bands, max_order):
    edges = np.linspace(0, max_order, n_bands + 1)
    idx = np.digitize(grid, edges) - 1
    out = np.zeros(n_bands)
    for b in range(n_bands):
        m = idx == b
        out[b] = np.log1p(float(mag[m].mean())) if m.any() else 0.0
    return out


def _peak_ratio(grid, mag, target, tol=0.08):
    """amplitude at a target order divided by the local background"""
    if mag is None or target <= 0 or target > grid[-1]:
        return 0.0
    sel = np.abs(grid - target) <= tol
    if not sel.any():
        return 0.0
    peak = float(mag[sel].max())
    near = (np.abs(grid - target) > tol) & (np.abs(grid - target) < 5 * tol)
    bg = float(np.median(mag[near])) if near.any() else float(np.median(mag))
    return float(peak / (bg + 1e-12))


def mel_filterbank(n_mels, n_fft_bins, fs, fmin=50.0, fmax=None):
    fmax = fmax or fs / 2.0
    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)
    def mel2hz(m):
        return 700.0 * (10 ** (m / 2595.0) - 1.0)
    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    hz = mel2hz(mels)
    freqs = np.linspace(0, fs / 2.0, n_fft_bins)
    fb = np.zeros((n_mels, n_fft_bins))
    for i in range(n_mels):
        l, c, r = hz[i], hz[i + 1], hz[i + 2]
        left = (freqs >= l) & (freqs <= c)
        right = (freqs > c) & (freqs <= r)
        fb[i, left] = (freqs[left] - l) / max(c - l, 1e-9)
        fb[i, right] = (r - freqs[right]) / max(r - c, 1e-9)
    return fb


def window_features(seg, fs, shaft_hz, dominant_order, cfg: Config, melfb=None):
    """
    All four representations for ONE window, returned as separate blocks so
    the protocol can benchmark them against each other under identical
    folds:

      stats_*  : the 13 cross-modality statistics (kept only because the
                 electrical dataset ships exactly these; they are the
                 shared language for the transfer experiment, not a claim
                 that they are sufficient)
      band_*   : log energies of the raw spectrum on an order axis
      env_*    : log energies of the SQUARED ENVELOPE spectrum of the
                 kurtogram-selected band, plus explicit physical ratios
                 (order-1 modulation, and sidebands at K +/- 1x, K +/- 2x,
                 which is where an air-gap asymmetry shows up on a brushed
                 motor)
      mel_*    : mean and std of log-mel energies (a generic strong
                 baseline that knows no physics)
    """
    x = np.asarray(seg, float)
    x = x - x.mean()
    n = len(x)
    out = {}

    spec = np.abs(rfft(x))
    freqs = rfftfreq(n, 1.0 / fs)
    ssum = spec.sum() + 1e-12

    rms = float(np.sqrt(np.mean(x ** 2)))
    mx = float(np.max(np.abs(x)))
    order_grid = None
    if np.isfinite(shaft_hz) and shaft_hz > 0:
        orders = freqs / shaft_hz
        order_grid = np.linspace(0, cfg.max_order, 2048)
        order_mag = np.interp(order_grid, orders, spec, left=0.0, right=0.0)
    else:
        order_mag = None

    # ---- shared 13 statistics ------------------------------------------
    def harm(k):
        if order_grid is None:
            return 0.0
        return _peak_ratio(order_grid, order_mag, float(k), tol=0.08)
    out.update({
        "stats_mean": float(np.mean(seg)), "stats_std": float(np.std(x)),
        "stats_max": mx, "stats_rms": rms, "stats_p2p": float(np.ptp(x)),
        "stats_skew": float(sstats.skew(x)), "stats_kurtosis": float(sstats.kurtosis(x)),
        "stats_crest_factor": float(mx / (rms + 1e-12)),
        "stats_spectral_centroid": float((freqs * spec).sum() / ssum),
        "stats_spectral_area": float(spec.sum()),
        "stats_harm1x": harm(1), "stats_harm2x": harm(2), "stats_harm3x": harm(3),
    })

    # ---- raw order-spectrum bands --------------------------------------
    if order_mag is not None:
        bands = _band_log_energies(order_grid, order_mag, cfg.n_order_bands, cfg.max_order)
    else:
        bands = np.zeros(cfg.n_order_bands)
    for i, v in enumerate(bands):
        out[f"band_{i:03d}"] = float(v)

    # ---- envelope (demodulated) representation -------------------------
    xb, (blo, bhi), bkurt = kurtogram_band(x, fs, cfg.kurtogram_levels)
    grid, emag = squared_envelope_spectrum(xb, fs, shaft_hz, cfg)
    if grid is not None:
        ebands = _band_log_energies(grid, emag, cfg.n_env_bands, cfg.env_max_order)
        env_env = np.abs(hilbert(xb))
        cyc_kurt = float(sstats.kurtosis(env_env))
        K = dominant_order if np.isfinite(dominant_order) else np.nan
        phys = {
            "env_order1": _peak_ratio(grid, emag, 1.0),
            "env_order2": _peak_ratio(grid, emag, 2.0),
            "env_order3": _peak_ratio(grid, emag, 3.0),
            "env_cyclic_kurtosis": cyc_kurt,
            "env_band_lo": blo / 1000.0, "env_band_hi": bhi / 1000.0,
            "env_band_kurtosis": bkurt,
        }
    else:
        ebands = np.zeros(cfg.n_env_bands)
        phys = {"env_order1": 0.0, "env_order2": 0.0, "env_order3": 0.0,
                "env_cyclic_kurtosis": 0.0, "env_band_lo": 0.0,
                "env_band_hi": 0.0, "env_band_kurtosis": 0.0}
    for i, v in enumerate(ebands):
        out[f"env_{i:03d}"] = float(v)
    out.update(phys)

    # sidebands around the commutation order, computed on the RAW order
    # spectrum: K +/- 1x is the classic air-gap-asymmetry signature
    if order_mag is not None and np.isfinite(dominant_order) and dominant_order >= 2:
        K = float(dominant_order)
        carrier = _peak_ratio(order_grid, order_mag, K) + 1e-12
        for d in (1, 2):
            up = _peak_ratio(order_grid, order_mag, K + d)
            dn = _peak_ratio(order_grid, order_mag, K - d)
            out[f"env_sideband_plus{d}"] = float(up / carrier)
            out[f"env_sideband_minus{d}"] = float(dn / carrier)
        out["env_sideband_sum"] = float(sum(
            out[f"env_sideband_{s}{d}"] for s in ("plus", "minus") for d in (1, 2)))
    else:
        for d in (1, 2):
            out[f"env_sideband_plus{d}"] = 0.0
            out[f"env_sideband_minus{d}"] = 0.0
        out["env_sideband_sum"] = 0.0

    # ---- log-mel statistics --------------------------------------------
    if melfb is not None:
        nfft = 1024
        hop = 512
        frames = []
        for s in range(0, max(1, n - nfft + 1), hop):
            fr = x[s:s + nfft]
            if len(fr) < nfft:
                break
            frames.append(np.abs(rfft(fr * np.hanning(nfft))))
        if frames:
            S = np.stack(frames)                       # (T, nfft/2+1)
            M = np.log1p(S @ melfb.T)                  # (T, n_mels)
            for i in range(M.shape[1]):
                out[f"mel_mean_{i:02d}"] = float(M[:, i].mean())
                out[f"mel_std_{i:02d}"] = float(M[:, i].std())
        else:
            for i in range(cfg.n_mels):
                out[f"mel_mean_{i:02d}"] = 0.0
                out[f"mel_std_{i:02d}"] = 0.0
    return out


# ==========================================================================
# 3. LOADERS
# ==========================================================================

def label_from(text, mapping, kind):
    k = nk(text)
    if k in mapping:
        return mapping[k]
    for token, v in mapping.items():
        if token in k:
            return v
    raise ValueError(f"unrecognized {kind}: {text!r}; known {sorted(set(mapping))}")


def load_acoustic(paths, cfg: Config):
    """Extract every representation for every window, plus a per-recording
    front-end diagnostic table."""
    meta = pd.read_csv(paths["metadata_csv"])
    cols = meta.columns

    def col(*cands):
        norm = {nk(c): c for c in cols}
        for c in cands:
            if nk(c) in norm:
                return norm[nk(c)]
        for c in cands:
            for k, orig in norm.items():
                if nk(c) in k:
                    return orig
        return ""

    c_cond = col("condition", "state", "label")
    c_rpm = col("rotational_speed_rpm", "rpm", "speed")
    c_dir = col("rotation_direction", "direction")
    c_wav = col("acoustic_wav", "wav")
    c_m4a = col("acoustic_m4a", "m4a")
    if not (c_cond and c_rpm and (c_wav or c_m4a)):
        raise ValueError(f"metadata.csv missing required columns; found {list(cols)}")

    idx = audio_index(paths["acoustic_root"])
    melfb = mel_filterbank(cfg.n_mels, 1024 // 2 + 1, cfg.fs_target)
    rows, diag = [], []

    for _, r in meta.iterrows():
        cond = r[c_cond]
        try:
            rpm = float(r[c_rpm])
        except Exception:
            m = re.search(r"(\d+)", str(r[c_rpm]))
            rpm = float(m.group(1)) if m else np.nan
        direction = str(r[c_dir]).strip() if c_dir else "na"
        label = label_from(cond, DEBOND_MAP, "acoustic condition")
        rec_id = f"{nk(cond)}_{int(rpm)}rpm_{nk(direction)}"

        path = ""
        for c in (c_wav, c_m4a):
            if c:
                path = resolve_audio(r[c], paths["acoustic_root"], idx)
                if path:
                    break
        if not path:
            print(f"[acoustic][warn] no audio for {rec_id}")
            continue
        try:
            y, sr = read_audio(path, cfg.fs_target)
        except Exception as e:
            print(f"[acoustic][warn] decode failed {path}: {e}")
            continue

        nominal_hz = rpm / 60.0 if np.isfinite(rpm) else np.nan
        est = comb_speed_estimate(y, sr, nominal_hz, cfg)
        shaft_hz = est["shaft_hz"]
        clip_rms = float(np.sqrt(np.mean(y ** 2)))
        diag.append(dict(recording=rec_id, condition=cond, rpm=rpm,
                         direction=direction, clip_rms=clip_rms,
                         nominal_shaft_hz=nominal_hz, **est))

        win, hop = int(cfg.window_sec * sr), int(cfg.hop_sec * sr)
        segs = ([y] if len(y) < win
                else [y[s:s + win] for s in range(0, len(y) - win + 1, hop)])
        for seg in segs:
            if float(np.sqrt(np.mean(seg ** 2))) < cfg.min_window_rms:
                continue
            f = window_features(seg, sr, shaft_hz, est["dominant_order"], cfg, melfb)
            f.update(domain="acoustic", recording=rec_id, condition=str(cond),
                     rpm=rpm, direction=direction, label=label,
                     source_file=os.path.basename(path))
            rows.append(f)

    if not rows:
        raise RuntimeError("acoustic extraction produced 0 windows")
    df = pd.DataFrame(rows)
    dg = pd.DataFrame(diag)
    print(f"[acoustic] {len(df)} windows from {dg.shape[0]} recordings")
    return df, dg


def recover_experiment_ids(df: pd.DataFrame, dudu_dir: str, cur_cols) -> pd.Series:
    """
    Recover the physical run identifier for each motors.csv row.

    motors.csv has no run column, which is why every earlier version had to
    guess: v7 made each row its own CV group (leaky), v8 cut each class into
    arbitrary contiguous chunks. But healthy.csv / faulty.csv in the same
    folder DO carry an `Experiment ID`, and they contain the same feature
    rows. Matching on the rounded current-channel feature vector recovers
    the mapping exactly, without relying on row order.

    With real experiment ids, grouped CV finally means what it says, and the
    0.957 (random split) vs 0.630 (block split) ambiguity can be settled:
    the honest number is the one where no two windows of the same physical
    run appear on both sides of a split.

    Returns a Series of experiment ids aligned to df, or an empty Series if
    the recovery fails.
    """
    if not dudu_dir or not os.path.isdir(dudu_dir):
        return pd.Series(dtype=object)
    frames = []
    for fn in ("healthy.csv", "faulty.csv", "healthy_zip.csv", "faulty_zip.csv"):
        fp = os.path.join(dudu_dir, fn)
        if not os.path.exists(fp):
            continue
        try:
            t = pd.read_csv(fp)
        except Exception:
            continue
        eid = next((c for c in t.columns if "experiment" in nk(c)), "")
        if not eid:
            continue
        t = t.copy()
        t["_eid"] = fn.replace(".csv", "") + ":" + t[eid].astype(str)
        frames.append(t)
    if not frames:
        print("[dudu] no Experiment ID found in sibling files; "
              "falling back to contiguous chunk groups")
        return pd.Series(dtype=object)

    ref = pd.concat(frames, ignore_index=True)
    ref_cur = [c for c in ref.columns if nk(c).startswith(("current", "curr"))]
    if len(ref_cur) < 5:
        return pd.Series(dtype=object)
    common = [c for c in cur_cols if c in ref.columns]
    if len(common) < 5:
        common = ref_cur[:min(len(ref_cur), len(cur_cols))]
        if not all(c in df.columns for c in common):
            return pd.Series(dtype=object)

    def key(frame):
        return [tuple(np.round(v, 6)) for v in frame[common].to_numpy(float)]

    lut = {}
    for k, e in zip(key(ref), ref["_eid"]):
        lut.setdefault(k, e)
    ids = [lut.get(k, None) for k in key(df)]
    hit = sum(i is not None for i in ids)
    rate = hit / max(1, len(ids))
    print(f"[dudu] Experiment ID recovery: {hit}/{len(ids)} rows matched ({rate:.0%}), "
          f"{len(set(i for i in ids if i))} distinct experiments")
    if rate < 0.8:
        print("[dudu] match rate too low to trust; using chunk groups instead")
        return pd.Series(dtype=object)
    return pd.Series(ids, index=df.index)


def load_dudu(paths, cfg: Config):
    # motors.csv when present; otherwise assemble from healthy.csv + faulty.csv
    tp = paths.get("motors_csv", "")
    ddir = paths.get("dudu_root", "") or (os.path.dirname(tp) if tp else "")
    if tp and os.path.exists(tp) and os.path.basename(tp).lower() == "motors.csv":
        df = pd.read_csv(tp)
    else:
        h = os.path.join(ddir, "healthy.csv")
        f = os.path.join(ddir, "faulty.csv")
        if os.path.exists(h) and os.path.exists(f):
            print(f"[dudu] motors.csv absent; assembling from healthy.csv + faulty.csv")
            hd, fd = pd.read_csv(h), pd.read_csv(f)
            hd["Class"], fd["Class"] = "Healthy", "Faulty"
            df = pd.concat([hd, fd], ignore_index=True)
        else:
            raise FileNotFoundError("need motors.csv, or healthy.csv + faulty.csv")
    # NB: 'Experiment ID' is deliberately NOT dropped here -- v10 discarded it
    # as junk, but it is the run identifier used for honest CV grouping below.
    junk = [c for c in df.columns if nk(c).startswith("unnamed") or
            nk(c) in ("index", "id", "row")]
    if junk:
        df = df.drop(columns=junk)

    def block(prefixes):
        return [c for c in df.columns if any(nk(c).startswith(p) for p in prefixes)]

    cur = block(["current", "curr"])
    sec = block(["roto", "rpm", "speed", "tacho"])

    def canon(cols):
        scored = []
        for c in cols:
            k = nk(c)
            pos, best = None, 0
            for i, name in enumerate(SHARED_STATS):
                for a in CANON_ALIASES[name]:
                    if a in k and len(a) > best:
                        pos, best = i, len(a)
            scored.append((pos, c))
        ps = [p for p, _ in scored]
        if all(p is not None for p in ps) and len(set(ps)) == len(ps):
            return [c for _, c in sorted(scored, key=lambda t: t[0])], True
        return cols, False

    if len(cur) == 13 and len(sec) == 13:
        cur, ok1 = canon(cur)
        sec, ok2 = canon(sec)
        print(f"[dudu] CURRENT/ROTO 13+13 matched (name-ordered: {ok1 and ok2})")
        P = df[cur].to_numpy(float)
        S = df[sec].to_numpy(float)
    else:
        raise ValueError(f"unexpected motors.csv schema: {len(cur)} current / "
                         f"{len(sec)} speed columns. Columns: {list(df.columns)}")

    c_lab = next((c for c in df.columns if nk(c) in ("class", "label", "condition")), "")
    if not c_lab:
        raise ValueError("motors.csv has no Class column")
    y = np.array([label_from(v, DUDU_MAP, "DUDU class") for v in df[c_lab]])

    out = pd.DataFrame(P, columns=[f"stats_{s}" for s in SHARED_STATS])
    for i, s in enumerate(SHARED_STATS):
        out[f"sec_{s}"] = S[:, i]
    out["domain"] = "electrical"
    out["label4"] = y
    out["label"] = (y > 0).astype(int)      # binarized: healthy vs any damage

    # CV grouping. Prefer the real Experiment ID when it can be recovered;
    # otherwise fall back to contiguous chunks within each class.
    eids = recover_experiment_ids(df, paths.get("dudu_root", ""), cur)
    if len(eids) == len(df) and eids.notna().all():
        out["recording"] = eids.to_numpy()
        out["row_order"] = np.arange(len(df))
        out["group_source"] = "experiment_id"
        print(f"[dudu] {len(out)} rows, {out['recording'].nunique()} experiment groups "
              f"(REAL run ids), class balance "
              f"{pd.Series(y).value_counts().sort_index().to_dict()}")
        return out

    gid = np.empty(len(df), dtype=object)
    for c in np.unique(y):
        ii = np.flatnonzero(y == c)
        k = max(1, math.ceil(len(ii) / cfg.dudu_chunks))
        for j, row in enumerate(ii):
            gid[row] = f"dudu_c{int(c)}_chunk{j // k:02d}"
    out["recording"] = gid
    out["row_order"] = np.arange(len(df))
    out["group_source"] = "chunk_heuristic"
    print(f"[dudu] {len(out)} rows, {len(set(gid))} chunk groups, "
          f"class balance {pd.Series(y).value_counts().sort_index().to_dict()}")
    return out


# ==========================================================================
# 4. PROTOCOL: grouped folds, permutation nulls, bootstrap CIs
# ==========================================================================

# ==========================================================================
# 4a. SESSION INFERENCE  (the confound v8 could not see)
# ==========================================================================

def infer_sessions(ac: pd.DataFrame, paths: dict, cfg: Config) -> pd.DataFrame:
    """
    Group recordings into capture SESSIONS using timestamps, then report
    whether session predicts the condition label.

    Why this is the most important table in the study: each condition is one
    recording, and recordings made minutes apart share a room, a phone
    position and a noise floor. If the magnet was debonded, all ten speeds
    recorded, then repaired and the other ten recorded, then "session" and
    "condition" are the same variable measured twice. Any classifier that
    can hear the room will then score perfectly while learning nothing about
    magnets -- which is exactly the shape of the v8 log-mel result.

    Timestamps come from (a) the audio files' modification times and (b) the
    vibration tables' "Date & Time" column where readable. Sessions are cut
    wherever a gap exceeds `session_gap_min`.
    """
    recs = sorted(ac["recording"].unique())
    idx = audio_index(paths.get("acoustic_root", ""))
    src = ac.groupby("recording")["source_file"].first().to_dict()

    times = {}
    for r in recs:
        fn = str(src.get(r, "")).lower()
        path = idx.get(fn) or idx.get(os.path.splitext(fn)[0], "")
        if path and os.path.exists(path):
            times[r] = pd.Timestamp(os.path.getmtime(path), unit="s")

    # Vibration tables often carry the true acquisition time. Matching a
    # table to its recording must be ONE-TO-ONE and must include the
    # condition token.
    #
    # v12 walked the recordings in sorted order and stopped at the first with
    # >= 2 shared tokens, so a table named
    # vibration_table_repaired_100rpm_forward matched
    # debonded_100rpm_forward on {100rpm, forward} alone and stopped there.
    # Every table was consumed by a "debonded" recording, and the resulting
    # session table -- 10 debonded with timestamps, 10 repaired "unknown" --
    # looked exactly like a perfect session confound while actually being a
    # string-matching artifact. Scoring all pairs and assigning greedily by
    # best score, with each table used once, fixes it.
    vib_times = {}
    cand = []
    for p in walk_files(paths.get("acoustic_root", ""), exts=(".xls", ".xlsx", ".csv")):
        if "vibration" not in p.lower():
            continue
        try:
            t = read_table_any(p)
        except Exception:
            continue
        col = next((c for c in t.columns if "date" in nk(c) or "time" in nk(c)), "")
        if not col:
            continue
        try:
            ts = pd.to_datetime(t[col], errors="coerce").dropna()
        except Exception:
            continue
        if len(ts) == 0:
            continue
        cand.append((p, set(re.findall(r"[a-z0-9]+", nk(os.path.basename(p)))), ts.min()))

    pairs = []
    for path, toks, ts in cand:
        for r in recs:
            rt = set(re.findall(r"[a-z0-9]+", r))
            # the condition token must be present -- without it, "100rpm" and
            # "forward" alone will happily match the wrong magnet state
            cond_tok = r.split("_")[0]
            if cond_tok not in toks:
                continue
            score = len(rt & toks)
            if score >= 3:
                pairs.append((score, path, r, ts))
    pairs.sort(key=lambda x: -x[0])
    used_tables, used_recs = set(), set()
    for score, path, r, ts in pairs:
        if path in used_tables or r in used_recs:
            continue
        vib_times[r] = ts
        used_tables.add(path)
        used_recs.add(r)
    if cand:
        print(f"[session] vibration tables with timestamps: {len(cand)}; "
              f"matched one-to-one to {len(vib_times)} recordings")

    # Prefer the vibration tables' acquisition time over file mtimes.
    #
    # File mtimes are almost always COPY times: if the dataset was downloaded
    # or moved as a folder, every file gets the same timestamp and session
    # inference silently collapses to "1 session", which looks reassuring and
    # means nothing. Detect that degenerate case explicitly.
    mtime_spread_h = np.nan
    if len(times) >= 2:
        tvals = pd.Series(list(times.values()))
        mtime_spread_h = float((tvals.max() - tvals.min()).total_seconds() / 3600.0)
    mtimes_useless = np.isfinite(mtime_spread_h) and mtime_spread_h < 1.0

    if len(vib_times) >= max(4, int(0.6 * len(recs))):
        use, source = vib_times, "vibration table Date & Time"
    elif len(vib_times) > 0:
        print(f"[session][WARN] only {len(vib_times)}/{len(recs)} recordings could be "
              f"matched to a timestamped vibration table. A session table built from "
              f"a partial match is not evidence -- unmatched recordings would all "
              f"appear as one spurious 'unknown' session. Falling back.")
        use, source = ({}, "none (partial timestamp match)")
    elif mtimes_useless:
        print(f"[session][WARN] all audio files share nearly the same modification "
              f"time (spread {mtime_spread_h:.2f} h). These are copy timestamps, not "
              f"recording times -- session inference from them is meaningless. The "
              f"session confound is NEITHER confirmed NOR ruled out; establish the "
              f"capture order by hand (lab notebook, phone gallery timestamps, or "
              f"the original files before they were copied).")
        use, source = {}, "none (mtimes are copy times)"
    else:
        use, source = times, "audio file mtime"
    if not use:
        print("[session] no timestamps recoverable -- session confound CANNOT be "
              "ruled out from the data alone. Check by hand how the recordings "
              "were captured before trusting any acoustic result.")
        lab0 = ac.groupby("recording")["label"].first()
        empty = pd.DataFrame({"recording": recs,
                              "session": ["unknown"] * len(recs),
                              "timestamp": [pd.NaT] * len(recs)})
        empty["label"] = empty["recording"].map(lab0)
        empty.attrs["sessions_pure"] = False
        empty.attrs["timestamps_usable"] = False
        return empty

    order = sorted([r for r in recs if r in use], key=lambda r: use[r])
    sess, cur, prev = {}, 0, None
    for r in order:
        t = use[r]
        if prev is not None and (t - prev).total_seconds() / 60.0 > cfg.session_gap_min:
            cur += 1
        sess[r] = f"session_{cur}"
        prev = t
    for r in recs:
        sess.setdefault(r, "unknown")

    out = pd.DataFrame({"recording": recs,
                        "session": [sess[r] for r in recs],
                        "timestamp": [use.get(r, pd.NaT) for r in recs]})
    lab = ac.groupby("recording")["label"].first()
    out["label"] = out["recording"].map(lab)

    known = out[out["session"] != "unknown"]
    ct = pd.crosstab(out["session"], out["label"])
    print(f"[session] timestamps from: {source}")
    print(f"[session] {out['session'].nunique()} session(s) inferred "
          f"(gap threshold {cfg.session_gap_min:.0f} min)")
    print(ct.to_string())

    # purity must be judged on REAL sessions only: an "unknown" bucket is a
    # matching failure, not a capture session, and counting it as one
    # manufactures the very confound we are testing for
    ct_known = pd.crosstab(known["session"], known["label"]) if len(known) else pd.DataFrame()
    pure = int(len(ct_known) > 1 and (ct_known > 0).sum(axis=1).eq(1).all())
    out.attrs["sessions_pure"] = bool(pure)
    out.attrs["timestamps_usable"] = True
    if pure and known["session"].nunique() > 1:
        print("[session][CRITICAL] every session contains exactly ONE condition. "
              "Session and condition are the same variable in this corpus, so no "
              "acoustic result here can distinguish a magnet signature from a "
              "recording-environment signature. Report this as a limitation; do "
              "not report the classification accuracy as evidence of detection.")
    return out


def session_permutation_labels(sess_df: pd.DataFrame):
    """
    Map recording -> session, for permuting labels at the SESSION level.

    When recordings cluster into sessions, the session is the unit of
    independence, not the recording: shuffling labels across recordings
    within a session leaves the confound intact and produces an
    anti-conservative null. Permuting whole sessions is the correct test --
    and if every session is label-pure, this correctly becomes impossible,
    which is itself the answer.
    """
    return dict(zip(sess_df["recording"], sess_df["session"]))


# ==========================================================================
# 4b. CONFOUND PROBES
# ==========================================================================

def confound_verdict(probe_quiet: dict, probe_band: dict, supervised: dict) -> dict:
    """
    Turn the probe numbers into one explicit conclusion, so the verdict is
    recorded rather than left to interpretation.

    The logic mirrors how a reviewer would read the table. If the quietest
    windows -- where the motor contributes least -- still identify the
    condition, and if the discriminative information is spread across mel
    bands far from the commutation region, then the classifier is keyed to
    the recording environment. A large gap between a generic spectral
    representation and the physics-informed envelope representation points
    the same way: a real mechanical signature should favour the
    representation designed to capture it.
    """
    v = {"flags": [], "verdict": "inconclusive"}
    q = (probe_quiet.get("logmel") or {})
    q_acc = q.get("per_recording_acc", np.nan)
    q_p = (q.get("permutation") or {}).get("p_value", np.nan)
    if np.isfinite(q_acc) and q_acc >= 0.9 and np.isfinite(q_p) and q_p < 0.05:
        v["flags"].append(
            f"quiet windows classify at {q_acc:.2f} (p={q_p:.4f}): the condition is "
            f"recoverable from the parts of the signal where the motor is quietest")

    lows = (probe_band.get("mel_low_third") or {}).get("per_recording_acc", np.nan)
    if np.isfinite(lows) and lows >= 0.9:
        v["flags"].append(
            f"low mel bands alone classify at {lows:.2f}: discriminative energy sits "
            f"away from the commutation region")

    mel = (supervised.get("logmel") or {}).get("per_recording_acc", np.nan)
    env = (supervised.get("envelope") or {}).get("per_recording_acc", np.nan)
    if np.isfinite(mel) and np.isfinite(env) and (mel - env) > 0.3:
        v["flags"].append(
            f"generic log-mel ({mel:.2f}) beats the physics-informed envelope "
            f"representation ({env:.2f}) by {mel-env:.2f}, the reverse of what a "
            f"mechanical signature would produce")

    if len(v["flags"]) >= 2:
        v["verdict"] = "environment_confound"
    elif len(v["flags"]) == 1:
        v["verdict"] = "suspicious"
    else:
        v["verdict"] = "no_confound_detected"

    print("\n[verdict] " + v["verdict"].replace("_", " ").upper())
    for f in v["flags"]:
        print(f"   - {f}")
    if v["verdict"] == "environment_confound":
        print("   => The acoustic classification results describe the RECORDING "
              "CONDITIONS, not the magnet. Report them as such. The corpus cannot "
              "support a debonding-detection claim, and the required next "
              "experiment is re-recording both magnet states interleaved within "
              "each capture session.")
    return v


def quiet_window_probe(ac: pd.DataFrame, cfg: Config, out_dir: str) -> dict:
    """
    Classify using ONLY the quietest windows of each recording.

    Where the motor contributes least, what remains is room tone, mains hum
    and the microphone itself. If the condition is still predictable from
    those windows, the classifier is reading the recording environment. This
    is a direct, cheap test of the session-confound hypothesis and needs no
    timestamps.
    """
    if "stats_rms" not in ac.columns:
        return {}
    sub = ac.dropna(subset=["label"]).copy()
    keep = []
    for rec, g in sub.groupby("recording"):
        thr = g["stats_rms"].quantile(cfg.quiet_quantile)
        keep.append(g[g["stats_rms"] <= thr])
    quiet = pd.concat(keep, ignore_index=True)
    print(f"[probe] quiet-window subset: {len(quiet)}/{len(sub)} windows "
          f"(lowest {cfg.quiet_quantile:.0%} energy per recording)")

    res = {}
    for name in ("logmel", "stats13"):
        cols = REPRESENTATIONS[name](quiet.columns)
        if not cols:
            continue
        r = _single_representation_cv(quiet, cols, cfg)
        res[name] = r
        print(f"  quiet/{name:<8s} per-recording={fmt(r.get('per_recording_acc'))} "
              f"({r.get('n_correct')}/{r.get('n_recordings')})  "
              f"perm p={fmt(r.get('permutation', {}).get('p_value'), 4)}")
    if res:
        jdump(res, os.path.join(out_dir, "probe_quiet_windows.json"))
    return res


def out_of_band_probe(ac: pd.DataFrame, cfg: Config, out_dir: str,
                      frontend: pd.DataFrame = None) -> dict:
    """
    Classify using only mel bands FAR from the commutation region.

    The magnet signature, if it exists, modulates the commutation carrier
    and its sidebands. Energy far from that region is environment. Splitting
    log-mel into a low block and a high block and testing each separately
    localizes where the discriminative information actually lives.
    """
    mel = [c for c in ac.columns if c.startswith("mel_mean_")]
    if not mel:
        return {}
    sub = ac.dropna(subset=["label"]).copy()
    n = len(mel)
    blocks = {"mel_low_third": mel[: n // 3],
              "mel_mid_third": mel[n // 3: 2 * n // 3],
              "mel_high_third": mel[2 * n // 3:]}
    res = {}
    for name, cols in blocks.items():
        if len(cols) < 3:
            continue
        r = _single_representation_cv(sub, cols, cfg)
        res[name] = r
        print(f"  {name:<15s} per-recording={fmt(r.get('per_recording_acc'))} "
              f"({r.get('n_correct')}/{r.get('n_recordings')})  "
              f"perm p={fmt(r.get('permutation', {}).get('p_value'), 4)}")
    jdump(res, os.path.join(out_dir, "probe_out_of_band.json"))
    return res


def _single_representation_cv(sub: pd.DataFrame, cols, cfg: Config,
                              perm_group_col: str = None) -> dict:
    """Shared engine: recording-grouped CV + per-recording vote + permutation
    null with folds recomputed per labelling."""
    sub = sub[np.isfinite(sub[cols].to_numpy(float)).all(axis=1)].copy()
    if sub.empty or sub["label"].nunique() < 2:
        return {}
    if cfg.recording_norm:
        sub = apply_recording_norm(sub, cols)
    X = sub[cols].to_numpy(float)
    keep = X.std(0) > 1e-12
    X = X[:, keep]
    y = sub["label"].astype(int).to_numpy()

    def run(labels):
        tmp = sub.copy()
        tmp["_lab"] = labels
        fl = grouped_folds(tmp, "_lab", "recording", cfg.n_folds, cfg.seed)
        oof = np.full(len(sub), -1)
        for tr, te in fl:
            if len(np.unique(labels[tr])) < 2:
                continue
            sc = StandardScaler().fit(X[tr])
            m = _rf(cfg.seed, cfg.n_jobs).fit(sc.transform(X[tr]), labels[tr])
            oof[te] = m.predict(sc.transform(X[te]))
        v = oof >= 0
        return accuracy_score(labels[v], oof[v]), oof

    acc, oof = run(y)
    v = oof >= 0
    rec = per_recording_vote(sub[v], oof[v], y[v])
    perm = {}
    if cfg.n_permutations > 0:
        gcol = perm_group_col or "recording"
        glab = sub.groupby(gcol)["label"].first().astype(int).to_dict()
        groups = sub[gcol].astype(str).to_numpy()
        perm = permutation_null(lambda lab: run(lab)[0], glab, groups,
                                cfg.n_permutations, cfg.seed, acc)
    out = {"window_acc": float(acc), "n_features": int(keep.sum()),
           **rec, "permutation": perm}
    out.pop("per_recording_correct", None)
    return out


# ==========================================================================
# 4c. UNSUPERVISED LEARNED EMBEDDING  (`deep_emb`)
# ==========================================================================

def conv_embed_melpatch(M: np.ndarray, cfg: Config):
    """
    Convolutional embedding of one log-mel patch.

    IMPORTANT, because v10 got this wrong in a way that would not survive
    review: this is a RANDOMLY INITIALISED convolutional encoder, not a
    pretrained network. v10 called the equivalent class
    `FrozenPANNsBackbone` and described it as "pretrained-style", but it
    loads no weights -- its three Conv2d blocks keep their random
    initialisation, and `eval()` plus `no_grad()` only freeze that random
    state. Random convolutional features are a real and respectable
    baseline (they are a structured nonlinear projection, and they often
    work), but they are NOT PANNs, and no paper may describe them as
    pretrained or as AudioSet-derived.

    To use genuinely pretrained embeddings, install a checkpoint (e.g.
    panns_inference or a CED/BEATs release) and replace this function; the
    literature reports large gains from AudioSet-pretrained front ends in
    exactly this data-limited regime, so it is worth doing properly.
    """
    try:
        import torch
        import torch.nn as nn
    except Exception:
        return None
    torch.manual_seed(cfg.seed)

    def blk(i, o):
        # GroupNorm rather than BatchNorm: this encoder runs on single patches,
        # and BatchNorm2d raises on a batch of one in several torch versions,
        # which is what made v11 print "conv embedding skipped (RuntimeError)".
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False),
                             nn.GroupNorm(min(8, o), o), nn.ReLU(),
                             nn.Conv2d(o, o, 3, padding=1, bias=False),
                             nn.GroupNorm(min(8, o), o), nn.ReLU(),
                             nn.AvgPool2d(2))
    net = nn.Sequential(blk(1, 32), blk(32, 64), blk(64, 128)).eval()
    with torch.no_grad():
        M = np.asarray(M, dtype=np.float32)
        if M.ndim != 2 or min(M.shape) < 8:      # pad tiny patches
            side = max(8, int(math.ceil(math.sqrt(M.size))))
            flat = np.zeros(side * side, dtype=np.float32)
            flat[:M.size] = M.reshape(-1)[:side * side]
            M = flat.reshape(side, side)
        x = torch.from_numpy(M).float().unsqueeze(0).unsqueeze(0)
        return torch.mean(net(x), dim=[2, 3]).squeeze(0).numpy()


def build_embedding(ac: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """
    Add an unsupervised bottleneck embedding of the log-mel block.

    The externally-run "v10" reported a `deep_emb` representation scoring
    0.900 per-recording. A learned front end is worth having, but it must be
    trained WITHOUT labels: a supervised embedding fitted on 20 recordings
    will encode recording identity, and the confound then enters through the
    representation itself. Here the encoder is an autoencoder (torch if
    present, PCA otherwise) fitted on every window with no labels at all, so
    it can be benchmarked under the same protocol as the rest.
    """
    mel = [c for c in ac.columns if c.startswith("mel_")]
    if not mel:
        return ac
    X = StandardScaler().fit_transform(ac[mel].to_numpy(float))

    # v10's convolutional embedding, kept as an additional representation.
    # It runs on the pooled mel vector reshaped to a 2-D patch rather than on
    # the full spectrogram, so the features stay cacheable in the CSV; the
    # encoder is random-initialised (see conv_embed_melpatch's docstring).
    if cfg.conv_embed:
        try:
            n_half = len(mel) // 2
            side = int(math.sqrt(n_half)) or 1
            Z = []
            for row in X:
                patch = row[:side * side].reshape(side, side)
                e = conv_embed_melpatch(patch, cfg)
                Z.append(e if e is not None else np.zeros(1))
            Z = np.stack(Z)
            if Z.shape[1] > 1:
                out0 = ac.copy()
                for i in range(Z.shape[1]):
                    out0[f"conv_{i:03d}"] = Z[:, i]
                ac = out0
                print(f"[embed] random-conv embedding: {Z.shape[1]}-D "
                      f"(NOT pretrained -- see docstring)")
        except Exception as e:
            print(f"[embed] conv embedding skipped ({type(e).__name__}: {e})")
    Z = None
    try:
        import torch
        import torch.nn as nn
        torch.manual_seed(cfg.seed)
        d = X.shape[1]
        enc = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, cfg.embed_dim))
        dec = nn.Sequential(nn.Linear(cfg.embed_dim, 64), nn.ReLU(), nn.Linear(64, d))
        opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=1e-3)
        xb = torch.as_tensor(X, dtype=torch.float32)
        for _ in range(cfg.embed_epochs):
            perm = torch.randperm(len(xb))
            for i in range(0, len(xb), 128):
                j = perm[i:i + 128]
                if len(j) < 4:
                    continue
                opt.zero_grad()
                loss = ((dec(enc(xb[j])) - xb[j]) ** 2).mean()
                loss.backward()
                opt.step()
        with torch.no_grad():
            Z = enc(xb).numpy()
        print(f"[embed] torch autoencoder bottleneck: {Z.shape[1]}-D (unsupervised)")
    except Exception as e:
        from sklearn.decomposition import PCA
        Z = PCA(n_components=min(cfg.embed_dim, X.shape[1]),
                random_state=cfg.seed).fit_transform(X)
        print(f"[embed] torch unavailable ({type(e).__name__}); "
              f"using PCA bottleneck: {Z.shape[1]}-D (unsupervised)")
    out = ac.copy()
    for i in range(Z.shape[1]):
        out[f"emb_{i:02d}"] = Z[:, i]
    return out


REPRESENTATIONS = {
    "stats13": lambda cols: [c for c in cols if c.startswith("stats_")],
    "order_bands": lambda cols: [c for c in cols if c.startswith("band_")],
    "envelope": lambda cols: [c for c in cols if c.startswith("env_")],
    "logmel": lambda cols: [c for c in cols if c.startswith("mel_")],
    "deep_emb": lambda cols: [c for c in cols if c.startswith("emb_")],
    "conv_random": lambda cols: [c for c in cols if c.startswith("conv_")],
}


def apply_recording_norm(df, feature_cols):
    """
    Per-recording z-scoring of features (the tabular analogue of cepstral
    mean normalization).

    Each condition is one recording, so a constant per-recording offset --
    AGC level, mic distance, room tone -- is perfectly confounded with the
    label and is exactly what let a single window identify its source
    recording with 0.983 accuracy. Normalizing within a recording removes
    every such offset. It uses only that recording's own data, so it is
    legitimate at test time too. It also destroys absolute level as a cue,
    which is why every result is reported both with and without it.
    """
    out = df.copy()
    # .to_numpy() can hand back a read-only view; copy before writing
    X = np.array(out[feature_cols].to_numpy(float), copy=True)
    for rec, idx in out.groupby("recording").indices.items():
        block = X[idx]
        X[idx] = (block - block.mean(0)) / (block.std(0) + 1e-9)
    out[feature_cols] = X
    return out


def grouped_folds(df, label_col, group_col, n_folds, seed):
    y = df[label_col].astype(int).to_numpy()
    g = df[group_col].astype(str).to_numpy()
    k = int(max(2, min(n_folds, len(np.unique(g)))))
    sp = (StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
          if SGKF_OK else GroupKFold(n_splits=k))
    X = np.zeros((len(df), 1))
    try:
        return list(sp.split(X, y, g))
    except Exception:
        return list(GroupKFold(n_splits=k).split(X, y, g))


def bootstrap_ci(values, n_boot=2000, seed=0, stat=np.mean):
    """Percentile bootstrap CI. With 20 recordings a point estimate alone
    is misleading; the interval is the honest summary."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    reps = [stat(rng.choice(v, len(v), replace=True)) for _ in range(n_boot)]
    return (float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5)))


def permutation_null(fit_predict, labels_by_group, groups, n_perm, seed, observed):
    """
    Group-level label-shuffle null.

    `fit_predict(y)` must run the WHOLE evaluation for a given per-row label
    vector and return one scalar score. Labels are permuted across GROUPS
    (recordings/chunks), never across rows, so the null preserves the
    within-recording structure that a fingerprint would exploit. This is the
    test that decides whether a score means anything at n = 20.
    """
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(labels_by_group))
    glabels = np.array([labels_by_group[g] for g in uniq])
    null = []
    t0 = time.time()
    for i in range(n_perm):
        perm = rng.permutation(glabels)
        mapping = dict(zip(uniq, perm))
        y = np.array([mapping[g] for g in groups])
        try:
            null.append(float(fit_predict(y)))
        except Exception:
            continue
        if i == 9 and n_perm > 20:
            print(f"      (null ~{(time.time()-t0)/10*(n_perm-10):.0f}s remaining)")
    if not null:
        return {}
    null = np.array(null)
    p = float((1 + int((null >= observed).sum())) / (len(null) + 1))
    return {"observed": float(observed), "null_mean": float(null.mean()),
            "null_std": float(null.std()), "null_p95": float(np.percentile(null, 95)),
            "p_value": p, "n_permutations": len(null)}


def per_recording_vote(df_sub, pred, y):
    t = pd.DataFrame({"g": df_sub["recording"].to_numpy(), "y": y, "p": pred})
    t = t[t["p"] >= 0]
    if t.empty:
        return {}
    a = t.groupby("g").agg(y=("y", "first"),
                           p=("p", lambda v: int(pd.Series(v).mode().iloc[0])))
    correct = int((a["y"] == a["p"]).sum())
    n = int(len(a))
    try:
        bp = float(sstats.binomtest(correct, n, 0.5, alternative="greater").pvalue)
    except AttributeError:
        bp = float(sstats.binom_test(correct, n, 0.5, alternative="greater"))
    return {"per_recording_acc": correct / n, "n_correct": correct,
            "n_recordings": n, "binomial_p": bp,
            "per_recording_correct": (a["y"] == a["p"]).astype(int).to_dict()}


# ==========================================================================
# 5. SUPERVISED BENCHMARK ACROSS REPRESENTATIONS
# ==========================================================================

def _rf(seed, n_jobs):
    return RandomForestClassifier(n_estimators=300, random_state=seed,
                                  n_jobs=n_jobs, class_weight="balanced_subsample")


def supervised_benchmark(ac: pd.DataFrame, cfg: Config, out_dir: str) -> dict:
    """
    Every representation, one identical protocol: recording-grouped CV,
    per-window and per-recording metrics, bootstrap CI on the recording
    score, and a group-level permutation null.

    This is the ablation that answers "were the 13 summary statistics too
    coarse?" by measurement rather than by argument.
    """
    results, rows = {}, []
    for name, sel in REPRESENTATIONS.items():
        cols = sel(ac.columns)
        if not cols:
            continue
        sub = ac.dropna(subset=["label"]).copy()
        sub = sub[np.isfinite(sub[cols].to_numpy(float)).all(axis=1)]
        if sub.empty:
            continue
        if cfg.recording_norm:
            sub = apply_recording_norm(sub, cols)
        X = sub[cols].to_numpy(float)
        keep = X.std(0) > 1e-12
        X = X[:, keep]
        y = sub["label"].astype(int).to_numpy()
        groups = sub["recording"].astype(str).to_numpy()

        def run(labels):
            # Folds are recomputed for whichever labelling is being scored.
            #
            # This matters, and getting it wrong biases the whole study: with
            # fixed folds stratified on the TRUE labels, the real run enjoys
            # class-balanced folds while every permuted run gets whatever
            # balance the shuffle produced. The null is then systematically
            # depressed and ordinary noise looks significant -- a shuffled-
            # label control on this pipeline duly came back at p = 0.048
            # before this fix. Recomputing folds gives the null exactly the
            # same advantages as the observed run.
            tmp = sub.copy()
            tmp["_lab"] = labels
            fl = grouped_folds(tmp, "_lab", "recording", cfg.n_folds, cfg.seed)
            oof = np.full(len(sub), -1)
            for tr, te in fl:
                if len(np.unique(labels[tr])) < 2:
                    continue
                sc = StandardScaler().fit(X[tr])
                m = _rf(cfg.seed, cfg.n_jobs).fit(sc.transform(X[tr]), labels[tr])
                oof[te] = m.predict(sc.transform(X[te]))
            v = oof >= 0
            return accuracy_score(labels[v], oof[v]), oof

        acc, oof = run(y)
        valid = oof >= 0
        rec = per_recording_vote(sub[valid], oof[valid], y[valid])
        try:
            auc = roc_auc_score(y[valid], oof[valid])
        except Exception:
            auc = float("nan")
        ci = bootstrap_ci(list(rec.get("per_recording_correct", {}).values()),
                          cfg.n_bootstrap, cfg.seed)

        perm = {}
        if cfg.n_permutations > 0:
            # If sessions were inferred and are not label-pure, permute at the
            # SESSION level: with recordings clustered in time, the session is
            # the unit of independence and a recording-level null is
            # anti-conservative. If sessions ARE pure, no valid permutation
            # exists and the result is flagged unidentifiable instead.
            gcol = "recording"
            if "session" in sub.columns and sub["session"].nunique() > 1:
                ct = pd.crosstab(sub["session"], sub["label"])
                if not (ct > 0).sum(axis=1).eq(1).all():
                    gcol = "session"
            glab = sub.groupby(gcol)["label"].first().astype(int).to_dict()
            gvec = sub[gcol].astype(str).to_numpy()
            perm = permutation_null(lambda lab: run(lab)[0], glab, gvec,
                                    cfg.n_permutations, cfg.seed, acc)
            perm["permuted_unit"] = gcol

        results[name] = {"n_features": int(keep.sum()), "window_acc": float(acc),
                         "window_auc": float(auc), **rec,
                         "recording_acc_ci95": ci, "permutation": perm}
        results[name].pop("per_recording_correct", None)
        rows.append({"representation": name, "n_features": int(keep.sum()),
                     "window_acc": acc, "per_recording_acc": rec.get("per_recording_acc"),
                     "n_correct": rec.get("n_correct"), "binomial_p": rec.get("binomial_p"),
                     "ci_lo": ci[0], "ci_hi": ci[1],
                     "perm_p": perm.get("p_value"), "null_mean": perm.get("null_mean")})
        print(f"  {name:<12s} window={acc:.3f}  per-recording="
              f"{fmt(rec.get('per_recording_acc'))} "
              f"({rec.get('n_correct')}/{rec.get('n_recordings')})  "
              f"CI95=[{fmt(ci[0])},{fmt(ci[1])}]  perm p={fmt(perm.get('p_value'), 4)}")

    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, "supervised_benchmark.csv"),
                                  index=False)
    return results


# ==========================================================================
# 6. ONE-CLASS ANOMALY DETECTION  (the primary acoustic experiment)
# ==========================================================================

def oneclass_benchmark(ac: pd.DataFrame, cfg: Config, out_dir: str) -> dict:
    """
    Model the HEALTHY recordings and score deviation -- the DCASE machine-
    condition-monitoring formulation, adapted to leave-one-recording-out.

    Why this replaces supervised classification as the headline experiment:
    a recording fingerprint is only useful to a model that has seen that
    recording's label. Here the detector is fitted on re-bonded recordings
    only and never sees a fault label at all, so it cannot learn
    "recording 7 means debonded". If debonded recordings still score as
    more anomalous, that is evidence about the magnet, not about the phone.

    Protocol: for each of the 20 recordings, fit a Ledoit-Wolf-shrunk
    Gaussian on the windows of all OTHER healthy recordings, score the
    held-out recording's windows by Mahalanobis distance, and take the
    median as that recording's score. Evaluate AUC over the 20 recording
    scores, with a group-level permutation null and a bootstrap CI.
    """
    results, rows = {}, []
    for name, sel in REPRESENTATIONS.items():
        cols = sel(ac.columns)
        if not cols:
            continue
        sub = ac.dropna(subset=["label"]).copy()
        sub = sub[np.isfinite(sub[cols].to_numpy(float)).all(axis=1)]
        if cfg.recording_norm:
            sub = apply_recording_norm(sub, cols)
        X = sub[cols].to_numpy(float)
        keep = X.std(0) > 1e-12
        X = X[:, keep]
        recs = sub["recording"].astype(str).to_numpy()
        y = sub["label"].astype(int).to_numpy()
        rec_label = sub.groupby("recording")["label"].first().astype(int)

        def score_all(labels_by_row):
            """returns dict recording -> anomaly score, given a labelling"""
            healthy_mask = labels_by_row == 0
            scores = {}
            for rec in np.unique(recs):
                fit_mask = healthy_mask & (recs != rec)
                if fit_mask.sum() < max(10, X.shape[1] + 2):
                    scores[rec] = np.nan
                    continue
                A = X[fit_mask]
                sc = StandardScaler().fit(A)
                As = sc.transform(A)
                try:
                    cov = LedoitWolf().fit(As)
                    d = cov.mahalanobis(sc.transform(X[recs == rec]))
                except Exception:
                    d = np.sum((sc.transform(X[recs == rec])) ** 2, axis=1)
                scores[rec] = float(np.median(d))
            return scores

        def auc_for(labels_by_row):
            s = score_all(labels_by_row)
            uniq = [r for r in np.unique(recs) if np.isfinite(s[r])]
            if len(uniq) < 4:
                return float("nan")
            lab = np.array([labels_by_row[recs == r][0] for r in uniq])
            val = np.array([s[r] for r in uniq])
            if len(np.unique(lab)) < 2:
                return float("nan")
            return float(roc_auc_score(lab, val))

        obs_auc = auc_for(y)
        s = score_all(y)
        for r in np.unique(recs):
            rows.append({"representation": name, "recording": r,
                         "label": int(rec_label[r]), "score": s[r]})

        perm = {}
        if cfg.n_permutations > 0 and np.isfinite(obs_auc):
            glab = rec_label.to_dict()
            def fp(lab_rows):
                return auc_for(lab_rows)
            perm = permutation_null(fp, glab, recs, cfg.n_permutations,
                                    cfg.seed, obs_auc)

        results[name] = {"recording_auc": obs_auc, "permutation": perm,
                         "n_features": int(keep.sum())}
        print(f"  {name:<12s} recording-level AUC={fmt(obs_auc)}  "
              f"perm p={fmt(perm.get('p_value'), 4)}  "
              f"(null {fmt(perm.get('null_mean'))})")

    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, "oneclass_scores.csv"),
                                  index=False)
    return results


# ==========================================================================
# 7. ELECTRICAL BRANCH  (leakage-controlled)
# ==========================================================================

def dudu_benchmark(du: pd.DataFrame, cfg: Config, out_dir: str) -> dict:
    """
    Four-class DUDU classification under three evaluation protocols, with
    the models the literature actually uses for this problem (RF, kNN and
    an MLP on current-derived features).

    Three protocols because they answer different questions:
      row_random   -- what earlier versions reported (and what most papers
                      report): rows shuffled freely. Neighbouring windows
                      of one run land on both sides of the split.
      chunk_group  -- neighbouring rows kept together, but training chunks
                      still surround each test chunk: interpolation.
      block_split  -- train on the first half of each class's rows, test on
                      the second half: extrapolation to unseen operating
                      time. This is the number that answers "will it work
                      on a new run", and it is the one to headline.
    """
    feat = [c for c in du.columns if c.startswith("stats_") or c.startswith("sec_")]
    X = du[feat].to_numpy(float)
    y4 = du["label4"].astype(int).to_numpy()
    groups = du["recording"].astype(str).to_numpy()
    order = du["row_order"].to_numpy()

    models = {
        "rf": lambda: _rf(cfg.seed, cfg.n_jobs),
        "knn": lambda: KNeighborsClassifier(n_neighbors=5),
        "mlp": lambda: MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=800,
                                     random_state=cfg.seed),
    }

    def evaluate(splits, tag):
        out = []
        for mname, mk in models.items():
            accs, f1s, preds, trues = [], [], [], []
            for tr, te in splits:
                if len(np.unique(y4[tr])) < 2:
                    continue
                sc = StandardScaler().fit(X[tr])
                m = mk().fit(sc.transform(X[tr]), y4[tr])
                p = m.predict(sc.transform(X[te]))
                accs.append(accuracy_score(y4[te], p))
                f1s.append(f1_score(y4[te], p, average="macro"))
                preds.append(p)
                trues.append(y4[te])
            if not accs:
                continue
            yt, yp = np.concatenate(trues), np.concatenate(preds)
            out.append({"protocol": tag, "model": mname,
                        "accuracy": float(np.mean(accs)), "acc_std": float(np.std(accs)),
                        "macro_f1": float(np.mean(f1s)),
                        "kappa": float(cohen_kappa_score(yt, yp))})
        return out

    rng = np.random.default_rng(cfg.seed)
    idx = np.arange(len(y4))
    rand_splits = []
    for _ in range(3):
        perm = rng.permutation(idx)
        cut = len(perm) // 2
        rand_splits.append((perm[:cut], perm[cut:]))

    chunk_splits = grouped_folds(du, "label4", "recording", cfg.n_folds, cfg.seed)

    tr_b, te_b = [], []
    for c in np.unique(y4):
        ci = idx[y4 == c][np.argsort(order[y4 == c])]
        cut = len(ci) // 2
        tr_b.append(ci[:cut])
        te_b.append(ci[cut:])
    block_splits = [(np.concatenate(tr_b), np.concatenate(te_b))]

    rows = (evaluate(rand_splits, "row_random")
            + evaluate(chunk_splits, "chunk_group")
            + evaluate(block_splits, "block_split"))
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(out_dir, "dudu_results.csv"), index=False)
    print(tab.round(3).to_string(index=False))

    gsrc = (du["group_source"].iloc[0] if "group_source" in du.columns else "unknown")
    best = {"__group_source__": gsrc}
    for proto in tab["protocol"].unique():
        s = tab[tab["protocol"] == proto]
        best[proto] = float(s["accuracy"].max())
    leak = float(best.get("row_random", np.nan)) - float(best.get("block_split", np.nan))
    print(f"[dudu] leakage gap (row_random - block_split) = {fmt(leak)}"
          f"  <- report block_split as the headline")
    best.pop("__group_source__", None)
    return {"table": rows, "best_by_protocol": best, "leakage_gap": float(leak),
            "group_source": gsrc}


# ==========================================================================
# 8. CROSS-DOMAIN TRANSFER  (now a well-posed question)
# ==========================================================================

def coral_align(Xs, Xt):
    """
    CORAL: recolour source features to match the target's second-order
    statistics. A closed-form, training-free domain adaptation step.

    It is used here because the two modalities' features differ by orders
    of magnitude (an audio window's spectral area vs. a current trace's),
    and that difference alone made the domains linearly separable in every
    earlier run -- domain accuracy stayed at ~0.985 even after adversarial
    training. Whitening the source and recolouring it with the target's
    covariance removes exactly that mismatch without any labels.
    """
    Xs = np.asarray(Xs, float)
    Xt = np.asarray(Xt, float)
    Cs = np.cov(Xs, rowvar=False) + np.eye(Xs.shape[1])
    Ct = np.cov(Xt, rowvar=False) + np.eye(Xt.shape[1])

    def _p(M, power):
        w, V = np.linalg.eigh(M)
        w = np.clip(w, 1e-8, None)
        return V @ np.diag(w ** power) @ V.T

    return (Xs - Xs.mean(0)) @ _p(Cs, -0.5) @ _p(Ct, 0.5) + Xt.mean(0)


def deep_coral_features(Xs, ys, Xt, cfg: Config):
    """
    Deep CORAL: an encoder trained on the source task while penalizing the
    covariance distance between source and target embeddings.

    Adapted from v10's implementation, with three changes: the encoder
    output (not the classifier output) is returned so the downstream
    evaluation is identical for every alignment variant; batch-norm is
    dropped in favour of layer sizes that behave with 184 source rows; and
    the result is put through the same permutation null as everything else.

    Transductive by construction -- it sees the unlabelled acoustic
    features during training. No labels leak, but say so in the methods.

    Capacity caveat: 184 electrical rows and 20 acoustic recordings do not
    support a deep adaptation model. This is included for completeness, not
    because it is expected to beat the closed-form solution.
    """
    try:
        import torch
        import torch.nn as nn
    except Exception:
        return None
    torch.manual_seed(cfg.seed)
    d = Xs.shape[1]
    h = cfg.coral_hidden
    enc = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(0.2),
                        nn.Linear(h, 16), nn.ReLU())
    head = nn.Linear(16, 2)
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()),
                           lr=cfg.coral_lr)
    ce = nn.CrossEntropyLoss()
    xs = torch.as_tensor(Xs, dtype=torch.float32)
    xt = torch.as_tensor(Xt, dtype=torch.float32)
    ys_t = torch.as_tensor(np.asarray(ys), dtype=torch.long)

    def cov(m):
        m = m - m.mean(0, keepdim=True)
        return (m.T @ m) / max(1, len(m) - 1)

    n = len(xs)
    for _ in range(cfg.coral_epochs):
        perm = torch.randperm(n)
        for i in range(0, n, cfg.coral_batch):
            j = perm[i:i + cfg.coral_batch]
            if len(j) < 4:
                continue
            tsel = torch.randperm(len(xt))[:min(len(xt), cfg.coral_batch * 4)]
            opt.zero_grad()
            zs, zt = enc(xs[j]), enc(xt[tsel])
            closs = torch.sum((cov(zs) - cov(zt)) ** 2) / (4.0 * (16 ** 2))
            loss = ce(head(zs), ys_t[j]) + cfg.coral_lambda * closs
            loss.backward()
            opt.step()
    with torch.no_grad():
        # BOTH domains must come back in the SAME space. Returning only the
        # encoded source (v11's bug) left the downstream classifier fitted on
        # 16-D embeddings and then applied to 13-D raw target features:
        # "X has 13 features, but LogisticRegression is expecting 16".
        return enc(xs).numpy(), enc(xt).numpy()


def transfer_experiment(ac: pd.DataFrame, du: pd.DataFrame, cfg: Config,
                        out_dir: str) -> dict:
    """
    Train on ELECTRICAL, test on ACOUSTIC, on a task both domains share.

    The two datasets have disjoint label sets, so "apply the DUDU head to
    audio" was undefined and every earlier transfer number was really a
    within-domain probe. Binarizing DUDU to healthy vs. any-damage gives
    both domains the same binary question -- healthy vs. faulty -- and the
    13 statistics give both the same feature names. That makes a real
    cross-domain test possible for the first time here.

    Evaluated at RECORDING level on the acoustic side (n = 20), with CORAL
    alignment, and against a permutation null. A result at chance is
    informative: it would say the two modalities' fault signatures do not
    share a linear representation at this feature granularity.
    """
    scols = [f"stats_{s}" for s in SHARED_STATS]
    if not all(c in ac.columns for c in scols) or not all(c in du.columns for c in scols):
        return {}
    A = ac.dropna(subset=["label"]).copy()
    Xa_raw = A[scols].to_numpy(float)
    ya = A["label"].astype(int).to_numpy()
    recs = A["recording"].astype(str).to_numpy()
    Xe = du[scols].to_numpy(float)
    ye = du["label"].astype(int).to_numpy()

    # per-domain standardization first: absolute physical units are not
    # comparable across a microphone and an ammeter
    Xa = StandardScaler().fit_transform(Xa_raw)
    Xe_s = StandardScaler().fit_transform(Xe)

    # each variant is (source_features, target_features) in a common space
    variants = [("raw", Xe_s, Xa), ("coral", coral_align(Xe_s, Xa), Xa)]
    deep = deep_coral_features(Xe_s, ye, Xa, cfg)
    if deep is not None:
        variants.append(("deep_coral", deep[0], deep[1]))

    out = {}
    for tag, Xsrc, Xtgt in variants:
        clf = LogisticRegression(max_iter=3000, class_weight="balanced")
        clf.fit(Xsrc, ye)
        p = clf.predict_proba(Xtgt)[:, 1]
        rec_score = pd.DataFrame({"r": recs, "p": p, "y": ya}).groupby("r").agg(
            p=("p", "mean"), y=("y", "first"))
        try:
            auc = float(roc_auc_score(rec_score["y"], rec_score["p"]))
        except Exception:
            auc = float("nan")

        perm = {}
        if cfg.n_permutations > 0 and np.isfinite(auc):
            # v10 reported transfer AUCs (0.34, 0.39) with no null at all.
            # With 20 recordings the sampling distribution of AUC is wide --
            # roughly +/- 0.12 -- so neither a 0.34 nor a 0.65 means anything
            # without this comparison.
            rng = np.random.default_rng(cfg.seed)
            labs = rec_score["y"].to_numpy()
            null = []
            for _ in range(cfg.n_permutations):
                null.append(roc_auc_score(rng.permutation(labs), rec_score["p"]))
            null = np.array(null)
            perm = {"observed": auc, "null_mean": float(null.mean()),
                    "p_value": float((1 + (null >= auc).sum()) / (len(null) + 1)),
                    "n_permutations": len(null)}
        out[tag] = {"recording_auc": auc, "permutation": perm}
        print(f"  electrical -> acoustic ({tag}): recording AUC={fmt(auc)}"
              f"  perm p={fmt(perm.get('p_value'), 4)}")

    jdump(out, os.path.join(out_dir, "transfer_results.json"))
    return out


# ==========================================================================
# 8b. PAPER-READY EXPORT
# ==========================================================================

def _tex_escape(x):
    out = str(x)
    for a, b in [("\\", r"\textbackslash "), ("_", r"\_"), ("%", r"\%"),
                 ("&", r"\&"), ("#", r"\#"), ("$", r"\$")]:
        out = out.replace(a, b)
    return out


def _write_table(df: pd.DataFrame, out_dir: str, name: str, caption: str,
                 label: str) -> None:
    """Write one table as CSV and as a standalone LaTeX tabular."""
    df.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
    cols = list(df.columns)
    lines = [r"\begin{table}[htbp]", r"\centering",
             f"\\caption{{{caption}}}", f"\\label{{tab:{label}}}",
             r"\begin{tabular}{" + "l" + "r" * (len(cols) - 1) + "}",
             r"\hline",
             " & ".join(_tex_escape(c) for c in cols) + r" \\",
             r"\hline"]
    for _, r in df.iterrows():
        lines.append(" & ".join(_tex_escape(v) for v in r.tolist()) + r" \\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(out_dir, f"{name}.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _p(v, nd=4):
    """p-values: report < 1/(n+1) as such rather than as a bare floor value."""
    try:
        f = float(v)
    except Exception:
        return "n/a"
    if not np.isfinite(f):
        return "n/a"
    return f"{f:.{nd}f}"


def export_paper_tables(res: dict, cfg: Config, out_dir: str) -> str:
    """
    Write every number a manuscript needs into `paper_tables/`, as CSV (for
    re-use), LaTeX (for direct input), and one Markdown digest.

    The tables are deliberately built from the same `res` dictionary the
    report reads, so a figure in the paper and a line in metrics.json cannot
    drift apart. Every accuracy is accompanied by its permutation p-value,
    its bootstrap interval and the number of independent units behind it --
    reporting an accuracy without those three, on a corpus of 20 recordings,
    is what produced the misleading results this pipeline was rebuilt to
    catch.
    """
    pdir = ensure_dir(os.path.join(out_dir, "paper_tables"))

    # ---- Table 1: representation benchmark --------------------------------
    sup = res.get("supervised", {})
    if sup:
        rows = []
        for k, v in sup.items():
            ci = v.get("recording_acc_ci95", (np.nan, np.nan))
            perm = v.get("permutation", {})
            rows.append({
                "Representation": k,
                "Features": v.get("n_features"),
                "Window acc.": fmt(v.get("window_acc")),
                "Recording acc.": fmt(v.get("per_recording_acc")),
                "Correct/N": f"{v.get('n_correct')}/{v.get('n_recordings')}",
                "95% CI": f"[{fmt(ci[0], 2)}, {fmt(ci[1], 2)}]",
                "Binomial p": _p(v.get("binomial_p")),
                "Perm. null": fmt(perm.get("null_mean")),
                "Perm. p": _p(perm.get("p_value")),
                "Perm. unit": perm.get("permuted_unit", "recording"),
            })
        _write_table(pd.DataFrame(rows), pdir, "table1_representations",
                     "Supervised debonding classification by representation, "
                     "under recording-grouped cross-validation. Permutation "
                     "p-values are computed by shuffling condition labels across "
                     "recordings, recomputing folds for each shuffle.",
                     "representations")

    # ---- Table 2: one-class detection -------------------------------------
    oc = res.get("oneclass", {})
    if oc:
        rows = []
        for k, v in oc.items():
            perm = v.get("permutation", {})
            rows.append({"Representation": k,
                         "Features": v.get("n_features"),
                         "Recording AUC": fmt(v.get("recording_auc")),
                         "Perm. null AUC": fmt(perm.get("null_mean")),
                         "Perm. p": _p(perm.get("p_value"))})
        _write_table(pd.DataFrame(rows), pdir, "table2_oneclass",
                     "One-class anomaly detection: models fitted on re-bonded "
                     "recordings only, leave-one-recording-out, scored by "
                     "Mahalanobis distance and evaluated at recording level.",
                     "oneclass")

    # ---- Table 3: confound probes -----------------------------------------
    pq, pb = res.get("probe_quiet", {}), res.get("probe_out_of_band", {})
    if pq or pb:
        rows = []
        for tag, d in (("Quiet windows", pq), ("Frequency block", pb)):
            for k, v in d.items():
                rows.append({"Probe": f"{tag}: {k}",
                             "Recording acc.": fmt(v.get("per_recording_acc")),
                             "Correct/N": f"{v.get('n_correct')}/{v.get('n_recordings')}",
                             "Perm. p": _p((v.get("permutation") or {}).get("p_value"))})
        _write_table(pd.DataFrame(rows), pdir, "table3_confound_probes",
                     "Confound probes. The quiet-window probe uses only the "
                     "lowest-energy windows of each recording; the frequency "
                     "blocks split the log-mel representation into thirds. "
                     "Above-chance accuracy in either indicates that the "
                     "recording environment, not the magnet, carries the "
                     "discriminative information.", "probes")

    # ---- Table 4: electrical protocols -------------------------------------
    du = res.get("dudu", {})
    if du.get("table"):
        t = pd.DataFrame(du["table"])
        t = t.rename(columns={"protocol": "Protocol", "model": "Model",
                              "accuracy": "Accuracy", "acc_std": "SD",
                              "macro_f1": "Macro-F1", "kappa": "Kappa"})
        for c in ("Accuracy", "SD", "Macro-F1", "Kappa"):
            if c in t:
                t[c] = t[c].map(lambda v: fmt(v))
        _write_table(t, pdir, "table4_electrical",
                     "DUDU-BLDC four-class classification under three evaluation "
                     "protocols. The block split is the only protocol that tests "
                     "extrapolation to unseen operating time; the gap between it "
                     "and the random split quantifies the leakage present in the "
                     "conventional evaluation.", "electrical")

    # ---- Table 5: transfer --------------------------------------------------
    tr = res.get("transfer", {})
    if tr:
        rows = []
        for k, v in tr.items():
            perm = v.get("permutation", {})
            rows.append({"Alignment": k,
                         "Recording AUC": fmt(v.get("recording_auc")),
                         "Perm. null": fmt(perm.get("null_mean")),
                         "Perm. p": _p(perm.get("p_value"))})
        _write_table(pd.DataFrame(rows), pdir, "table5_transfer",
                     "Cross-domain transfer: models trained on the electrical "
                     "domain and evaluated on acoustic recordings, on the "
                     "binarised healthy-versus-faulty task shared by both "
                     "domains.", "transfer")

    # ---- Table 6: acoustic front end ---------------------------------------
    fe = res.get("frontend", {})
    if fe:
        rows = [{"Quantity": "Recordings", "Value": fe.get("n_recordings")},
                {"Quantity": "Estimated/nominal shaft-rate ratio (median)",
                 "Value": fmt(fe.get("ratio_median"))},
                {"Quantity": "Ratio range",
                 "Value": f"[{fmt(fe.get('ratio_min'))}, {fmt(fe.get('ratio_max'))}]"},
                {"Quantity": "Dominant order (median)",
                 "Value": fmt(fe.get("dominant_order_median"), 1)},
                {"Quantity": "Dominant order (mode)",
                 "Value": fe.get("dominant_order_mode")},
                {"Quantity": "Comb contrast (median)",
                 "Value": fmt(fe.get("comb_contrast_median"))}]
        _write_table(pd.DataFrame(rows), pdir, "table6_frontend",
                     "Acoustic front-end diagnostics. The dominant rotational "
                     "order estimates the commutator segment count of the "
                     "brushed motor.", "frontend")

    # ---- run manifest: everything needed to reproduce the numbers ----------
    manifest = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": {k: v for k, v in vars(cfg).items()},
        "python": sys.version.split()[0],
        "packages": {},
        "data": res.get("provenance", {}),
        "sessions": res.get("sessions", {}),
        "verdict": res.get("verdict", {}),
    }
    for mod in ("numpy", "pandas", "scipy", "sklearn"):
        try:
            manifest["packages"][mod] = __import__(mod).__version__
        except Exception:
            manifest["packages"][mod] = "n/a"
    try:
        import torch as _t
        manifest["packages"]["torch"] = _t.__version__
    except Exception:
        manifest["packages"]["torch"] = "not installed"
    jdump(manifest, os.path.join(pdir, "run_manifest.json"))

    # ---- methods paragraph, with the settings actually used ----------------
    m = [
        "## Methods paragraph (auto-generated from this run)",
        "",
        f"Acoustic recordings were resampled to {cfg.fs_target} Hz and divided "
        f"into {cfg.window_sec:.2f} s windows with {cfg.hop_sec:.2f} s hop. Shaft "
        f"rotation rate was estimated per recording by a {cfg.n_comb_harmonics}-tooth "
        f"harmonic comb search within +/-{cfg.speed_search:.0%} of the nominal "
        f"speed, and the dominant rotational order was recorded as an estimate of "
        f"the commutator segment count. Four representations were compared: "
        f"thirteen time- and frequency-domain statistics shared with the electrical "
        f"domain; {cfg.n_order_bands} log-energy bands of the order spectrum; "
        f"{cfg.n_env_bands} bands of the squared envelope spectrum of a "
        f"kurtogram-selected band, together with commutation-sideband ratios; and "
        f"{cfg.n_mels} log-mel band statistics.",
        "",
        f"All acoustic models were evaluated with {cfg.n_folds}-fold "
        f"cross-validation grouped by recording, so that no window from a test "
        f"recording appeared in training. Results are reported per window and as a "
        f"per-recording majority vote, the latter reflecting the "
        f"{res.get('supervised', {}).get('stats13', {}).get('n_recordings', 'N')} "
        f"independent recordings that constitute the effective sample size. "
        f"Significance was assessed by a permutation null of "
        f"{cfg.n_permutations} label shuffles applied at the group level, with "
        f"cross-validation folds recomputed for each shuffled labelling; "
        f"confidence intervals are {cfg.n_bootstrap}-sample percentile bootstraps. "
        f"Per-recording feature normalisation was "
        f"{'applied' if cfg.recording_norm else 'not applied'} in this run.",
        "",
        "Electrical data were evaluated under three protocols: a random row "
        "split, a grouped split in which neighbouring rows of the same run are "
        "kept together, and an order-preserving block split that tests "
        "extrapolation to unseen operating time. Cross-domain transfer was "
        "assessed by binarising the electrical labels to healthy versus faulty, "
        "training on the electrical domain, and evaluating recording-level AUC on "
        "the acoustic domain, with and without CORAL alignment.",
    ]
    with open(os.path.join(pdir, "methods_paragraph.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(m))

    # ---- digest -------------------------------------------------------------
    d = ["# Results digest", "",
         f"Run: {time.strftime('%Y-%m-%d %H:%M:%S')}  |  seed {cfg.seed}  |  "
         f"{cfg.n_permutations} permutations  |  recording_norm={cfg.recording_norm}", ""]
    vd = res.get("verdict", {})
    if vd:
        d += [f"**Verdict: {vd.get('verdict', '').replace('_', ' ').upper()}**", ""]
        d += [f"- {f}" for f in vd.get("flags", [])] + [""]
    se = res.get("sessions", {})
    if se:
        d += [f"Sessions: {se.get('n_sessions')} inferred; timestamps usable = "
              f"{se.get('timestamps_usable')}; all sessions label-pure = "
              f"{se.get('sessions_pure')}", ""]
    if du:
        d += [f"Electrical leakage gap (random - block split): "
              f"{fmt(du.get('leakage_gap'))}; CV groups from "
              f"{du.get('group_source', 'unknown')}", ""]
    d += ["Files in this folder:", ""]
    for f in sorted(os.listdir(pdir)):
        d.append(f"- `{f}`")
    digest = os.path.join(pdir, "RESULTS_DIGEST.md")
    with open(digest, "w", encoding="utf-8") as f:
        f.write("\n".join(d))

    print(f"\n[paper] {len(os.listdir(pdir))} files written to "
          f"{os.path.abspath(pdir)}")
    print(f"[paper] tables as .csv and .tex, plus methods_paragraph.md, "
          f"run_manifest.json and RESULTS_DIGEST.md")
    return pdir


# ==========================================================================
# 9. REPORT
# ==========================================================================

def write_report(res, cfg, out_dir):
    L, w = [], None
    L = []
    w = L.append
    w("# Cross-Modality Magnet-Fault Diagnosis -- v8 Results")
    w("")
    w(f"generated {time.strftime('%Y-%m-%d %H:%M:%S')}  |  "
      f"recording_norm={cfg.recording_norm}  |  permutations={cfg.n_permutations}")
    w("")

    vd = res.get("verdict", {})
    if vd:
        w("## 0. Verdict")
        w("")
        w(f"**{vd.get('verdict', '').replace('_', ' ').upper()}**")
        w("")
        for f in vd.get("flags", []):
            w(f"- {f}")
        w("")
        if vd.get("verdict") == "environment_confound":
            w("> The acoustic classification numbers below describe the recording "
              "conditions, not the magnet. They should be reported as a "
              "demonstration of the confound and of the protocol that detects it. "
              "A debonding-detection claim is not supportable from this corpus; "
              "re-recording both magnet states interleaved within each session is "
              "the experiment that would settle it.")
        w("")

    fe = res.get("frontend", {})
    if fe:
        w("## 1. Acoustic front end (physics check)")
        w("")
        w(f"- recordings processed: {fe.get('n_recordings')}")
        w(f"- estimated/nominal shaft-rate ratio: median {fmt(fe.get('ratio_median'))}, "
          f"range [{fmt(fe.get('ratio_min'))}, {fmt(fe.get('ratio_max'))}]")
        w(f"- dominant rotational order (commutator segment estimate): "
          f"median {fmt(fe.get('dominant_order_median'), 1)}, "
          f"mode {fe.get('dominant_order_mode')}")
        w(f"- comb contrast: median {fmt(fe.get('comb_contrast_median'))}")
        w("")
        w("A dominant order well above 1 is expected for a brush-commutated "
          "motor: the loud periodic event is commutation, not shaft rotation. "
          "A consistent dominant order across recordings supports the "
          "sideband features; a scattered one means no stable periodicity was "
          "found and the envelope features should be treated as unanchored.")
        w("")

    se = res.get("sessions", {})
    if se:
        w("## 1b. Capture sessions (read this before any accuracy below)")
        w("")
        w(f"- sessions inferred: {se.get('n_sessions')}  |  timestamps available: "
          f"{se.get('timestamps_available')}")
        w(f"- every session label-pure: **{se.get('sessions_pure')}**")
        w("")
        if not se.get("timestamps_usable", False):
            w("> **Session structure could not be established.** The only "
              "timestamps available are file modification times, which record "
              "when the dataset was copied, not when it was recorded. The "
              "session confound is therefore neither confirmed nor excluded by "
              "the data; it must be established from the lab record. Until it "
              "is, treat the confound probes in section 1c as the primary "
              "evidence.")
        elif se.get("sessions_pure") and se.get("n_sessions", 0) > 1:
            w("> **Session and condition are confounded.** Each capture session "
              "contains only one magnet condition, so room tone, phone placement "
              "and background noise predict the label exactly as well as the "
              "magnet does. No classification accuracy computed from this corpus "
              "can separate the two explanations. Report the accuracies as "
              "descriptive, state this limitation explicitly, and treat "
              "re-recording both conditions interleaved within each session as "
              "the required next experiment.")
        else:
            w("Sessions are not label-pure, so permutation nulls below are "
              "computed at the session level, which is the correct unit of "
              "independence when recordings cluster in time.")
        w("")

    pq = res.get("probe_quiet", {})
    pb = res.get("probe_out_of_band", {})
    if pq or pb:
        w("## 1c. Confound probes")
        w("")
        w("| probe | per-recording | perm p |")
        w("|---|---|---|")
        for k, v in pq.items():
            w(f"| quiet windows / {k} | {fmt(v.get('per_recording_acc'))} "
              f"({v.get('n_correct')}/{v.get('n_recordings')}) "
              f"| {fmt(v.get('permutation', {}).get('p_value'), 4)} |")
        for k, v in pb.items():
            w(f"| {k} | {fmt(v.get('per_recording_acc'))} "
              f"({v.get('n_correct')}/{v.get('n_recordings')}) "
              f"| {fmt(v.get('permutation', {}).get('p_value'), 4)} |")
        w("")
        w("The quiet-window probe uses only the lowest-energy windows, where the "
          "motor contributes least. If the condition is still predictable there, "
          "the classifier is reading the recording environment rather than the "
          "magnet, and the headline accuracies must be discounted accordingly.")
        w("")

    sup = res.get("supervised", {})
    if sup:
        w("## 2. Supervised benchmark, all representations (recording-grouped CV)")
        w("")
        w("| representation | #feat | window acc | per-recording | 95% CI | binom p | perm p |")
        w("|---|---|---|---|---|---|---|")
        for k, v in sup.items():
            ci = v.get("recording_acc_ci95", (np.nan, np.nan))
            w(f"| {k} | {v.get('n_features')} | {fmt(v.get('window_acc'))} "
              f"| {fmt(v.get('per_recording_acc'))} ({v.get('n_correct')}/"
              f"{v.get('n_recordings')}) | [{fmt(ci[0])}, {fmt(ci[1])}] "
              f"| {fmt(v.get('binomial_p'), 4)} "
              f"| {fmt(v.get('permutation', {}).get('p_value'), 4)} |")
        w("")
        w("The permutation p-value is the decisive column. An accuracy above "
          "chance that sits inside its own group-level null is not evidence of "
          "a debonding signature. Note also which unit was permuted: "
          "`session` where sessions are mixed, `recording` otherwise. A p-value "
          "sitting exactly at the 1/(n+1) floor across several representations "
          "is worth re-checking -- it is the classic symptom of a null whose "
          "folds were not recomputed per shuffled labelling.")
        w("")

    oc = res.get("oneclass", {})
    if oc:
        w("## 3. One-class detection (primary acoustic experiment)")
        w("")
        w("| representation | recording AUC | null mean | perm p |")
        w("|---|---|---|---|")
        for k, v in oc.items():
            p = v.get("permutation", {})
            w(f"| {k} | {fmt(v.get('recording_auc'))} | {fmt(p.get('null_mean'))} "
              f"| {fmt(p.get('p_value'), 4)} |")
        w("")
        w("Fitted on re-bonded recordings only, leave-one-recording-out, scored "
          "by Mahalanobis distance. The detector never sees a fault label, so a "
          "per-recording fingerprint cannot be exploited; a significant AUC here "
          "is much stronger evidence than the supervised numbers above.")
        w("")

    du = res.get("dudu", {})
    if du:
        w("## 4. Electrical branch (leakage-controlled)")
        w("")
        w("| protocol | best accuracy |")
        w("|---|---|")
        for k, v in du.get("best_by_protocol", {}).items():
            w(f"| {k} | {fmt(v)} |")
        w("")
        w(f"CV group source: **{du.get('group_source', 'unknown')}** "
          f"(`experiment_id` = real physical runs recovered from healthy.csv / "
          f"faulty.csv; `chunk_heuristic` = arbitrary contiguous chunks).")
        w("")
        w(f"Leakage gap (row_random - block_split) = **{fmt(du.get('leakage_gap'))}**. "
          f"Report the block split as the headline: it is the only protocol that "
          f"tests extrapolation to unseen operating time rather than "
          f"interpolation between neighbouring windows of the same run.")
        w("")

    tr = res.get("transfer", {})
    if tr:
        w("## 5. Cross-domain transfer (electrical -> acoustic, binarized)")
        w("")
        w("| alignment | recording AUC | perm p |")
        w("|---|---|---|")
        for k, v in tr.items():
            w(f"| {k} | {fmt(v.get('recording_auc'))} "
              f"| {fmt(v.get('permutation', {}).get('p_value'), 4)} |")
        w("")
        w("Both datasets are reduced to the same binary question (healthy vs. "
          "faulty) over the same 13 statistics, which is what makes this a real "
          "cross-domain test rather than a within-domain probe. CORAL aligns the "
          "second-order statistics of the two modalities without labels.")
        w("")

    w("## 6. Artifacts")
    w("")
    for f in sorted(os.listdir(out_dir)):
        if f.lower().endswith((".csv", ".json", ".png", ".txt")):
            w(f"- `{f}`")
    path = os.path.join(out_dir, "REPORT.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))
    return path


# ==========================================================================
# 10. MAIN
# ==========================================================================

def build_parser():
    p = argparse.ArgumentParser(
        description="Cross-modality magnet-fault diagnosis, v8",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--stage", default="all",
                   choices=["audit", "features", "sessions", "confound",
                            "supervised", "oneclass", "dudu", "transfer", "all"])
    p.add_argument("--root", default="")
    p.add_argument("--metadata_csv", default="")
    p.add_argument("--motors_csv", default="")
    p.add_argument("--out_dir", default=CFG.out_dir)
    p.add_argument("--seed", type=int, default=CFG.seed)
    p.add_argument("--n_folds", type=int, default=CFG.n_folds)
    p.add_argument("--n_permutations", type=int, default=CFG.n_permutations)
    p.add_argument("--n_bootstrap", type=int, default=CFG.n_bootstrap)
    p.add_argument("--recording_norm", action="store_true",
                   help="per-recording feature z-scoring (removes the constant "
                        "per-recording offset that made windows 98%% "
                        "recording-identifiable)")
    p.add_argument("--window_sec", type=float, default=CFG.window_sec)
    p.add_argument("--hop_sec", type=float, default=CFG.hop_sec)
    p.add_argument("--session_gap_min", type=float, default=CFG.session_gap_min,
                   help="gap in minutes that starts a new capture session")
    p.add_argument("--quiet_quantile", type=float, default=CFG.quiet_quantile)
    p.add_argument("--embed_dim", type=int, default=CFG.embed_dim)
    p.add_argument("--no_cache", action="store_true")
    return p


def get_features(cfg, paths):
    ac_cache = os.path.join(cfg.out_dir, "features_acoustic.csv")
    du_cache = os.path.join(cfg.out_dir, "features_dudu.csv")
    fe_cache = os.path.join(cfg.out_dir, "acoustic_frontend.csv")
    if cfg.use_cache and all(os.path.exists(p) for p in (ac_cache, du_cache, fe_cache)):
        print("[data] reusing cached features (--no_cache to re-extract)")
        return pd.read_csv(ac_cache), pd.read_csv(du_cache), pd.read_csv(fe_cache)
    ac, fe = load_acoustic(paths, cfg)
    du = load_dudu(paths, cfg)
    ac.to_csv(ac_cache, index=False)
    du.to_csv(du_cache, index=False)
    fe.to_csv(fe_cache, index=False)
    return ac, du, fe


def main(argv=None):
    a = build_parser().parse_args(argv)
    CFG.root = a.root
    CFG.metadata_csv = a.metadata_csv
    CFG.motors_csv = a.motors_csv
    CFG.out_dir = a.out_dir
    CFG.seed = a.seed
    CFG.n_folds = a.n_folds
    CFG.n_permutations = a.n_permutations
    CFG.n_bootstrap = a.n_bootstrap
    CFG.recording_norm = a.recording_norm
    CFG.window_sec = a.window_sec
    CFG.hop_sec = a.hop_sec
    CFG.session_gap_min = a.session_gap_min
    CFG.quiet_quantile = a.quiet_quantile
    CFG.embed_dim = a.embed_dim
    CFG.use_cache = not a.no_cache
    set_seed(CFG.seed)
    out_dir = ensure_dir(CFG.out_dir)

    print("=" * 78)
    print(" Cross-Modality Magnet-Fault Diagnosis -- v8")
    print(f" recording_norm={CFG.recording_norm}  permutations={CFG.n_permutations}")
    print("=" * 78)

    paths = discover(CFG)
    txt = audit(CFG, paths)
    with open(os.path.join(out_dir, "data_audit.txt"), "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt)
    if a.stage == "audit":
        return
    if not (paths["metadata_csv"] and paths["motors_csv"]):
        print("\n[FATAL] dataset(s) not found -- pass --root / --metadata_csv / --motors_csv")
        sys.exit(2)

    res = {}
    ac, du, fe = get_features(CFG, paths)

    if not fe.empty:
        r = fe["shaft_ratio"].dropna()
        do = fe["dominant_order"].dropna()
        res["frontend"] = {
            "n_recordings": int(len(fe)),
            "ratio_median": float(r.median()) if len(r) else np.nan,
            "ratio_min": float(r.min()) if len(r) else np.nan,
            "ratio_max": float(r.max()) if len(r) else np.nan,
            "dominant_order_median": float(do.median()) if len(do) else np.nan,
            "dominant_order_mode": (int(do.mode().iloc[0]) if len(do) else None),
            "comb_contrast_median": float(fe["comb_contrast"].median()),
        }
        f = res["frontend"]
        print(f"\n[frontend] shaft-rate ratio median={fmt(f['ratio_median'])} "
              f"[{fmt(f['ratio_min'])}, {fmt(f['ratio_max'])}]  "
              f"dominant order median={fmt(f['dominant_order_median'], 1)} "
              f"(mode {f['dominant_order_mode']})")
        if abs((f["ratio_median"] or 1) - 1.0) > 0.1:
            print("[frontend][NOTE] the estimated shaft rate departs from the "
                  "metadata RPM by >10% -- the metadata speed is a commanded, "
                  "not an actual, value.")

    # ---- sessions: the confound that outranks every accuracy below --------
    sess = infer_sessions(ac, paths, CFG)
    sess.to_csv(os.path.join(out_dir, "sessions.csv"), index=False)
    ac = ac.merge(sess[["recording", "session"]], on="recording", how="left")
    ct = (pd.crosstab(sess["session"], sess["label"])
          if "label" in sess.columns else pd.DataFrame())
    res["sessions"] = {
        "n_sessions": int(sess["session"].nunique()),
        "sessions_pure": bool(sess.attrs.get("sessions_pure", False)),
        "contingency": ct.to_dict(),
        "timestamps_available": bool(sess["timestamp"].notna().any()),
        "timestamps_usable": bool(sess.attrs.get("timestamps_usable", False)),
    }
    if a.stage == "sessions":
        jdump(res, os.path.join(out_dir, "metrics.json"))
        return

    ac = build_embedding(ac, CFG)

    if a.stage in ("features",):
        jdump(res, os.path.join(out_dir, "metrics.json"))
        return

    if a.stage in ("confound", "all"):
        print("\n[confound] quiet-window probe (motor contributes least here)")
        res["probe_quiet"] = quiet_window_probe(ac, CFG, out_dir)
        print("\n[confound] out-of-band probe (where does the information live?)")
        res["probe_out_of_band"] = out_of_band_probe(ac, CFG, out_dir, fe)
        if a.stage == "confound":
            jdump(res, os.path.join(out_dir, "metrics.json"))
            return

    if a.stage in ("supervised", "all"):
        print("\n[supervised] representation benchmark, recording-grouped CV")
        res["supervised"] = supervised_benchmark(ac, CFG, out_dir)
    if res.get("probe_quiet") and res.get("supervised"):
        res["verdict"] = confound_verdict(res.get("probe_quiet", {}),
                                          res.get("probe_out_of_band", {}),
                                          res.get("supervised", {}))

    if a.stage in ("oneclass", "all"):
        print("\n[one-class] fit on healthy recordings only, leave-one-recording-out")
        res["oneclass"] = oneclass_benchmark(ac, CFG, out_dir)
    if a.stage in ("dudu", "all"):
        print("\n[dudu] three evaluation protocols x three models")
        res["dudu"] = dudu_benchmark(du, CFG, out_dir)
    if a.stage in ("transfer", "all"):
        print("\n[transfer] electrical -> acoustic on the binarized shared task")
        res["transfer"] = transfer_experiment(ac, du, CFG, out_dir)

    jdump(res, os.path.join(out_dir, "metrics.json"))
    rp = write_report(res, CFG, out_dir)
    export_paper_tables(res, CFG, out_dir)
    print(f"\nDone. {os.path.basename(rp)} + metrics.json in {os.path.abspath(out_dir)}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\ninterrupted")
    except Exception:
        traceback.print_exc()
        sys.exit(1)