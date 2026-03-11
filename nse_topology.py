import os, sys
os.system(f'{sys.executable} -m pip install ripser persim giotto-ph -q')

import psutil
from multiprocessing import Pool
from functools import partial
import itertools
import re
import glob
import pickle
import warnings
import time
import numpy as np
from scipy import signal as sp_signal
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

warnings.filterwarnings('ignore')

try:
    from gph import ripser_parallel
    from ripser import ripser
    from persim import plot_diagrams, wasserstein
    HAS_RIPSER = True
    print("ripser OK")
except ImportError:
    HAS_RIPSER = False
    print("WARNING: ripser not found. Run: pip install ripser persim giotto-ph")

# ----------------------------------------
# CONSTANTS
# ----------------------------------------

TASK_MAP = {
    'eyesclosed': 'EC',
    'eyesopen':   'EO',
    'mathematic': 'SUB',
    'memory':     'MEM',
    'music':      'MUS',
}

TASKS    = ['EC', 'EO', 'SUB', 'MEM', 'MUS']
SESSIONS = [1, 2, 3]

BANDS = {
    'theta': (4,  8),
    'alpha': (8, 13),
    'beta':  (13, 30),
}

EMBEDDING_DIM = 3
EMBEDDING_TAU = 10
DOWNSAMPLE_HZ = 50
MAX_POINTS    = 2000
DENSITY_BINS  = 64
FILTER_ORDER  = 4
N_THREADS     = psutil.cpu_count(logical=False)

# ----------------------------------------
# BRAINVISION READER
# ----------------------------------------

def parse_vhdr(vhdr_path):
    config, channels, section = {}, {}, None
    with open(vhdr_path, 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith(';'):
                continue
            if line.startswith('[') and line.endswith(']'):
                section = line[1:-1].lower()
                continue
            if '=' not in line:
                continue
            key, _, val = line.partition('=')
            key, val = key.strip(), val.strip()
            if section == 'common infos':
                config[key.lower()] = val
            elif section == 'binary infos':
                config[key.lower()] = val
            elif section == 'channel infos':
                idx = int(re.sub(r'[^0-9]', '', key)) - 1
                parts = val.split(',')
                res = float(parts[2].strip()) if len(parts) > 2 and parts[2].strip() else 1.0
                channels[idx] = {'name': parts[0].strip(), 'resolution': res}
    sfreq     = 1e6 / float(config.get('samplinginterval', 2000))
    n_ch      = len(channels)
    ch_names  = [channels[i]['name'] for i in range(n_ch)]
    ch_res    = [channels[i]['resolution'] for i in range(n_ch)]
    data_file = config.get('datafile', '').strip()
    binary_fmt = config.get('binaryformat', 'int_16').lower()
    return {
        'sfreq': sfreq, 'n_channels': n_ch,
        'channel_names': ch_names, 'channel_resolution': ch_res,
        'data_file': data_file, 'binary_format': binary_fmt,
    }


def read_brainvision(vhdr_path):
    meta     = parse_vhdr(vhdr_path)
    base_dir = os.path.dirname(vhdr_path)
    eeg_file = meta['data_file']
    if not os.path.isabs(eeg_file):
        eeg_file = os.path.join(base_dir, eeg_file)
    if not os.path.exists(eeg_file):
        eeg_file = vhdr_path.replace('.vhdr', '.eeg')
    n_ch = meta['n_channels']
    res  = np.array(meta['channel_resolution'], dtype=np.float32)
    fmt  = meta['binary_format']
    if 'int_16' in fmt or 'int16' in fmt:
        dtype = np.int16
    elif 'int_32' in fmt or 'int32' in fmt:
        dtype = np.int32
    elif 'float_32' in fmt or 'float32' in fmt:
        dtype = np.float32
    else:
        dtype = np.int16
    bps = np.dtype(dtype).itemsize
    file_size = os.path.getsize(eeg_file)
    n_samples = file_size // (n_ch * bps)
    raw = np.fromfile(eeg_file, dtype=dtype)
    raw = raw[:n_samples * n_ch].reshape(n_samples, n_ch).T.astype(np.float32)
    raw *= res[:, np.newaxis]
    return raw, meta['sfreq'], meta['channel_names']


def find_subject_files(root, subject_id, session_id):
    sub_str = f"sub-{subject_id:02d}"
    ses_str = f"ses-session{session_id}"
    eeg_dir = os.path.join(root, sub_str, ses_str, 'eeg')
    if not os.path.isdir(eeg_dir):
        return {}
    task_files = {}
    for vhdr in glob.glob(os.path.join(eeg_dir, '*.vhdr')):
        fname = os.path.basename(vhdr).lower()
        m = re.search(r'task-([a-z]+)', fname)
        if not m:
            continue
        canonical = TASK_MAP.get(m.group(1))
        if canonical:
            task_files[canonical] = vhdr
    return task_files

# ----------------------------------------
# SIGNAL PROCESSING
# ----------------------------------------

def bandpass(data, sfreq, low, high, order=FILTER_ORDER):
    nyq = sfreq / 2.0
    b, a = sp_signal.butter(order, [low / nyq, high / nyq], btype='band')
    return sp_signal.filtfilt(b, a, data, axis=1)


def avg_ref(data):
    return data - data.mean(axis=0, keepdims=True)


def downsample(data, sfreq, target_hz):
    factor = int(sfreq / target_hz)
    if factor <= 1:
        return data, sfreq
    return data[:, ::factor], sfreq / factor


def select_channels(data, ch_names, n=4):
    preferred = ['Fz', 'Cz', 'Pz', 'Oz', 'F3', 'F4', 'P3', 'P4',
                 'T7', 'T8', 'C3', 'C4', 'Fp1', 'Fp2', 'O1', 'O2']
    indices = []
    for name in preferred:
        if name in ch_names and len(indices) < n:
            indices.append(ch_names.index(name))
    if len(indices) < n:
        step = max(1, len(ch_names) // n)
        for i in range(0, len(ch_names), step):
            if i not in indices and len(indices) < n:
                indices.append(i)
    return data[indices, :]

# ----------------------------------------
# PHASE SPACE
# ----------------------------------------

def delay_embed_channel(signal_1d, dim, tau):
    n = len(signal_1d)
    n_points = n - (dim - 1) * tau
    if n_points < 10:
        return None
    return np.column_stack([
        signal_1d[i * tau: i * tau + n_points]
        for i in range(dim)
    ])


def build_phase_space(data_filtered, sfreq, band_name,
                      ch_names=None, n_ch_select=4,
                      dim=EMBEDDING_DIM, tau=EMBEDDING_TAU,
                      max_points=MAX_POINTS):
    if ch_names:
        data_sel = select_channels(data_filtered, ch_names, n=n_ch_select)
    else:
        data_sel = data_filtered[:min(n_ch_select, data_filtered.shape[0]), :]
    clouds = []
    for ch_idx in range(data_sel.shape[0]):
        emb = delay_embed_channel(data_sel[ch_idx], dim, tau)
        if emb is not None:
            clouds.append(emb)
    if not clouds:
        return None
    min_len = min(c.shape[0] for c in clouds)
    cloud = np.mean([c[:min_len] for c in clouds], axis=0)
    cloud = StandardScaler().fit_transform(cloud)
    if cloud.shape[1] > 3:
        cloud = PCA(n_components=3).fit_transform(cloud)
    if len(cloud) > max_points:
        idx = np.linspace(0, len(cloud) - 1, max_points, dtype=int)
        cloud = cloud[idx]
    return cloud.astype(np.float32)

# ----------------------------------------
# PERSISTENT HOMOLOGY
# ----------------------------------------

def compute_persistence(cloud, maxdim=1):
    if not HAS_RIPSER:
        return None
    if cloud is None or len(cloud) < 10:
        return None
    t0 = time.time()
    result = ripser_parallel(cloud, maxdim=maxdim, n_threads=N_THREADS)
    dgms = result['dgms']
    print(f"        ripser: {time.time()-t0:.1f}s", flush=True)
    H0 = dgms[0]
    H0 = H0[np.isfinite(H0[:, 1])]
    H1 = dgms[1] if len(dgms) > 1 else np.array([]).reshape(0, 2)
    H1 = H1[np.isfinite(H1[:, 1])]
    return {'H0': H0, 'H1': H1, 'raw': dgms}


def persistence_stats(dgm_dict):
    if dgm_dict is None:
        return {}
    out = {}
    for dim_name, dgm in [('H0', dgm_dict['H0']), ('H1', dgm_dict['H1'])]:
        if len(dgm) == 0:
            out[dim_name] = {'n_features': 0, 'max_pers': 0, 'mean_pers': 0, 'total_pers': 0}
            continue
        pers = dgm[:, 1] - dgm[:, 0]
        out[dim_name] = {
            'n_features': len(pers),
            'max_pers':   float(pers.max()),
            'mean_pers':  float(pers.mean()),
            'total_pers': float(pers.sum()),
            'n_long':     int(np.sum(pers > np.percentile(pers, 75))),
        }
    return out

# ----------------------------------------
# WASSERSTEIN DISTANCE (faster than bottleneck)
# ----------------------------------------

def wasserstein_distance(dgm1, dgm2, dim='H1', top_n=50):
    if not HAS_RIPSER:
        return np.nan
    if dgm1 is None or dgm2 is None:
        return np.nan
    d1 = dgm1[dim].copy()
    d2 = dgm2[dim].copy()
    if len(d1) == 0 and len(d2) == 0:
        return 0.0
    if len(d1) == 0 or len(d2) == 0:
        nonempty = d1 if len(d2) == 0 else d2
        return float((nonempty[:, 1] - nonempty[:, 0]).sum())
    def top_features(dgm, n):
        pers = dgm[:, 1] - dgm[:, 0]
        idx = np.argsort(pers)[-n:]
        return dgm[idx]
    d1 = top_features(d1, top_n)
    d2 = top_features(d2, top_n)
    try:
        return float(wasserstein(d1, d2))
    except Exception:
        return np.nan


def wrapper_wass(entries, dim, pair):
    i, j = pair
    return wasserstein_distance(entries[i]['dgm'], entries[j]['dgm'], dim=dim)

# ----------------------------------------
# DENSITY MAP
# ----------------------------------------

def compute_density_map(cloud, bins=DENSITY_BINS):
    if cloud is None or len(cloud) < 10:
        return None, None, None
    x, y = cloud[:, 0], cloud[:, 1]
    pad = 0.1
    x_range = (x.min() - pad, x.max() + pad)
    y_range = (y.min() - pad, y.max() + pad)
    H, xe, ye = np.histogram2d(x, y, bins=bins, range=[x_range, y_range])
    return H.T, xe, ye


def forbidden_region_iou(density1, density2, threshold_pct=10):
    if density1 is None or density2 is None:
        return np.nan
    thresh1 = np.percentile(density1[density1 > 0], threshold_pct)
    thresh2 = np.percentile(density2[density2 > 0], threshold_pct)
    empty1 = density1 <= thresh1
    empty2 = density2 <= thresh2
    intersection = np.logical_and(empty1, empty2).sum()
    union        = np.logical_or(empty1, empty2).sum()
    return float(intersection / union) if union > 0 else np.nan

# ----------------------------------------
# PROCESS RECORDING
# ----------------------------------------

def process_recording(vhdr_path, task_name, sfreq_target=DOWNSAMPLE_HZ, verbose=True):
    try:
        t0 = time.time()
        data, sfreq, ch_names = read_brainvision(vhdr_path)
        if verbose:
            dur = data.shape[1] / sfreq
            print(f"      {task_name}: {dur:.0f}s, {data.shape[0]}ch", flush=True)
        data = avg_ref(data)
        result = {
            'task': task_name, 'sfreq': sfreq,
            'n_channels': data.shape[0],
            'persistence': {}, 'pers_stats': {},
            'density': {}, 'clouds': {},
        }
        for band_name, (low, high) in BANDS.items():
            filt = bandpass(data, sfreq, low, high)
            filt_ds, sfreq_ds = downsample(filt, sfreq, sfreq_target)
            center_freq  = (low + high) / 2
            tau_samples  = max(1, int(1.0 / (4 * center_freq) * sfreq_ds))
            cloud = build_phase_space(
                filt_ds, sfreq_ds, band_name,
                ch_names=ch_names, n_ch_select=4,
                dim=EMBEDDING_DIM, tau=tau_samples,
                max_points=MAX_POINTS,
            )
            dgm = compute_persistence(cloud, maxdim=1)
            density, xe, ye = compute_density_map(cloud)
            result['clouds'][band_name]      = cloud
            result['persistence'][band_name] = dgm
            result['pers_stats'][band_name]  = persistence_stats(dgm)
            result['density'][band_name]     = {'map': density, 'xe': xe, 'ye': ye}
        if verbose:
            print(f"      done in {time.time()-t0:.1f}s", flush=True)
        return result
    except Exception as e:
        if verbose:
            print(f"      ERROR {task_name}: {e}", flush=True)
        return None


def process_subject_session(root, subject_id, session_id, cache_dir=None, verbose=True):
    cache_key  = f"topo_sub{subject_id:02d}_ses{session_id}"
    cache_path = os.path.join(cache_dir, f"{cache_key}.pkl") if cache_dir else None
    if cache_path and os.path.exists(cache_path):
        if verbose:
            print(f"  [cache] sub-{subject_id:02d} ses-{session_id}", flush=True)
        with open(cache_path, 'rb') as f:
            return pickle.load(f)
    if verbose:
        print(f"  Processing sub-{subject_id:02d} ses-{session_id} ...", flush=True)
    task_files = find_subject_files(root, subject_id, session_id)
    if not task_files:
        if verbose:
            print(f"    No files found", flush=True)
        return None
    recordings = {}
    for task, vhdr in sorted(task_files.items()):
        rec = process_recording(vhdr, task, verbose=verbose)
        if rec is not None:
            recordings[task] = rec
    if not recordings:
        return None
    result = {'subject': subject_id, 'session': session_id, 'recordings': recordings}
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, 'wb') as f:
            pickle.dump(result, f)
    return result

# ----------------------------------------
# T1: TOPOLOGICAL FINGERPRINTING
# ----------------------------------------

def compute_t1_matrix(all_results, band='alpha', dim='H1'):
    entries = []
    for res in all_results:
        if res is None:
            continue
        sub = res['subject']
        ses = res['session']
        for task in ['EC', 'EO']:
            if task in res['recordings']:
                dgm = res['recordings'][task]['persistence'].get(band)
                if dgm is not None and len(dgm.get(dim, [])) > 0:
                    entries.append({
                        'sub': sub, 'ses': ses, 'task': task,
                        'dgm': dgm, 'label': f"s{sub:02d}_ses{ses}"
                    })
                    break
    n = len(entries)
    if n == 0:
        return np.array([]), [], []
    dist_matrix = np.zeros((n, n), dtype=float)
    labels = [(e['sub'], e['ses']) for e in entries]
    print(f"  Computing {n}x{n} wasserstein matrix ({dim}, {band})...", flush=True)
    pairs = list(itertools.combinations(range(n), 2))
    fn = partial(wrapper_wass, entries, dim)
    with Pool(N_THREADS) as pool:
        results = pool.map(fn, pairs)
    for k, (i, j) in enumerate(pairs):
        dist_matrix[i, j] = results[k]
        dist_matrix[j, i] = results[k]
    return dist_matrix, labels, entries


def compute_t1_statistics(dist_matrix, labels):
    n = len(labels)
    within, between = [], []
    for i in range(n):
        for j in range(i + 1, n):
            d = dist_matrix[i, j]
            if np.isnan(d):
                continue
            if labels[i][0] == labels[j][0]:
                within.append(d)
            else:
                between.append(d)
    within  = np.array(within)
    between = np.array(between)
    if len(within) < 2 or len(between) < 2:
        return {'error': 'insufficient data'}
    t_stat, p_val = stats.mannwhitneyu(within, between, alternative='less')
    effect = (between.mean() - within.mean()) / (between.std() + 1e-10)
    return {
        'within_mean':  float(within.mean()),
        'within_std':   float(within.std()),
        'between_mean': float(between.mean()),
        'between_std':  float(between.std()),
        'n_within':     len(within),
        'n_between':    len(between),
        'p_val':        float(p_val),
        'effect_size':  float(effect),
        'confirmed':    bool(p_val < 0.05 and within.mean() < between.mean()),
    }

# ----------------------------------------
# O3: FORBIDDEN REGIONS
# ----------------------------------------

def compute_o3_matrix(all_results, band='alpha', task='EC'):
    entries = []
    for res in all_results:
        if res is None:
            continue
        if task not in res['recordings']:
            continue
        density_data = res['recordings'][task]['density'].get(band, {})
        density_map  = density_data.get('map')
        if density_map is not None:
            entries.append({
                'sub': res['subject'], 'ses': res['session'],
                'density': density_map,
            })
    n = len(entries)
    iou_matrix = np.full((n, n), np.nan)
    labels = [(e['sub'], e['ses']) for e in entries]
    for i in range(n):
        for j in range(i, n):
            iou = forbidden_region_iou(entries[i]['density'], entries[j]['density'])
            iou_matrix[i, j] = iou
            iou_matrix[j, i] = iou
    return iou_matrix, labels


def persistence_fingerprint(dgm, n_bins=20, max_pers=3.0, top_n=100):
    H1 = dgm['H1']
    if len(H1) == 0:
        return np.zeros(n_bins * n_bins)
    pers  = H1[:, 1] - H1[:, 0]
    birth = H1[:, 0]
    idx   = np.argsort(pers)[-top_n:]
    pers_top  = np.clip(pers[idx],  0, max_pers)
    birth_top = np.clip(birth[idx], 0, max_pers)
    H, _, _ = np.histogram2d(birth_top, pers_top,
                              bins=n_bins,
                              range=[[0, max_pers], [0, max_pers]])
    v = H.flatten()
    return v / (v.sum() + 1e-10)


def cos_dist(v1, v2):
    num = np.dot(v1, v2)
    den = np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-10
    return 1.0 - num / den


def compute_o3_fingerprint_matrix(all_results, band='alpha', task='EC'):
    entries = []
    for res in all_results:
        if res is None:
            continue
        if task not in res['recordings']:
            continue
        dgm = res['recordings'][task]['persistence'].get(band)
        if dgm is not None and len(dgm.get('H1', [])) > 0:
            entries.append({
                'sub': res['subject'], 'ses': res['session'],
                'vec': persistence_fingerprint(dgm),
            })
    n = len(entries)
    dist_matrix = np.full((n, n), np.nan)
    labels = [(e['sub'], e['ses']) for e in entries]
    for i in range(n):
        for j in range(i, n):
            d = cos_dist(entries[i]['vec'], entries[j]['vec'])
            dist_matrix[i, j] = d
            dist_matrix[j, i] = d
    return dist_matrix, labels


def compute_o3_statistics(dist_matrix, labels, direction='less'):
    n = len(labels)
    within, between = [], []
    for i in range(n):
        for j in range(i + 1, n):
            v = dist_matrix[i, j]
            if np.isnan(v):
                continue
            if labels[i][0] == labels[j][0]:
                within.append(v)
            else:
                between.append(v)
    within  = np.array(within)
    between = np.array(between)
    if len(within) < 2 or len(between) < 2:
        return {'error': 'insufficient data'}
    _, p_val = stats.mannwhitneyu(within, between, alternative=direction)
    effect = (between.mean() - within.mean()) / (between.std() + 1e-10)
    return {
        'within_mean':  float(within.mean()),
        'within_std':   float(within.std()),
        'between_mean': float(between.mean()),
        'between_std':  float(between.std()),
        'n_within':     len(within),
        'n_between':    len(between),
        'p_val':        float(p_val),
        'effect_size':  float(effect),
        'confirmed':    bool(p_val < 0.05),
    }

# ----------------------------------------
# PLOTS
# ----------------------------------------

def plot_summary(t1_results, o3_results, out_path):
    bands = list(BANDS.keys())
    tasks = TASKS

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # T1
    ax = axes[0]
    x = np.arange(len(bands))
    w = [t1_results[b].get('within_mean', 0) for b in bands]
    b = [t1_results[b].get('between_mean', 0) for b in bands]
    p = [t1_results[b].get('p_val', 1.0) for b in bands]
    ax.bar(x - 0.2, w, 0.35, label='Within subject', color='#4CAF50', alpha=0.8)
    ax.bar(x + 0.2, b, 0.35, label='Between subjects', color='#F44336', alpha=0.8)
    for i, pval in enumerate(p):
        stars = '***' if pval < 0.001 else ('**' if pval < 0.01 else ('*' if pval < 0.05 else 'n.s.'))
        ymax = max(w[i], b[i]) * 1.08
        ax.text(i, ymax, stars, ha='center', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(bands)
    ax.set_ylabel('Wasserstein distance (H1)')
    ax.set_title('T1: Topological Fingerprinting', fontweight='bold')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    # O3
    ax2 = axes[1]
    task_list = list(o3_results.keys())
    x2 = np.arange(len(task_list))
    w2 = [o3_results[t].get('within_mean', 0) for t in task_list]
    b2 = [o3_results[t].get('between_mean', 0) for t in task_list]
    p2 = [o3_results[t].get('p_val', 1.0) for t in task_list]
    colors = ['#4CAF50' if pv < 0.05 else '#9E9E9E' for pv in p2]
    ax2.bar(x2 - 0.2, w2, 0.35, label='Within subject', color=colors, alpha=0.9)
    ax2.bar(x2 + 0.2, b2, 0.35, label='Between subjects', color='#F44336', alpha=0.4)
    for i, pval in enumerate(p2):
        stars = '***' if pval < 0.001 else ('**' if pval < 0.01 else ('*' if pval < 0.05 else 'n.s.'))
        ymax = max(w2[i], b2[i]) * 1.08
        ax2.text(i, ymax, stars, ha='center', fontsize=12, fontweight='bold')
    ax2.set_xticks(x2)
    ax2.set_xticklabels(task_list)
    ax2.set_ylabel('Cosine distance (persistence fingerprint)')
    ax2.set_title('O3: Forbidden Region Specificity (alpha)', fontweight='bold')
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)

    plt.suptitle('NSE Predictions T1 + O3 - ds004148', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out_path}")


def plot_distance_matrix(dist_matrix, labels, title, out_path):
    n = len(labels)
    subs = [l[0] for l in labels]
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    ax = axes[0]
    vmax = np.nanpercentile(dist_matrix, 95)
    im = ax.imshow(dist_matrix, cmap='viridis_r', vmin=0, vmax=vmax, aspect='auto')
    plt.colorbar(im, ax=ax)
    tick_labels = [f"s{l[0]:02d}_s{l[1]}" for l in labels]
    if n <= 30:
        ax.set_xticks(range(n))
        ax.set_xticklabels(tick_labels, rotation=90, fontsize=5)
        ax.set_yticks(range(n))
        ax.set_yticklabels(tick_labels, fontsize=5)
    i = 0
    while i < n:
        j = i
        while j < n and subs[j] == subs[i]:
            j += 1
        rect = plt.Rectangle((i-0.5, i-0.5), j-i, j-i,
                               fill=False, edgecolor='red', lw=1.5)
        ax.add_patch(rect)
        i = j
    ax.set_title(title)
    ax2 = axes[1]
    within, between = [], []
    for i in range(n):
        for j in range(i+1, n):
            d = dist_matrix[i, j]
            if np.isnan(d): continue
            if subs[i] == subs[j]: within.append(d)
            else: between.append(d)
    bp = ax2.boxplot([within, between],
                     labels=['Within\nsubject', 'Between\nsubjects'],
                     patch_artist=True)
    bp['boxes'][0].set_facecolor('#4CAF50')
    bp['boxes'][1].set_facecolor('#F44336')
    if len(within) > 1 and len(between) > 1:
        _, p = stats.mannwhitneyu(within, between, alternative='less')
        stars = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else 'n.s.'))
        y_top = max(max(within), max(between)) * 1.05
        ax2.plot([1, 2], [y_top, y_top], 'k-', lw=1.5)
        ax2.text(1.5, y_top*1.02, f'{stars}\np={p:.4f}',
                 ha='center', va='bottom', fontsize=10)
    ax2.set_title('Within vs Between subjects')
    ax2.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out_path}")

# ----------------------------------------
# REPORT
# ----------------------------------------

def print_report(t1_results, o3_results, n_recs):
    sep = "=" * 72
    print(f"\n{sep}")
    print(f"NSE TOPOLOGICAL ANALYSIS REPORT - ds004148")
    print(f"Recordings: {n_recs}")
    print(sep)
    print("\n--- T1: Topological Fingerprinting ---")
    print("Expected: within-subject Wasserstein < between-subjects")
    for band, s in t1_results.items():
        if 'error' in s:
            print(f"  {band}: {s['error']}")
            continue
        v = 'CONFIRMED' if s['confirmed'] else '-'
        print(f"  {band}: within={s['within_mean']:.4f}+-{s['within_std']:.4f}  "
              f"between={s['between_mean']:.4f}+-{s['between_std']:.4f}  "
              f"p={s['p_val']:.4f}  effect={s['effect_size']:.2f}  {v}")
    print("\n--- O3: Forbidden Region Specificity (alpha, persistence fingerprint) ---")
    print("Expected: within-subject cosine distance < between-subjects")
    for task, s in o3_results.items():
        if 'error' in s:
            print(f"  {task}: {s['error']}")
            continue
        v = 'CONFIRMED' if s['confirmed'] else '-'
        print(f"  {task}: within={s['within_mean']:.4f}+-{s['within_std']:.4f}  "
              f"between={s['between_mean']:.4f}+-{s['between_std']:.4f}  "
              f"p={s['p_val']:.4f}  {v}")
    print(f"\n{sep}")

# ----------------------------------------
# MAIN
# ----------------------------------------

def main():
    # todo: execution with config file
    class cfg:
        root     = './data'
        subjects = list(range(1, 3))   # could be all 60 subjects calculated
        sessions = [1, 2, 3]
        out      = './results'
        cache    = './results/cache'
        no_plots = False

    if not HAS_RIPSER:
        print("CRITICAL: ripser not found. Run: pip install ripser persim giotto-ph")
        return

    os.makedirs(cfg.out,   exist_ok=True)
    os.makedirs(cfg.cache, exist_ok=True)

    print(f"\nNSE Topological Analysis - T1 + O3")
    print(f"Root:     {cfg.root}")
    print(f"Subjects: {len(cfg.subjects)} ({cfg.subjects[0]}-{cfg.subjects[-1]})")
    print(f"Threads:  {N_THREADS}")
    print(f"Output:   {cfg.out}\n")

    # --- Process all recordings ---
    t0 = time.time()
    all_results = []
    for sub in cfg.subjects:
        for ses in cfg.sessions:
            res = process_subject_session(
                cfg.root, sub, ses,
                cache_dir=cfg.cache, verbose=True)
            if res is not None:
                all_results.append(res)

    print(f"\nProcessed: {len(all_results)} recordings in {time.time()-t0:.0f}s")

    if not all_results:
        print("ERROR: no results")
        return

    # --- T1: Wasserstein distance matrix ---
    print("\n--- T1: Computing Wasserstein distance matrices ---")
    t1_results = {}
    t1_matrices = {}
    for band in BANDS:
        t0 = time.time()
        dist_mat, labels, entries = compute_t1_matrix(all_results, band=band, dim='H1')
        if len(dist_mat) == 0:
            t1_results[band] = {'error': 'no data'}
            continue
        s = compute_t1_statistics(dist_mat, labels)
        t1_results[band]  = s
        t1_matrices[band] = {'matrix': dist_mat, 'labels': labels}
        v = 'CONFIRMED' if s.get('confirmed') else '-'
        print(f"  {band}: p={s.get('p_val', float('nan')):.4f}  "
              f"within={s.get('within_mean', float('nan')):.4f}  "
              f"between={s.get('between_mean', float('nan')):.4f}  "
              f"{v}  ({time.time()-t0:.0f}s)")

    # --- O3: Persistence fingerprint ---
    print("\n--- O3: Computing persistence fingerprints ---")
    o3_results = {}
    for task in TASKS:
        dist_mat, labels = compute_o3_fingerprint_matrix(
            all_results, band='alpha', task=task)
        if len(dist_mat) == 0:
            o3_results[task] = {'error': 'no data'}
            continue
        s = compute_o3_statistics(dist_mat, labels, direction='less')
        o3_results[task] = s
        v = 'CONFIRMED' if s.get('confirmed') else '-'
        print(f"  {task}: within={s.get('within_mean', float('nan')):.4f}  "
              f"between={s.get('between_mean', float('nan')):.4f}  "
              f"p={s.get('p_val', float('nan')):.4f}  {v}")

    # --- Report ---
    print_report(t1_results, o3_results, len(all_results))

    # ----------------------------------------
    # PERMUTATION TEST
    # ----------------------------------------
    print("\n--- Permutation tests (N=1000 permutations) ---")
    perm_results = {}
    for band in BANDS:
        if band not in t1_matrices:
            continue
        print(f"  {band}:")
        perm = permutation_test_t1(
            t1_matrices[band]['matrix'],
            t1_matrices[band]['labels'],
            n_permutations=1000,
        )
        perm_results[band] = perm
        v = 'CONFIRMED' if perm['confirmed'] else '-'
        print(f"    p_perm={perm['p_perm']:.4f}  "
              f"observed={perm['observed_stat']:.4f}  "
              f"null_mean={perm['null_mean']:.4f}  {v}")

    # ----------------------------------------
    # SUBJECT CLASSIFIER
    # ----------------------------------------
    print("\n--- Subject classifier (centroid, cross-session LOO) ---")
    clf_results = {}
    for band in BANDS:
        if band not in t1_matrices:
            continue
        print(f"  {band}:")
        clf = subject_classifier_crossval(
            t1_matrices[band]['matrix'],
            t1_matrices[band]['labels'],
            method='centroid',
        )
        clf_results[band] = clf
        if 'error' not in clf:
            v = 'CONFIRMED' if clf['confirmed'] else '-'
            print(f"    Mean acc={clf['mean_accuracy']:.3f}  "
                  f"Chance={clf['chance']:.3f}  "
                  f"Lift={clf['lift']:.1f}x  "
                  f"p_overall={clf['p_overall']:.4f}  {v}")

    # Summary classifier report
    print("\n--- Classifier Summary ---")
    sep = "-" * 70
    print(sep)
    print(f"{'Band':<10} {'Mean Acc':>10} {'Chance':>8} {'Lift':>8} {'p_overall':>12} {'Verdict'}")
    print(sep)
    for band in BANDS:
        if band in clf_results and 'error' not in clf_results[band]:
            r = clf_results[band]
            v = 'CONFIRMED' if r['confirmed'] else '-'
            print(f"{band:<10} {r['mean_accuracy']:>10.3f} {r['chance']:>8.3f} "
                  f"{r['lift']:>8.2f}x  {r['p_overall']:>10.4f}  {v}")
    print(sep)
    print(sep)

    # --- Save ---
    pkl_path = os.path.join(cfg.out, 'topology_results_n60.pkl')
    with open(pkl_path, 'wb') as f:
        pickle.dump({
            'all_results':  all_results,
            't1_results':   t1_results,
            't1_matrices':  t1_matrices,
            'o3_results':   o3_results,
            'perm_results': perm_results,
            'clf_results':  clf_results,
        }, f)
    print(f"\nSaved: {pkl_path}")

    # --- Plots ---
    if not cfg.no_plots:
        print("\n--- Generating plots ---")
        plot_summary(
            t1_results, o3_results,
            os.path.join(cfg.out, 'nse_summary_n60.png'))
        for band in BANDS:
            if band in t1_matrices:
                plot_distance_matrix(
                    t1_matrices[band]['matrix'],
                    t1_matrices[band]['labels'],
                    f'T1 Wasserstein Distance Matrix ({band})',
                    os.path.join(cfg.out, f't1_matrix_{band}_n60.png'))
            if band in perm_results:
                plot_permutation_test(
                    perm_results[band], band,
                    os.path.join(cfg.out, f'permutation_test_{band}_n60.png'))
            if band in clf_results and 'error' not in clf_results[band]:
                plot_classifier_results(
                    clf_results[band], band,
                    os.path.join(cfg.out, f'classifier_{band}_n60.png'))

    print(f"\nDone. Results: {cfg.out}")


# ----------------------------------------
# PERMUTATION TEST (subject-level)
# ----------------------------------------

def permutation_test_t1(dist_matrix, labels, n_permutations=1000, seed=42):
    """
    Permutation test for T1.

    Null hypothesis: subject labels are randomly exchangeable across recordings.

    Procedure:
      1. Compute observed statistic: mean(within) - mean(between)
      2. Randomly shuffle ALL subject labels across all recordings
         (each recording gets a random subject ID)
      3. Recompute statistic on shuffled labels
      4. p_perm = fraction of null statistics <= observed

    Note: individual-label shuffling (not block-shuffling) is the correct
    approach here. Block shuffling (swapping whole subjects) leaves the
    statistic invariant when all subjects have equal session counts,
    because it only relabels pairs, not redraws them.
    """
    rng = np.random.default_rng(seed)
    n = len(labels)
    subs = np.array([l[0] for l in labels])

    def stat(sub_labels):
        within, between = [], []
        for i in range(n):
            for j in range(i + 1, n):
                d = dist_matrix[i, j]
                if np.isnan(d):
                    continue
                if sub_labels[i] == sub_labels[j]:
                    within.append(d)
                else:
                    between.append(d)
        if not within or not between:
            return np.nan
        return float(np.mean(within) - np.mean(between))

    observed = stat(subs)
    print(f"    Observed statistic (within - between): {observed:.4f}")

    null_dist = []
    for _ in range(n_permutations):
        perm_labels = rng.permutation(subs)
        v = stat(perm_labels)
        if not np.isnan(v):
            null_dist.append(v)

    null_dist = np.array(null_dist)
    p_perm = float(np.mean(null_dist <= observed))

    print(f"    Null mean={np.mean(null_dist):.4f}  std={np.std(null_dist):.4f}  "
          f"p_perm={p_perm:.4f}  {'CONFIRMED' if p_perm < 0.05 else '-'}")

    return {
        'observed_stat':  float(observed),
        'null_mean':      float(np.mean(null_dist)),
        'null_std':       float(np.std(null_dist)),
        'null_dist':      null_dist.tolist(),
        'p_perm':         p_perm,
        'n_permutations': len(null_dist),
        'confirmed':      bool(p_perm < 0.05),
    }


# ----------------------------------------
# SUBJECT CLASSIFIER (1-NN on distance matrix)
# ----------------------------------------

def subject_classifier_lno(dist_matrix, labels, train_sessions=(1,), test_sessions=(2,),
                            method='centroid'):
    """
    Leave-sessions-out subject identification classifier.

    Methods:
      'centroid': for each test recording, find the subject whose
                  MEAN distance to all their training recordings is smallest.
                  More robust than 1-NN when multiple train sessions exist.
      '1nn':      strict nearest neighbour (single closest recording).
      'knn':      k-NN with majority vote (k = n_train_sessions).

    Returns accuracy, per-subject accuracy, binomial p-value.
    """
    labels_arr = np.array(labels)
    subs = labels_arr[:, 0]
    sess = labels_arr[:, 1]

    train_idx = np.where(np.isin(sess, train_sessions))[0]
    test_idx  = np.where(np.isin(sess, test_sessions))[0]

    if len(train_idx) == 0 or len(test_idx) == 0:
        return {'error': 'insufficient sessions'}

    unique_subs = np.unique(subs)
    # Group train indices by subject
    train_by_sub = {s: train_idx[subs[train_idx] == s] for s in unique_subs}

    correct = 0
    per_sub = {}
    predictions = []

    for ti in test_idx:
        true_sub = subs[ti]
        # Compute mean distance from test recording to each subject's train recordings
        best_sub, best_dist = None, np.inf
        for s, idxs in train_by_sub.items():
            if len(idxs) == 0:
                continue
            dists = dist_matrix[ti, idxs]
            dists = np.where(np.isnan(dists), 1e9, dists)
            if method == 'centroid':
                d = np.mean(dists)
            elif method == '1nn':
                d = np.min(dists)
            else:  # knn - mean of k nearest
                k = min(3, len(idxs))
                d = np.mean(np.sort(dists)[:k])
            if d < best_dist:
                best_dist = d
                best_sub  = s

        pred_sub = best_sub
        is_correct = (true_sub == pred_sub)
        predictions.append({'true': true_sub, 'pred': pred_sub, 'correct': is_correct})

        if true_sub not in per_sub:
            per_sub[true_sub] = {'correct': 0, 'total': 0}
        per_sub[true_sub]['total'] += 1
        if is_correct:
            correct += 1
            per_sub[true_sub]['correct'] += 1

    n_test    = len(test_idx)
    n_classes = len(unique_subs)
    accuracy  = correct / n_test
    chance    = 1.0 / n_classes

    from scipy.stats import binomtest
    binom  = binomtest(correct, n_test, chance, alternative='greater')
    p_binom = binom.pvalue

    per_sub_acc = {s: v['correct'] / v['total'] for s, v in per_sub.items()}

    return {
        'accuracy':    float(accuracy),
        'chance':      float(chance),
        'n_correct':   int(correct),
        'n_test':      int(n_test),
        'n_classes':   int(n_classes),
        'p_binom':     float(p_binom),
        'per_sub_acc': per_sub_acc,
        'confirmed':   bool(p_binom < 0.05 and accuracy > chance),
        'predictions': predictions,
    }


def subject_classifier_crossval(dist_matrix, labels, method='centroid'):
    """
    Full cross-validation: leave one session out, train on remaining.
    Reports accuracy per fold and mean across folds.
    """
    labels_arr = np.array(labels)
    unique_sess = np.unique(labels_arr[:, 1])
    fold_results = []

    for test_ses in unique_sess:
        train_sess = [s for s in unique_sess if s != test_ses]
        res = subject_classifier_lno(
            dist_matrix, labels,
            train_sessions=train_sess,
            test_sessions=[test_ses],
            method=method,
        )
        if 'error' not in res:
            fold_results.append({**res, 'test_ses': int(test_ses)})
            print(f"    ses{test_ses}: acc={res['accuracy']:.3f}  "
                  f"({res['n_correct']}/{res['n_test']})  "
                  f"p={res['p_binom']:.4f}  "
                  f"{'*' if res['p_binom'] < 0.05 else ''}")

    if not fold_results:
        return {'error': 'no folds'}

    mean_acc  = float(np.mean([r['accuracy'] for r in fold_results]))
    chance    = fold_results[0]['chance']
    n_classes = fold_results[0]['n_classes']

    # Overall: pool all test predictions
    total_correct = sum(r['n_correct'] for r in fold_results)
    total_test    = sum(r['n_test']    for r in fold_results)
    from scipy.stats import binomtest
    p_overall = float(binomtest(total_correct, total_test, chance, alternative='greater').pvalue)

    return {
        'mean_accuracy': mean_acc,
        'total_correct': total_correct,
        'total_test':    total_test,
        'p_overall':     p_overall,
        'chance':        chance,
        'n_classes':     n_classes,
        'lift':          mean_acc / chance,
        'folds':         fold_results,
        'confirmed':     bool(p_overall < 0.05 and mean_acc > chance),
    }


def plot_classifier_results(clf_results, band, out_path):
    """Visualize subject classification accuracy."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Per-fold accuracy
    ax = axes[0]
    folds = clf_results.get('folds', [])
    if folds:
        accs  = [f['accuracy'] for f in folds]
        names = [f"Train ses {','.join(str(s) for s in [1,2,3] if s != i+1)}\nTest ses {i+1}"
                 for i in range(len(folds))]
        bars = ax.bar(names, accs, color=['#2196F3', '#4CAF50', '#FF9800'], alpha=0.85)
        ax.axhline(folds[0]['chance'], color='red', ls='--', lw=2,
                   label=f"Chance ({folds[0]['chance']:.3f} = 1/{folds[0]['n_classes']})")
        for bar, acc in zip(bars, accs):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f'{acc:.3f}', ha='center', fontsize=11, fontweight='bold')
        ax.set_ylim(0, 1.0)
        ax.set_ylabel('Subject identification accuracy')
        ax.set_title(f'Cross-session Classification ({band})\nMean acc = {clf_results["mean_accuracy"]:.3f}',
                     fontweight='bold')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)

    # Per-subject accuracy (best fold)
    ax2 = axes[1]
    if folds:
        best_fold = max(folds, key=lambda f: f['accuracy'])
        per_sub = best_fold['per_sub_acc']
        subjects = sorted(per_sub.keys())
        accs_sub = [per_sub[s] for s in subjects]
        colors = ['#4CAF50' if a == 1.0 else ('#FFC107' if a > 0.5 else '#F44336')
                  for a in accs_sub]
        ax2.bar(range(len(subjects)), accs_sub, color=colors, alpha=0.85)
        ax2.axhline(best_fold['chance'], color='red', ls='--', lw=1.5,
                    label='Chance level')
        ax2.set_xticks(range(len(subjects)))
        ax2.set_xticklabels([f's{s:02d}' for s in subjects], rotation=90, fontsize=7)
        ax2.set_ylim(0, 1.1)
        ax2.set_ylabel('Accuracy (per subject)')
        ax2.set_title(f'Per-subject Accuracy\n(best fold, {band})', fontweight='bold')
        ax2.legend()
        ax2.grid(axis='y', alpha=0.3)

    plt.suptitle(f'NSE Subject Identification from Topological Fingerprint ({band})',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out_path}")


def plot_permutation_test(perm_result, band, out_path):
    """Visualize permutation test null distribution."""
    fig, ax = plt.subplots(figsize=(9, 5))

    null_dist = np.array(perm_result.get('null_dist', []))
    obs       = perm_result['observed_stat']
    p         = perm_result['p_perm']

    if len(null_dist) > 0:
        ax.hist(null_dist, bins=40, color='steelblue', alpha=0.6, density=True,
                label=f'Null distribution\n(N={len(null_dist)} permutations)')
    ax.axvline(obs, color='red', lw=2.5, ls='-',
               label=f'Observed: {obs:.4f}')
    ax.axvline(np.mean(null_dist) if len(null_dist) > 0 else 0,
               color='gray', lw=1, ls='--', alpha=0.7, label='Null mean')

    ax.set_xlabel('Statistic: mean(within) - mean(between)', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title(f'Subject-level Permutation Test -- T1 ({band})\n'
                 f'p_perm = {p:.4f}  ({"CONFIRMED" if p < 0.05 else "not confirmed"})',
                 fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out_path}")


if __name__ == '__main__':
    main()
