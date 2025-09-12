"""
EMG Signal Enhancement via Multi-Objective Bayesian Optimization (corrected)
- Robust: guards, no skopt dependency by default, optional heavy optimization.
- Usage: python emg_pipeline_fixed.py
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal, interpolate
from scipy.linalg import svd
import warnings
warnings.filterwarnings('ignore')

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern

# --- Utility functions -----------------------------------------------------

def safe_load_emg(path):
    """
    Load EMG column from a two-column text file with header "Time <tab> EMG..."
    Tries skip_header=1, usecols=1; falls back to single-column loading.
    """
    try:
        data = np.genfromtxt(path, delimiter=None, skip_header=1, usecols=1)
        if data.size == 0:
            data = np.genfromtxt(path, delimiter=None)
    except Exception:
        data = np.genfromtxt(path, delimiter=None)
    data = np.asarray(data, dtype=float).flatten()
    return data

# --- Processor class -------------------------------------------------------

class EMGProcessor:
    def __init__(self, fs=2000, run_optim=False):
        self.fs = fs
        self.best_params = None
        self.run_optim = bool(run_optim)

    # --- metrics ----------------------------------------------------------
    def compute_snr_windowed(self, signal_data, window_size=50):
        N = len(signal_data)
        n_windows = N // window_size
        if n_windows == 0:
            return -1e6
        snr_db = []
        for i in range(n_windows):
            w = signal_data[i*window_size:(i+1)*window_size]
            mu = np.mean(w); sigma = np.std(w)
            snr_lin = (mu**2)/(sigma**2 + 1e-12)
            snr_db.append(10 * np.log10(snr_lin + 1e-12))
        return float(np.mean(snr_db))

    def compute_fidelity(self, x, y, window_size=11, K=(0.01,0.03)):
        """
        SSIM-like local fidelity. Robust to small arrays.
        """
        x = np.asarray(x).flatten().astype(float)
        y = np.asarray(y).flatten().astype(float)
        if len(x) != len(y):
            n = min(len(x), len(y)); x=x[:n]; y=y[:n]
        if x.size == 0:
            return 0.0
        L = np.max(x) - np.min(x)
        if L == 0: L = 1.0
        C1 = (K[0] * L) ** 2; C2 = (K[1] * L) ** 2
        N = len(x); half = max(1, window_size//2)
        ssim_values = []
        for i in range(N):
            s = max(0, i-half); e = min(N, i+half+1)
            wx = x[s:e]; wy = y[s:e]
            if wx.size == 0:
                continue
            mu_x = wx.mean(); mu_y = wy.mean()
            sx = wx.var(); sy = wy.var()
            sxy = ((wx - mu_x)*(wy - mu_y)).mean()
            num = (2*mu_x*mu_y + C1)*(2*sxy + C2)
            den = (mu_x*mu_x + mu_y*mu_y + C1)*(sx + sy + C2)
            ssim_values.append(num/den if den != 0 else 0.0)
        if len(ssim_values) == 0:
            return 0.0
        return float(np.mean(ssim_values))

    # --- Hankel & SVD based reconstruction -------------------------------
    def create_hankel_matrix(self, signal_data, embedding_dim):
        x = np.asarray(signal_data)
        N = len(x)
        if N < embedding_dim:
            raise ValueError("Signal too short for embedding dimension")
        cols = N - embedding_dim + 1
        H = np.zeros((embedding_dim, cols))
        for i in range(embedding_dim):
            H[i, :] = x[i:i+cols]
        return H

    def hankel_reconstruction(self, signal_data, embedding_dim, rank):
        H = self.create_hankel_matrix(signal_data, embedding_dim)
        U, S, Vt = svd(H, full_matrices=False)
        r = max(1, min(rank, U.shape[1]))
        Hf = U[:, :r] @ np.diag(S[:r]) @ Vt[:r, :]
        N = len(signal_data)
        recon = np.zeros(N); counts = np.zeros(N)
        for i in range(embedding_dim):
            for j in range(Hf.shape[1]):
                k = i + j
                if k < N:
                    recon[k] += Hf[i, j]
                    counts[k] += 1
        counts[counts == 0] = 1
        return recon / counts

    # --- Simple Bayesian-like linear regression (ridge) for dynamics ----
    def bayesian_regression(self, H1, H2, sigma2, tau2):
        X = H1.T; Y = H2.T
        lam = float(sigma2) / (float(tau2) + 1e-12)
        reg = lam * np.eye(X.shape[1])
        try:
            A = np.linalg.solve(X.T @ X + reg, X.T @ Y)
            return A.T
        except Exception:
            A, *_ = np.linalg.lstsq(X.T @ X + reg, X.T @ Y, rcond=None)
            return A.T

    # --- core signal processing ------------------------------------------
    def process_noisy_signal(self, noisy_signal, params):
        x = np.asarray(noisy_signal).astype(float)
        N = len(x)
        embedding_dim = int(params.get('embedding_dim', 20))
        # clamp embedding dimension to reasonable values
        embedding_dim = max(2, min(embedding_dim, min(200, max(2, N//10))))
        rank = int(params.get('rank', 3)); rank = max(1, min(rank, embedding_dim))
        sigma2 = float(params.get('sigma2', 1e-3)); tau2 = float(params.get('tau2', 1.0))
        weight = float(params.get('weight', 0.5))
        # reconstruct
        recon = self.hankel_reconstruction(x, embedding_dim, rank)
        # small check for Hankel columns
        try:
            H = self.create_hankel_matrix(recon, embedding_dim)
            if H.shape[1] < 2:
                return recon
            H1 = H[:, :-1]; H2 = H[:, 1:]
            A = self.bayesian_regression(H1, H2, sigma2, tau2)
        except Exception:
            # fallback: no dynamics estimated
            pass
        pred = np.roll(recon, -1); pred[-1] = recon[-1]
        fused = weight * recon + (1 - weight) * pred
        return fused

    # --- smoothing (Makima-like via Akima interpolation of window medians)
    def makima_smooth(self, signal_data, window_size):
        x = np.asarray(signal_data, dtype=float)
        N = len(x)
        if window_size < 2 or N < 2*window_size:
            return x
        n_windows = max(2, N // window_size)
        medians = []; centers = []
        for i in range(n_windows):
            s = i * window_size; e = min((i+1)*window_size, N)
            medians.append(np.median(x[s:e]) if e > s else 0.0)
            centers.append((s + e) / 2.0)
        try:
            f = interpolate.Akima1DInterpolator(np.array(centers), np.array(medians), axis=0)
            sm = f(np.arange(N))
            return np.nan_to_num(sm, nan=x[0])
        except Exception:
            return x

    # --- lightweight smoothing optimizer (random-search) -----------------
    def optimize_smoothing(self, signal_data, n_calls=30):
        best_cost = np.inf; best_w = 25
        N = len(signal_data)
        for _ in range(n_calls):
            w = int(np.random.randint(25, min(500, max(26, N//10)) ))
            sm = self.makima_smooth(signal_data, w)
            fd1 = np.gradient(sm); fd2 = np.gradient(fd1)
            cost = np.sum(fd1**2) / (np.sum(fd2**2) + 1e-12)
            if cost < best_cost:
                best_cost = cost; best_w = w
        return self.makima_smooth(signal_data, best_w)

    # --- multi-objective optimization (optional heavy) ------------------
    def multi_objective_optimization(self, noisy_signal, n_init=4, n_iter=10):
        """
        This is the heavier optimization routine. It uses a short segment of the
        signal for optimization to reduce compute cost. If you set run_optim=True
        it will run — potentially for a long time (SVD + GP fit costs).
        """
        x = np.asarray(noisy_signal).astype(float)
        N = len(x)
        # use short segment for optimization
        optN = min(2000, N)
        opt = x[:optN]
        emb_min = 2; emb_max = max(8, min(150, optN // 8))
        rank_min = 1; rank_max = max(1, min(10, emb_max))
        bounds = {
            'embedding_dim': (emb_min, emb_max),
            'rank': (rank_min, rank_max),
            'sigma2': (1e-6, 1e-2),
            'tau2': (0.01, 50.0),
            'weight': (0.0, 1.0)
        }
        # initial random designs
        param_history = []
        for _ in range(max(2, n_init)):
            emb = int(np.random.randint(bounds['embedding_dim'][0], bounds['embedding_dim'][1] + 1))
            rk = int(np.random.randint(bounds['rank'][0], min(bounds['rank'][1], emb) + 1))
            param_history.append({
                'embedding_dim': emb,
                'rank': rk,
                'sigma2': float(np.random.uniform(bounds['sigma2'][0], bounds['sigma2'][1])),
                'tau2': float(np.random.uniform(bounds['tau2'][0], bounds['tau2'][1])),
                'weight': float(np.random.uniform(0.0, 1.0))
            })
        snr_history = []; fid_history = []
        for params in param_history:
            try:
                proc = self.process_noisy_signal(opt, params)
                snr = self.compute_snr_windowed(proc)
                fid = self.compute_fidelity(proc, opt)
            except Exception:
                snr = -1e6; fid = 0.0
            snr_history.append(float(snr)); fid_history.append(float(fid))
        # iterations (surrogate-guided random search)
        for it in range(max(1, n_iter)):
            X = np.array([[p['embedding_dim'], p['rank'], p['sigma2'], p['tau2'], p['weight']] for p in param_history], dtype=float)
            y_snr = np.array(snr_history, dtype=float); y_fid = np.array(fid_history, dtype=float)
            y_snr[~np.isfinite(y_snr)] = -1e6; y_fid[~np.isfinite(y_fid)] = 0.0
            use_gp = False
            try:
                gp_snr = GaussianProcessRegressor(kernel=Matern(), random_state=42, normalize_y=True)
                gp_fid = GaussianProcessRegressor(kernel=Matern(), random_state=42, normalize_y=True)
                gp_snr.fit(X, y_snr); gp_fid.fit(X, y_fid)
                use_gp = True
            except Exception:
                use_gp = False
            # generate candidates
            n_candidates = 80
            best_score = -np.inf; best_candidate = None
            for _ in range(n_candidates):
                candidate = {
                    'embedding_dim': int(np.random.randint(bounds['embedding_dim'][0], bounds['embedding_dim'][1] + 1)),
                    'rank': int(np.random.randint(bounds['rank'][0], min(bounds['rank'][1], emb_max) + 1)),
                    'sigma2': float(np.random.uniform(bounds['sigma2'][0], bounds['sigma2'][1])),
                    'tau2': float(np.random.uniform(bounds['tau2'][0], bounds['tau2'][1])),
                    'weight': float(np.random.uniform(0.0, 1.0))
                }
                if use_gp:
                    try:
                        Xc = np.array([[candidate['embedding_dim'], candidate['rank'], candidate['sigma2'], candidate['tau2'], candidate['weight']]], dtype=float)
                        mu_snr, std_snr = gp_snr.predict(Xc, return_std=True)
                        mu_fid, std_fid = gp_fid.predict(Xc, return_std=True)
                        score = (mu_snr[0] / 50.0 + mu_fid[0]) + 0.5 * (std_snr[0] / 50.0 + std_fid[0])
                    except Exception:
                        score = np.random.rand()
                else:
                    score = np.random.rand()
                if score > best_score:
                    best_score = score; best_candidate = candidate
            # evaluate
            try:
                proc = self.process_noisy_signal(opt, best_candidate)
                snr = self.compute_snr_windowed(proc); fid = self.compute_fidelity(proc, opt)
            except Exception:
                snr = -1e6; fid = 0.0
            param_history.append(best_candidate); snr_history.append(float(snr)); fid_history.append(float(fid))
        # select best
        def safe_norm(arr):
            a = np.array(arr, dtype=float); a[~np.isfinite(a)] = np.nan
            if np.all(np.isnan(a)):
                return np.zeros_like(a)
            a = np.nan_to_num(a, nan=np.nanmin(a[np.isfinite(a)]))
            denom = (np.nanmax(a) - np.nanmin(a))
            if denom == 0:
                return np.zeros_like(a)
            return (a - np.nanmin(a)) / (denom + 1e-12)
        snr_n = safe_norm(snr_history); fid_n = safe_norm(fid_history)
        combined = snr_n + fid_n
        best_idx = int(np.nanargmax(combined))
        self.best_params = param_history[best_idx]
        return self.best_params

    # --- high-level pipelines ----------------------------------------------
    def process_experimental(self, raw_signal):
        rectified = np.abs(raw_signal)
        # If user requested heavy optimization and environment allows it, run it
        if self.run_optim:
            best_params = self.multi_objective_optimization(rectified, n_init=4, n_iter=8)
        else:
            # simple default params (safe, quick)
            best_params = {'embedding_dim': 20, 'rank': 3, 'sigma2': 1e-3, 'tau2': 1.0, 'weight': 0.5}
        self.best_params = best_params
        processed = self.process_noisy_signal(rectified, best_params)
        smoothed = self.optimize_smoothing(processed, n_calls=20)
        return smoothed

    def process_standard(self, raw_signal):
        raw = np.asarray(raw_signal, dtype=float)
        nyq = self.fs / 2.0
        low_cut = max(1e-6, 20.0 / nyq); high_cut = min(0.9999, 450.0 / nyq)
        try:
            b, a = signal.butter(4, [low_cut, high_cut], btype='band')
            filtered = signal.filtfilt(b, a, raw)
        except Exception:
            filtered = raw
        rectified = np.abs(filtered)
        window_size = max(1, int(0.1 * self.fs))
        envelope = np.convolve(rectified, np.ones(window_size)/window_size, mode='same')
        return envelope

# --- CLI-style process function -------------------------------------------

def process_emg_files(file_names, fs=2000, visualize=False, run_optim=False):
    proc = EMGProcessor(fs=fs, run_optim=run_optim)
    results = {}
    for fn in file_names:
        print("\n" + "="*60)
        print("Processing:", fn)
        data = safe_load_emg(fn)
        print(f"  Loaded {len(data)} samples.")
        # If you want to prevent very long processing in restricted environments:
        # optionally work on a subset for optimization; the code above already does that internally.
        exp = proc.process_experimental(data)
        ctrl = proc.process_standard(data)
        exp_snr = proc.compute_snr_windowed(exp)
        exp_fid = proc.compute_fidelity(exp, np.abs(data))
        ctrl_snr = proc.compute_snr_windowed(ctrl)
        ctrl_fid = proc.compute_fidelity(ctrl, np.abs(data))
        sgm_exp = 10**(exp_snr/10.0) * exp_fid
        sgm_ctrl = 10**(ctrl_snr/10.0) * ctrl_fid
        results[fn] = {
            'experimental': exp,
            'control': ctrl,
            'exp_snr': exp_snr,
            'exp_fidelity': exp_fid,
            'control_snr': ctrl_snr,
            'control_fidelity': ctrl_fid,
            'sgm_exp': sgm_exp,
            'sgm_control': sgm_ctrl,
            'best_params': proc.best_params
        }
        print(f"  Experimental - SNR: {exp_snr:.2f} dB, Fidelity: {exp_fid:.4f}, SGM: {sgm_exp:.6e}")
        print(f"  Control      - SNR: {ctrl_snr:.2f} dB, Fidelity: {ctrl_fid:.4f}, SGM: {sgm_ctrl:.6e}")
    return results

# --- example usage --------------------------------------------------------
if __name__ == "__main__":
    file_names = [
        'selected_EMG2.txt',
        'selected_EMG4.txt',
        'selected_EMG9.txt'
    ]
    # If running in this repo's directory where files exist, they will be loaded
    # To enable heavy optimization set run_optim=True (may be very slow)
    results = process_emg_files(file_names, fs=2000, visualize=False, run_optim=False)
    print("\nDone.")
