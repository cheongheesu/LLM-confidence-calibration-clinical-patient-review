"""
QA-Calibration (ICLR 2025, Manggala et al.) 재현 파이프라인
============================================================

"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


# ════════════════════════════════════════════════════════════════════════════
# 설정
# ════════════════════════════════════════════════════════════════════════════
@dataclass
class Config:
    # 컬럼명 (D = {(q, a, h, y)})
    question_col: str = "question"
    answer_col: str = "answer"
    conf_col: str = "confidence"      
    label_col: str = "y"            

    # STEP 1 임베딩 (βemb)
    embed_model: str = "distilbert-base-uncased"
    max_len: int = 512
    batch_size: int = 32
    embed_cache_path: Optional[str] = None

    # STEP 4 하이퍼파라미터 
    alpha: float = 0.05
    target_eps_list: Tuple[float, ...] = (0.10, 0.12, 0.15)
    nu_grid: Tuple[float, ...] = (0.0, 0.01, 0.02, 0.03, 0.04, 0.05)
    min_bins: int = 3                 # 파티션당 최소 bin 수
    max_bins: int = 10                # 파티션당 최대 bin 수
    depth_candidates: Tuple[int, ...] = (2, 3, 4)

    # UMD
    delta: float = 1e-10             

    # STEP 5 scaler 선택 (비용 분리)
    tune_scaler: str = "pooled"       
    final_scaler: str = "pymc"        

    # CE(h;β) 분기
    none_ce_mode: str = "binned"      
    ce_n_bins: int = 10               

    # 실행
    n_seeds: int = 8
    auac_n_grid: int = 1001

    # pymc 설정 (HS-QAB)
    pymc_draws: int = 500
    pymc_tune: int = 500
    pymc_chains: int = 2
    pymc_target_accept: float = 0.9


# ════════════════════════════════════════════════════════════════════════════
# STEP 1 — (q,a) 임베딩 (βemb, DistilBERT [CLS] 768d)  
# ════════════════════════════════════════════════════════════════════════════
def build_qa_texts(df: pd.DataFrame, cfg: Config) -> List[str]:
    q = df[cfg.question_col].astype(str).values
    a = df[cfg.answer_col].astype(str).values
    return [f"{qi} [SEP] {ai}" for qi, ai in zip(q, a)]


def get_embeddings(texts: List[str], cfg: Config) -> np.ndarray:
    import os
    if cfg.embed_cache_path and os.path.exists(cfg.embed_cache_path):
        emb = np.load(cfg.embed_cache_path)
        if len(emb) == len(texts):
            print(f"[embed] 캐시 로드 shape={emb.shape}")
            return emb
        print(f"[embed] 캐시 길이 불일치 → 재생성")

    import torch
    from transformers import AutoModel, AutoTokenizer
    from tqdm import tqdm

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(cfg.embed_model)
    model = AutoModel.from_pretrained(cfg.embed_model).to(device).eval()

    out = []
    for i in tqdm(range(0, len(texts), cfg.batch_size), desc="embed"):
        batch = texts[i:i + cfg.batch_size]
        enc = tok(batch, max_length=cfg.max_len, padding=True,
                  truncation=True, return_tensors="pt").to(device)
        with torch.no_grad():
            o = model(**enc)
        out.append(o.last_hidden_state[:, 0, :].cpu().numpy())  # [CLS]
    emb = np.vstack(out)
    if cfg.embed_cache_path:
        np.save(cfg.embed_cache_path, emb)
    return emb


# ════════════════════════════════════════════════════════════════════════════
# STEP 2 — 4분할 20:60:10:10   
# ════════════════════════════════════════════════════════════════════════════
def split_20_60_10_10(n: int, seed: int) -> Tuple[np.ndarray, ...]:
    idx = np.arange(n)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    n1 = int(round(n * 0.20))
    n2 = int(round(n * 0.60))
    n3 = int(round(n * 0.10))
    i_tree = idx[:n1]
    i_calib = idx[n1:n1 + n2]
    i_val = idx[n1 + n2:n1 + n2 + n3]
    i_test = idx[n1 + n2 + n3:]
    return i_tree, i_calib, i_val, i_test


# ════════════════════════════════════════════════════════════════════════════
# STEP 3 — kd-tree β (βbin)   
# ════════════════════════════════════════════════════════════════════════════
@dataclass
class _KDNode:
    is_leaf: bool
    leaf_id: Optional[int] = None
    dim: Optional[int] = None
    pivot: Optional[float] = None
    left: Optional["_KDNode"] = None
    right: Optional["_KDNode"] = None


class KDTreePartitioner:
    def __init__(self, max_depth: int):
        self.max_depth = max_depth
        self.root: Optional[_KDNode] = None
        self.M: Optional[int] = None

    def fit(self, X: np.ndarray) -> "KDTreePartitioner":
        X = np.asarray(X, dtype=float)
        self.M = X.shape[1]
        self._leaf_count = 0
        self.root = self._build(X, depth=0)
        return self

    def _build(self, X: np.ndarray, depth: int) -> _KDNode:
        if depth >= self.max_depth or len(X) <= 1:
            lid = self._leaf_count
            self._leaf_count += 1
            return _KDNode(True, leaf_id=lid)
        dim = depth % self.M                       
        pivot = float(np.median(X[:, dim]))
        lm = X[:, dim] <= pivot
        rm = ~lm
        if lm.sum() == 0 or rm.sum() == 0:      
            lid = self._leaf_count
            self._leaf_count += 1
            return _KDNode(True, leaf_id=lid)
        return _KDNode(False, dim=dim, pivot=pivot,
                       left=self._build(X[lm], depth + 1),
                       right=self._build(X[rm], depth + 1))

    def _assign_one(self, x: np.ndarray) -> int:
        node = self.root
        while not node.is_leaf:
            node = node.left if x[node.dim] <= node.pivot else node.right
        return node.leaf_id

    def assign(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return np.array([self._assign_one(x) for x in X], dtype=int)


# ════════════════════════════════════════════════════════════════════════════
# STEP 4 — 하이퍼파라미터
# ════════════════════════════════════════════════════════════════════════════
def epsilon_bound(N: int, b: int, nu: float = 0.0, alpha: float = 0.05) -> float:
    if b < 2:
        return math.inf
    return math.sqrt(math.log(2.0 * N / (b * alpha)) / (2.0 * (b - 1))) + nu


def smallest_b_for_eps(N: int, target_eps: float, nu: float,
                       alpha: float) -> Optional[int]:
    lo, hi, best = 2, max(2, N // 2), None
    while lo <= hi:
        mid = (lo + hi) // 2
        if epsilon_bound(N, mid, nu, alpha) <= target_eps:
            best, hi = mid, mid - 1
        else:
            lo = mid + 1
    return best


def build_b_candidates(N: int, cfg: Config) -> List[int]:
    cands = set()
    for te in cfg.target_eps_list:
        for nu in cfg.nu_grid:
            b = smallest_b_for_eps(N, te, nu, cfg.alpha)
            if b is not None:
                cands.add(b)
    return sorted(cands)


def bins_per_partition_ok(part: np.ndarray, b: int, cfg: Config) -> bool:
    counts = pd.Series(part).value_counts().values
    if len(counts) == 0:
        return False
    bpp = counts // b
    return bool(np.all((bpp >= cfg.min_bins) & (bpp <= cfg.max_bins)))


# ════════════════════════════════════════════════════════════════════════════
# STEP 5a — UMD (Algorithm 4) 
# ════════════════════════════════════════════════════════════════════════════
class UMD:
    def __init__(self, upper_edges: np.ndarray, pi_hat: np.ndarray):
        self.upper = upper_edges
        self.pi = pi_hat
        self.B = len(pi_hat)

    @classmethod
    def fit(cls, h: np.ndarray, t: np.ndarray, B: int,
            delta: float = 1e-10) -> "UMD":
        h = np.asarray(h, dtype=float)
        t = np.asarray(t, dtype=float)
        n = len(h)
        B = int(max(1, min(B, n)))
        order = np.argsort(h, kind="stable")
        h_s, t_s = h[order], t[order]

        delta_step = (n + 1) / B
        A = [0] + [int(math.ceil(i * delta_step)) for i in range(1, B)] + [n + 1]

        # h_ext[k] = h_(k):  h_(0)=0, h_(1..n)=h_s, h_(n+1)=1
        h_ext = np.concatenate([[0.0], h_s, [1.0]])

        pi = np.empty(B)
        upper = np.empty(B)
        global_mean = float(t_s.mean())
        for i in range(B):
            l, u = A[i], A[i + 1]
            interior = t_s[l:u - 1]           
            pi[i] = interior.mean() if len(interior) > 0 else global_mean
            upper[i] = h_ext[u]               
        return cls(upper, pi)

    def predict(self, h: np.ndarray) -> np.ndarray:
        h = np.asarray(h, dtype=float)
        idx = np.searchsorted(self.upper, h, side="left")
        idx = np.clip(idx, 0, self.B - 1)
        return self.pi[idx]


def _umd_n_bins(n: int, b: int) -> int:
    return max(1, n // b)


# ════════════════════════════════════════════════════════════════════════════
# STEP 5b — scaler 
# ════════════════════════════════════════════════════════════════════════════
class PooledScaler:
    def fit(self, h, y, part=None):
        self.lr = LogisticRegression(max_iter=1000)
        self.lr.fit(np.asarray(h, float).reshape(-1, 1), np.asarray(y, int))
        return self

    def predict(self, h, part=None):
        return self.lr.predict_proba(np.asarray(h, float).reshape(-1, 1))[:, 1]


class HierarchicalScalerPyMC:
    def __init__(self, cfg: Config, seed: int = 42):
        self.cfg, self.seed = cfg, seed
        self.mode = None

    def fit(self, h, y, part):
        import pymc as pm
        h = np.asarray(h, float)
        y = np.asarray(y, int)
        part = np.asarray(part)

        cat = pd.Categorical(part)
        s = cat.codes
        self.levels = list(cat.categories)
        S = len(self.levels)


        if S <= 1 or len(h) < 20:
            self.mode = "pooled"
            self.fallback = PooledScaler().fit(h, y)
            return self

        with pm.Model():
            B0 = pm.Normal("B0", 0.0, 2.5)
            B1 = pm.Normal("B1", 0.0, 2.5)
            sig_u = pm.HalfNormal("sig_u", 1.0)
            sig_v = pm.HalfNormal("sig_v", 1.0)
            z_u = pm.Normal("z_u", 0.0, 1.0, shape=S)
            z_v = pm.Normal("z_v", 0.0, 1.0, shape=S)
            u = pm.Deterministic("u", sig_u * z_u)
            v = pm.Deterministic("v", sig_v * z_v)
            pm.Bernoulli("obs", logit_p=B0 + u[s] + (B1 + v[s]) * h, observed=y)
            tr = pm.sample(draws=self.cfg.pymc_draws, tune=self.cfg.pymc_tune,
                           chains=self.cfg.pymc_chains, cores=self.cfg.pymc_chains,
                           target_accept=self.cfg.pymc_target_accept,
                           random_seed=self.seed, progressbar=False)

        self.mode = "hier"
        self.B0 = float(tr.posterior["B0"].mean())
        self.B1 = float(tr.posterior["B1"].mean())
        self.u = tr.posterior["u"].mean(dim=("chain", "draw")).values
        self.v = tr.posterior["v"].mean(dim=("chain", "draw")).values
        self.idx = {p: i for i, p in enumerate(self.levels)}
        self.fallback = PooledScaler().fit(h, y)
        return self

    def predict(self, h, part):
        h = np.asarray(h, float)
        part = np.asarray(part)
        if self.mode == "pooled":
            return self.fallback.predict(h)
        out = np.empty(len(h))
        for i, (hi, p) in enumerate(zip(h, part)):
            if p in self.idx:                
                j = self.idx[p]
                eta = self.B0 + self.u[j] + (self.B1 + self.v[j]) * hi
            else:                        
                eta = self.B0 + self.B1 * hi
            out[i] = 1.0 / (1.0 + math.exp(-eta))
        return out


def make_scaler(kind: str, cfg: Config, seed: int):
    if kind == "pooled":
        return PooledScaler()
    if kind == "pymc":
        return HierarchicalScalerPyMC(cfg, seed=seed)
    raise ValueError(f"unknown scaler kind: {kind}")


# ════════════════════════════════════════════════════════════════════════════
# STEP 5c — QAB & scaling QA binning  & 베이스라인
# ════════════════════════════════════════════════════════════════════════════
ROOT = -1  # bounded-space 밖 점용 fallback 키


def fit_qab(h: np.ndarray, t: np.ndarray, part: np.ndarray,
            b: int, cfg: Config) -> Dict[int, UMD]:
    h, t, part = map(lambda z: np.asarray(z), (h, t, part))
    G: Dict[int, UMD] = {}
    G[ROOT] = UMD.fit(h, t, B=_umd_n_bins(len(h), b), delta=cfg.delta)
    for s in np.unique(part):
        m = part == s
        ns = int(m.sum())
        G[int(s)] = UMD.fit(h[m], t[m], B=_umd_n_bins(ns, b), delta=cfg.delta)
    return G


def predict_qab(G: Dict[int, UMD], h: np.ndarray, part: np.ndarray) -> np.ndarray:
    h, part = np.asarray(h, float), np.asarray(part)
    out = np.empty(len(h))
    for i, (hi, p) in enumerate(zip(h, part)):
        g = G.get(int(p), G[ROOT])
        out[i] = g.predict(np.array([hi]))[0]
    return out


def fit_scaling_qab(h, y, part, b, cfg, kind, seed):
    h, y, part = np.asarray(h, float), np.asarray(y, int), np.asarray(part)
    n = len(h)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    half = n // 2
    d1, d2 = perm[:half], perm[half:]

    scaler = make_scaler(kind, cfg, seed).fit(h[d1], y[d1], part[d1])  
    y_tilde = scaler.predict(h[d2], part[d2])                          
    G = fit_qab(h[d2], y_tilde, part[d2], b, cfg)                    
    return G


# ── 베이스라인 ──────────────────────────────────────────────────────────────
def baseline_none(h_test):
    return np.asarray(h_test, float).copy()


def fit_umd_baseline(h, y, b, cfg):                       # B
    return UMD.fit(np.asarray(h, float), np.asarray(y, float),
                   B=_umd_n_bins(len(h), b), delta=cfg.delta)


def fit_platt(h, y):                                      # S
    return PooledScaler().fit(h, y)


def fit_scaling_binning(h, y, b, cfg, seed):              # S-B
    h, y = np.asarray(h, float), np.asarray(y, int)
    n = len(h)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    half = n // 2
    d1, d2 = perm[:half], perm[half:]
    platt = PooledScaler().fit(h[d1], y[d1])
    proxy = platt.predict(h[d2])
    return UMD.fit(h[d2], proxy, B=_umd_n_bins(len(d2), b), delta=cfg.delta)


# ════════════════════════════════════════════════════════════════════════════
# STEP 6 — AUAC  
# ════════════════════════════════════════════════════════════════════════════
def auac(h: np.ndarray, y: np.ndarray, n_grid: int = 1001) -> float:
    h, y = np.asarray(h, float), np.asarray(y, float)
    taus = np.linspace(0.0, 1.0, n_grid)
    xs, ys = [], []
    for tau in taus:
        m = h > tau
        if m.sum() == 0:
            continue
        xs.append(tau)
        ys.append(y[m].mean())
    if len(xs) < 2:
        return float("nan")
    return float(np.trapezoid(np.asarray(ys), np.asarray(xs)))


# ════════════════════════════════════════════════════════════════════════════
# STEP 8 — CE(h;β)   
# ════════════════════════════════════════════════════════════════════════════
def qace_discrete(h: np.ndarray, y: np.ndarray, part: np.ndarray) -> float:
    h, y, part = np.asarray(h, float), np.asarray(y, float), np.asarray(part)
    N = len(h)
    total = 0.0
    for s in np.unique(part):
        m = part == s
        hs, ys, ns = h[m], y[m], int(m.sum())
        ce = 0.0
        for p in np.unique(hs):
            pm = hs == p
            ce += (pm.sum() / ns) * abs(ys[pm].mean() - p)
        total += (ns / N) * ce
    return total


def qace_binned(h: np.ndarray, y: np.ndarray, part: np.ndarray,
                n_bins: int = 10) -> float:
    h, y, part = np.asarray(h, float), np.asarray(y, float), np.asarray(part)
    N = len(h)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    edges[-1] = 1.0 + 1e-9
    total = 0.0
    for s in np.unique(part):
        m = part == s
        hs, ys, ns = h[m], y[m], int(m.sum())
        ce = 0.0
        for i in range(n_bins):
            bm = (hs >= edges[i]) & (hs < edges[i + 1])
            if bm.sum() == 0:
                continue
            ce += (bm.sum() / ns) * abs(hs[bm].mean() - ys[bm].mean())
        total += (ns / N) * ce
    return total


# ════════════════════════════════════════════════════════════════════════════
# STEP 7 — (d*, b*) 선택  
# ════════════════════════════════════════════════════════════════════════════
def run_one_seed(df: pd.DataFrame, E: np.ndarray, seed: int, cfg: Config) -> dict:
    h_all = df[cfg.conf_col].astype(float).clip(0, 1).values
    y_all = df[cfg.label_col].astype(int).values
    n = len(df)

    i_tree, i_cal, i_val, i_te = split_20_60_10_10(n, seed)
    E_tree, E_cal, E_val, E_te = E[i_tree], E[i_cal], E[i_val], E[i_te]
    h_cal, y_cal = h_all[i_cal], y_all[i_cal]
    h_val, y_val = h_all[i_val], y_all[i_val]
    h_te, y_te = h_all[i_te], y_all[i_te]

    N_cal = len(i_cal)
    b_cands = build_b_candidates(N_cal, cfg)

    best = None
    for d in cfg.depth_candidates:
        tree = KDTreePartitioner(max_depth=d).fit(E_tree)
        p_cal = tree.assign(E_cal)
        p_val = tree.assign(E_val)
        for b in b_cands:
            if not bins_per_partition_ok(p_cal, b, cfg):
                continue
            try:
                G = fit_scaling_qab(h_cal, y_cal, p_cal, b, cfg,
                                    kind=cfg.tune_scaler, seed=seed)
                pred = predict_qab(G, h_val, p_val)
                a = auac(pred, y_val, cfg.auac_n_grid)
            except Exception:
                continue
            if best is None or (a == a and a > best["auac"]):  # a==a: NaN 제외
                best = {"d": d, "b": b, "auac": a}

    if best is None:
        return None

    d_star, b_star = best["d"], best["b"]

    # ── 최종 학습 (선택된 d*, b*) ──
    tree = KDTreePartitioner(max_depth=d_star).fit(E_tree)
    p_cal = tree.assign(E_cal)
    p_te = tree.assign(E_te)

    preds = {}
    preds["None"] = (baseline_none(h_te), False)
    preds["B"] = (fit_umd_baseline(h_cal, y_cal, b_star, cfg).predict(h_te), True)
    preds["S"] = (fit_platt(h_cal, y_cal).predict(h_te), False)
    preds["S-B"] = (fit_scaling_binning(h_cal, y_cal, b_star, cfg, seed).predict(h_te), True)
    preds["QAB"] = (predict_qab(fit_qab(h_cal, y_cal, p_cal, b_star, cfg), h_te, p_te), True)
    preds["S-QAB"] = (predict_qab(
        fit_scaling_qab(h_cal, y_cal, p_cal, b_star, cfg, "pooled", seed), h_te, p_te), True)
    preds["HS-QAB"] = (predict_qab(
        fit_scaling_qab(h_cal, y_cal, p_cal, b_star, cfg, cfg.final_scaler, seed),
        h_te, p_te), True)

    row = {"seed": seed, "best_d": d_star, "best_b": b_star}
    for name, (pred, discrete) in preds.items():
        if discrete:
            ce = qace_discrete(pred, y_te, p_te)
        else:
            ce = (qace_binned(pred, y_te, p_te, cfg.ce_n_bins)
                  if cfg.none_ce_mode == "binned" else qace_discrete(pred, y_te, p_te))
        row[f"{name}_CE"] = ce
        row[f"{name}_AUAC"] = auac(pred, y_te, cfg.auac_n_grid)
    return row


# ════════════════════════════════════════════════════════════════════════════
# STEP 9 — 8 seed 집계
# ════════════════════════════════════════════════════════════════════════════
METHODS = ["None", "B", "S", "S-B", "QAB", "S-QAB", "HS-QAB"]


def run_experiment(df: pd.DataFrame, cfg: Config = Config(),
                   embeddings: Optional[np.ndarray] = None) -> dict:
    df = df.reset_index(drop=True)
    if embeddings is None:
        E = get_embeddings(build_qa_texts(df, cfg), cfg)
    else:
        E = np.asarray(embeddings, float)
        assert len(E) == len(df), "임베딩과 df 길이 불일치"

    rows = []
    for seed in range(cfg.n_seeds):
        print(f"\n=== seed {seed} ===")
        r = run_one_seed(df, E, seed, cfg)
        if r is not None:
            rows.append(r)
            print(f"  d*={r['best_d']} b*={r['best_b']} | "
                  f"HS-QAB CE={r['HS-QAB_CE']:.3f} AUAC={r['HS-QAB_AUAC']:.3f}")
        else:
            print("  유효 (d,b) 후보 없음 → skip")

    raw = pd.DataFrame(rows)
    if raw.empty:
        print("\n[경고] 모든 seed에서 유효한 (d,b) 후보가 없었습니다.\n"
              "  → depth_candidates를 더 얕게 하거나, target_eps_list를 키워 b를\n"
              "    작게 만들거나, min_bins/max_bins 제약을 점검하세요.")
        return {"summary": pd.DataFrame(), "raw": raw}
    summary = []
    for m in METHODS:
        ce = raw[f"{m}_CE"].dropna()
        au = raw[f"{m}_AUAC"].dropna()
        summary.append({
            "Method": m,
            "CE(h;β)": f"{ce.mean():.3f} ± {ce.std():.3f}",
            "AUAC": f"{au.mean():.3f} ± {au.std():.3f}",
        })
    summary = pd.DataFrame(summary).set_index("Method")
    print("\n" + "=" * 50)
    print(summary.to_string())
    print("※ CE(h;β) 낮을수록 좋음 | AUAC 높을수록 좋음")
    return {"summary": summary, "raw": raw}


# ════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    pass
