"""
Modes (--modes):
  pop                  most popular training items
  full                 TrustRec-HMM
  nopref               no preference model 
  static_classes       same classes without transitions
  shuffled             preference HMM on the user's intervals in random order
  latest_group         group of the user's latest item instead of the HMM
  hmmcf                preference HMM alone (HMM-CF), all unseen items
  static_classes_only  static classes alone
  last_interval        neighbors' ratings of the last --window intervals, no preference model
--neighbors static replaces the trust HMM by static trust in every mode.

Example:
  python trustrec_hmm.py --ratings ml-10M100K/ratings.dat --format ml10m \\
      --last-years 2 --min-ratings 100 --max-ratings 1000 \\
      --classes 20 --half-life 1 --modes pop,full --out results/ml10m
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")      # one thread per worker, users run in parallel

import argparse
import json
import multiprocessing as mp
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.special import logsumexp

S = {}      # data shared by the worker processes (read only)

PREF_MODES = ("full", "static_classes", "shuffled")
CLASS_MODES = PREF_MODES + ("hmmcf", "static_classes_only")
MODES = ("pop", "nopref", "latest_group", "last_interval") + CLASS_MODES


# ---------------------------------------------------------------- data

def load_ratings(path, fmt):
    if fmt == "ml10m":          # UserID::MovieID::Rating::Timestamp
        df = pd.read_csv(path, sep=":", header=None, usecols=[0, 2, 4, 6],
                         names=["user", "e1", "item", "e2", "rating", "e3", "timestamp"])
    elif fmt == "ml25m":        # userId,movieId,rating,timestamp
        df = pd.read_csv(path).rename(columns={"userId": "user", "movieId": "item"})
    else:                       # user,item,rating,timestamp
        df = pd.read_csv(path)
    df = df[["user", "item", "rating", "timestamp"]].copy()
    df["timestamp"] = df["timestamp"].astype("int64")
    df["rating"] = df["rating"].astype(float)
    return df


def prepare(df, a):
    if a.last_years:
        df = df[df.timestamp >= df.timestamp.max() - a.last_years * 365.25 * 86400]
    df = df.sort_values(["timestamp", "user", "item"], kind="mergesort")
    df = df.drop_duplicates(["user", "item"], keep="first")
    n = df.groupby("user").size()
    keep = n[(n >= a.min_ratings) & (n <= a.max_ratings)].index
    df = df[df.user.isin(keep)].reset_index(drop=True)
    U = df.user.nunique()
    gb = (6 * a.intervals * U * U + 12 * U * U) / 1e9
    print(f"[data] {U} users, {len(df):,} ratings, "
          f"{pd.to_datetime(df.timestamp.min(), unit='s').date()} to "
          f"{pd.to_datetime(df.timestamp.max(), unit='s').date()}, pair arrays ~{gb:.1f} GB")
    if gb > a.max_mem_gb:
        raise SystemExit("not enough memory for all pairs: raise --min-ratings or --max-mem-gb")
    return df


# ---------------------------------------------------------------- agreement

def agreement(u, i, r, U, I, rmax, levels):
    """Mean agreement 1 - |r_u - r_v| / rmax of every pair on the items both rated.
    Returns the agreement, the pairs with shared items, the number of shared
    items and the sum of |r_u - r_v|."""
    ones = np.ones(len(u), dtype=np.float32)
    B = sp.csr_matrix((ones, (u, i)), shape=(U, I))
    C = (B @ B.T).toarray()
    D = np.zeros((U, U), dtype=np.float64)
    for x in levels:                    
        m = r == x
        if not m.any():
            continue
        Mx = sp.csr_matrix((ones[m], (u[m], i[m])), shape=(U, I))
        Wx = sp.csr_matrix((np.abs(x - r).astype(np.float32), (u, i)), shape=(U, I))
        D += (Mx @ Wx.T).toarray()
    has = C > 0
    val = np.zeros((U, U), dtype=np.float32)
    val[has] = 1.0 - D[has] / (rmax * C[has])
    return val, has, C.astype(np.float32), D.astype(np.float32)


def build_state(df, a):
    users = np.sort(df.user.unique())
    items = np.sort(df.item.unique())
    uid = {x: k for k, x in enumerate(users)}
    iid = {x: k for k, x in enumerate(items)}
    df = df.assign(u=df.user.map(uid).values, i=df.item.map(iid).values)
    U, I = len(users), len(items)

    split_time = int(df.timestamp.iloc[int(a.train_frac * len(df))])
    train = df[df.timestamp < split_time].reset_index(drop=True)
    test = df[df.timestamp >= split_time].reset_index(drop=True)
    if a.eval_on == "validation":       # last val_frac of the training ratings
        split_time = int(train.timestamp.iloc[int((1 - a.val_frac) * len(train))])
        test = train[train.timestamp >= split_time].reset_index(drop=True)
        train = train[train.timestamp < split_time].reset_index(drop=True)
        print(f"[validation] last {a.val_frac:.0%} of the training period, test set not used")
    n = len(train)
    T = a.intervals
    pos = np.round(np.arange(1, T + 1) * n / T).astype(int)     
    tu, ti, tr = train.u.values, train.i.values, train.rating.values
    rmax = df.rating.max()
    levels = np.unique(tr)
    print(f"[split] users={U} items={I} train={n} test={len(test)} "
          f"split={pd.to_datetime(split_time, unit='s')}")

    t0 = time.time()
    item_mats, item_norms = [], []      
    for k in range(T):
        Rk = sp.csr_matrix((tr[:pos[k]], (ti[:pos[k]], tu[:pos[k]])), shape=(I, U))
        item_mats.append(Rk)
        item_norms.append(np.sqrt(np.asarray(Rk.multiply(Rk).sum(axis=1)).ravel()))

    # y[t, u, v]: agreement on the items newly shared in interval t (NaN if none)
    # n[t, u, v]: number of these items
    y = np.full((T, U, U), np.nan, dtype=np.float32)
    cnt = np.zeros((T, U, U), dtype=np.uint16)
    prevC = np.zeros((U, U), dtype=np.float32)
    prevD = np.zeros((U, U), dtype=np.float32)
    for k in range(T):
        val, _, C, D = agreement(tu[:pos[k]], ti[:pos[k]], tr[:pos[k]], U, I, rmax, levels)
        dC, dD = C - prevC, D - prevD
        new = dC > 0.5
        y[k][new] = 1.0 - dD[new] / (rmax * dC[new])
        cnt[k] = np.minimum(np.rint(dC), 65535)
        prevC, prevD = C, D
    static_trust = val                  # agreement on all items shared in training
    print(f"[agreement] {T} intervals in {time.time() - t0:.1f}s")

    S.update(dict(
        args=a, U=U, I=I, T=T, pos=pos, split_time=split_time,
        y=y, cnt=cnt, static_trust=static_trust,
        item_mats=item_mats, item_norms=item_norms,
        tu=tu, ti=ti, tr=tr, tts=train.timestamp.values,
        rows_by_user={k: g.index.values for k, g in train.groupby("u")},
        pop_items=train.i.value_counts().index.values,
        test_rel={k: set(g.i.values) for k, g in test[test.rating >= a.theta_rel].groupby("u")},
        users=users, items=items))
    return train, test


# ---------------------------------------------------------------- trust HMM

def eligible(u):
    """Users with an observed agreement in at least --min-obs intervals."""
    m = ~np.isnan(S["y"][:, u, :])
    m[:, u] = False
    return np.where(m.sum(0) >= S["args"].min_obs)[0]


def pair_sequences(u, vs):
    T = S["T"]
    Y = np.full((len(vs), T), np.nan)
    N = np.ones((len(vs), T))
    W, C = S["y"][:, u, :], S["cnt"][:, u, :]
    for j, v in enumerate(vs):
        k = np.arange(np.argmax(~np.isnan(W[:, v])), T)
        Y[j, k] = W[k, v]
        N[j, k] = np.maximum(C[k, v], 1)
    return Y, N


def kalman_filter(theta, Y, N, horizon=1):

    m0, ls0, lsig, lphi, lq = theta
    s0, sig, q = np.exp(ls0), np.exp(lsig), np.exp(lq)
    phi = 1 / (1 + np.exp(-lphi))
    P, T = Y.shape
    M = np.zeros((P, 2))
    M[:, 0] = m0
    P00 = np.full(P, s0)
    P01 = np.zeros(P)
    P11 = np.full(P, q / max(1 - phi ** 2, 1e-6))
    ll = 0.0
    for t in range(T):
        if t > 0:
            M[:, 1] *= phi
            P01 = phi * P01
            P11 = phi * phi * P11 + q
        obs = Y[:, t]
        o = np.isfinite(obs)
        if not o.any():
            continue
        Sv = P00[o] + 2 * P01[o] + P11[o] + sig / N[o, t]
        e = obs[o] - M[o, 0] - M[o, 1]
        g0 = (P00[o] + P01[o]) / Sv
        g1 = (P01[o] + P11[o]) / Sv
        M[o, 0] += g0 * e
        M[o, 1] += g1 * e
        p00, p01, p11 = P00[o], P01[o], P11[o]
        P00[o] = p00 - g0 * g0 * Sv
        P01[o] = p01 - g0 * g1 * Sv
        P11[o] = p11 - g1 * g1 * Sv
        ll += -0.5 * np.sum(np.log(2 * np.pi * Sv) + e * e / Sv)
    return ll, M[:, 0], (phi ** horizon) * M[:, 1], P00


def trust_hmm(u, vs):
    """Fits the user's trust HMM by maximum likelihood and returns the forecast
    trust level + phi * drift of every eligible neighbor."""
    Y, N = pair_sequences(u, vs)
    o = np.isfinite(Y)
    w = N[o]
    m = float((w * Y[o]).sum() / w.sum())
    V = float((w * (Y[o] - m) ** 2).sum() / w.sum()) + 1e-6
    x0 = np.array([m, np.log(0.3 * V), np.log(0.5 * V * float(np.median(N[o]))), 1.0, np.log(0.1 * V)])
    res = minimize(lambda th: -kalman_filter(th, Y, N)[0], x0, method="L-BFGS-B",
                   bounds=[(-2, 2), (-15, 3), (-15, 8), (-6, 6), (-15, 3)],
                   options={"maxiter": 200})
    _, level, drift, _ = kalman_filter(res.x, Y, N, S["args"].horizon)
    phi = 1 / (1 + np.exp(-res.x[3]))
    var_d = np.exp(res.x[4]) / (1 - phi ** 2)
    info = {"phi": float(phi), "drift_share": float(var_d / (var_d + np.exp(res.x[1])))}
    return level + drift, info


def static_neighbors(u, vs):
    st = S["static_trust"][u, vs]
    ok = np.isfinite(st)
    if not ok.any():
        return np.array([], dtype=int), np.array([])
    keep = ok & (st >= np.quantile(st[ok], 1 - S["args"].keep_share))
    return vs[keep], st[keep]


def trusted_neighbors(u, vs):
    if S["args"].neighbors == "static":
        return static_neighbors(u, vs)[0], {}
    score, info = trust_hmm(u, vs)
    return np.asarray(vs)[score >= np.quantile(score, 1 - S["args"].keep_share)], info


# ---------------------------------------------------------------- candidates

def recency_counts(keep, H):
    a, T, pos, tr, ti = S["args"], S["T"], S["pos"], S["tr"], S["ti"]
    rows = [S["rows_by_user"].get(v, np.array([], dtype=int)) for v in keep]
    r = np.concatenate(rows) if rows else np.array([], dtype=int)
    r = r[tr[r] >= a.theta_c]
    if len(r) < 20:
        return None
    its, ii = np.unique(ti[r], return_inverse=True)
    Y = np.zeros((len(its), T))
    np.add.at(Y, (ii, np.searchsorted(pos, r, side="right")), 1.0)
    w = 0.5 ** ((T - 1 - np.arange(T)) / H)
    return dict(zip(its.tolist(), (Y @ w).tolist()))


def window_start_row(K):
    """First training row of the last K intervals."""
    T = S["T"]
    return 0 if K <= 0 or K >= T else int(S["pos"][T - K - 1])


# ---------------------------------------------------------------- preference HMM

def fit_preference_hmm(K, n_iter, alpha, seed=0):
    a, T, I = S["args"], S["T"], S["I"]
    k_of_row = np.searchsorted(S["pos"], np.arange(len(S["tr"])), side="right")
    users = sorted(u for u, r in S["rows_by_user"].items() if len(r) > 0)
    U = len(users)
    upos = {u: j for j, u in enumerate(users)}
    row = np.array([upos[x] for x in S["tu"]]) * T + k_of_row
    X = sp.csr_matrix((np.ones(len(row)), (row, S["ti"])), shape=(U * T, I))
    has = np.asarray(X.sum(1)).ravel() > 0
    rng = np.random.default_rng(seed)
    theta = rng.dirichlet(np.ones(I) * 0.5, K) + 1e-6
    theta /= theta.sum(1, keepdims=True)
    pi = np.full(K, 1.0 / K)
    A = np.full((K, K), 0.2 / (K - 1)) + np.eye(K) * (0.8 - 0.2 / (K - 1))
    for _ in range(n_iter):
        lE = np.asarray(X @ np.log(theta).T)
        lE[~has] = 0.0                  # intervals without ratings: no evidence
        lE = lE.reshape(U, T, K)
        lA = np.log(A)
        la = np.zeros((U, T, K))
        la[:, 0] = np.log(pi) + lE[:, 0]
        for t in range(1, T):
            la[:, t] = logsumexp(la[:, t - 1][:, :, None] + lA[None], 1) + lE[:, t]
        lb = np.zeros((U, T, K))
        for t in range(T - 2, -1, -1):
            lb[:, t] = logsumexp(lA[None] + (lE[:, t + 1] + lb[:, t + 1])[:, None, :], 2)
        tot = logsumexp(la[:, -1], 1)
        g = np.exp(la + lb - tot[:, None, None])
        xi = np.zeros((K, K))
        for t in range(T - 1):
            xi += np.exp(la[:, t][:, :, None] + lA[None] + (lE[:, t + 1] + lb[:, t + 1])[:, None, :]
                         - tot[:, None, None]).sum(0)
        pi = g[:, 0].mean(0) + 1e-9
        pi /= pi.sum()
        A = (xi + 1e-6) / (xi + 1e-6).sum(1, keepdims=True)
        G = g.reshape(U * T, K)
        G[~has] = 0.0
        theta = np.asarray((X.T @ G).T) + alpha
        theta /= theta.sum(1, keepdims=True)
    ll = float(tot.sum())
    n_par = (K - 1) + K * (K - 1) + K * (I - 1)
    glob = np.bincount(S["ti"], minlength=I) + alpha
    S["pref"] = dict(K=K, pi=pi, A=A, theta=theta, glob=glob / glob.sum())
    print(f"[preference HMM] {K} classes: log-likelihood {ll:.0f}, AIC {-2 * ll + 2 * n_par:.0f}, "
          f"P(stay in class) median {np.median(np.diag(A)):.2f}", flush=True)


def next_item_dist(u, kind, rng):
    m, T = S["pref"], S["T"]
    rows = S["rows_by_user"].get(u, np.array([], dtype=int))
    if len(rows) == 0:
        return m["glob"]
    k = np.searchsorted(S["pos"], rows, side="right")
    lt = np.log(m["theta"])
    lE = np.zeros((T, m["K"]))
    np.add.at(lE, k, lt[:, S["ti"][rows]].T)
    if kind == "static":
        lp = np.log(m["pi"]) + lE.sum(0)
    else:
        if kind == "shuffled":
            lE = lE[rng.permutation(T)]
        lA = np.log(m["A"])
        la = np.log(m["pi"]) + lE[0]
        for t in range(1, T):
            la = logsumexp(la[:, None] + lA, 0) + lE[t]
        lp = logsumexp(la[:, None] + lA, 0)
    return np.exp(lp - logsumexp(lp)) @ m["theta"]


def item_groups(n_groups=20, seed=0):
    """Groups of similar items for the latest_group ablation: k-means on a
    truncated SVD of the training item x user matrix."""
    from scipy.cluster.vq import kmeans2
    from scipy.sparse.linalg import svds
    R = S["item_mats"][S["T"] - 1].astype(np.float64)
    R.data[:] = 1.0
    Uv, sv, _ = svds(R, k=min(32, min(R.shape) - 1))
    X = Uv * sv
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    rated = np.asarray(R.sum(1)).ravel() > 0
    _, lab = kmeans2(X[rated], n_groups, minit="++", seed=seed)
    group = np.full(S["I"], -1, dtype=int)
    group[np.where(rated)[0]] = lab
    base = np.bincount(group[group >= 0], minlength=n_groups) / max((group >= 0).sum(), 1)
    S["groups"] = dict(group=group, base=base, C=n_groups)


def latest_group_fit(u, f):
    g = S["groups"]
    rows = np.sort(S["rows_by_user"].get(u, np.array([], dtype=int)))
    q = g["group"][S["ti"][rows]]
    q = q[q >= 0]
    if len(q) == 0:
        p = g["base"]
    else:
        p = (np.bincount(q[-1:], minlength=g["C"]) + 1.0) / (1 + g["C"])
    return {i: p[g["group"][i]] / max(g["base"][g["group"][i]], 1e-9) if g["group"][i] >= 0 else 1.0
            for i in f}


def mix(c, rho, lam):
    c2 = {i: c[i] * rho[i] for i in c}
    m1 = max(c.values()) or 1.0
    m2 = max(c2.values()) or 1.0
    return {i: (1 - lam) * c[i] / m1 + lam * c2[i] / m2 for i in c}


# ---------------------------------------------------------------- scoring

def fill_popular(ranked, seen):
    chosen = set(ranked)
    for x in S["pop_items"]:
        if len(ranked) >= S["args"].top_n:
            break
        if x not in seen and x not in chosen:
            ranked.append(x)
    return ranked


def recommend(u, mode, lam, rng):
    a = S["args"]
    pos, ti, tr, tts = S["pos"], S["ti"], S["tr"], S["tts"]
    my_rows = S["rows_by_user"].get(u, np.array([], dtype=int))
    seen = set(ti[my_rows])
    vs = eligible(u)
    info = {"n_eligible": len(vs)}

    if mode in ("hmmcf", "static_classes_only"):
        P = next_item_dist(u, "static" if mode == "static_classes_only" else "hmm", rng)
        ranked = [x for x, _ in sorted(enumerate(P.tolist()), key=lambda kv: -kv[1]) if x not in seen][:a.top_n]
        info.update(n_train=len(my_rows), n_trusted=0, n_own_recs=len(ranked))
        return (fill_popular(ranked, seen) if a.fill else ranked), info

    keep, start, f = np.array([], dtype=int), 0, None
    if mode != "pop" and len(vs):
        keep, tinfo = trusted_neighbors(u, vs)
        info.update(tinfo)
        if mode == "last_interval":
            start = window_start_row(a.window)
        else:
            c = recency_counts(keep, a.half_life)
            if c is not None:
                if mode == "nopref":
                    f = c
                elif mode == "latest_group":
                    f = mix(c, latest_group_fit(u, c), lam)
                else:
                    kind = {"full": "hmm", "static_classes": "static", "shuffled": "shuffled"}[mode]
                    rho = next_item_dist(u, kind, rng) / S["pref"]["glob"]
                    f = mix(c, {i: float(rho[i]) for i in c}, lam)

    # candidate occurrences: favorable ratings of the trusted neighbors
    occ = [r[(r >= start) & (tr[r] >= a.theta_c)]
           for r in (S["rows_by_user"].get(v, np.array([], dtype=int)) for v in keep)]
    occ = np.concatenate(occ) if occ else np.array([], dtype=int)
    occ = occ[np.array([x not in seen for x in ti[occ]], dtype=bool)] if len(occ) else occ
    w = np.ones(len(occ))
    if f is not None and len(occ):      # each occurrence 
        its, n = np.unique(ti[occ], return_counts=True)
        n_occ = dict(zip(its.tolist(), n.tolist()))
        w = w * np.array([f.get(x, 0.0) / n_occ[x] for x in ti[occ].tolist()])
    assert len(occ) == 0 or tts[occ].max() < S["split_time"]

    scores = {}
    if len(occ) and not a.use_sim:
        for item, s in zip(ti[occ].tolist(), w.tolist()):
            if s > 0:
                scores[item] = scores.get(item, 0.0) + s
    elif len(occ):
        # similarity to the profile u had before the interval of each rating,
        # on the ratings available at that time
        k_snap = np.searchsorted(pos, occ, side="right") - 1
        decay = np.exp(-a.eta * (S["split_time"] - tts[occ]))
        for k in np.unique(k_snap):
            if k < 0:
                continue
            sel = k_snap == k
            prof = my_rows[(my_rows < pos[k]) & (tr[my_rows] >= a.theta_p)]
            if len(prof) == 0:
                continue
            F = np.unique(ti[prof])
            ci, inv = np.unique(ti[occ[sel]], return_inverse=True)
            Rk, nk = S["item_mats"][k], S["item_norms"][k]
            num = (Rk[ci] @ Rk[F].T).toarray()
            den = np.outer(nk[ci], nk[F])
            sims = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
            sim = sims.sum(axis=1) / len(F)
            for item, s in zip(ci[inv], sim[inv] * decay[sel] * w[sel]):
                if s > 0:
                    scores[item] = scores.get(item, 0.0) + s

    ranked = [x for x, _ in sorted(scores.items(), key=lambda kv: -kv[1])][:a.top_n]
    info.update(n_train=len(my_rows), n_trusted=len(keep), n_own_recs=len(ranked))
    return (fill_popular(ranked, seen) if a.fill else ranked), info


# ---------------------------------------------------------------- evaluation

def metrics_at_k(rec, rel, k):
    hits = np.array([1 if x in rel else 0 for x in rec[:k]], dtype=float)
    if len(hits) == 0:
        return 0.0, 0.0, 0.0
    prec = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    ap = float((prec * hits).sum() / min(len(rel), k))
    dcg = float((hits / np.log2(np.arange(2, len(hits) + 2))).sum())
    idcg = float((1 / np.log2(np.arange(2, min(len(rel), k) + 2))).sum())
    return float(hits.any()), ap, dcg / idcg


def run_user(job):
    u, mode, lam = job
    rng = np.random.default_rng(S["args"].seed + int(u))
    rec, info = recommend(u, mode, lam, rng)
    row = {"user": S["users"][u]}
    for k in S["args"].cutoffs:
        hr, ap, nd = metrics_at_k(rec, S["test_rel"][u], k)
        row.update({f"HR@{k}": hr, f"MAP@{k}": ap, f"NDCG@{k}": nd})
    row.update(info)
    return row


def parse_modes(text, lam):
    out = []
    for m in filter(None, text.split(",")):
        name, _, l = m.partition(":")
        if name not in MODES:
            raise SystemExit(f"unknown mode {name}; modes: {', '.join(MODES)}")
        out.append((m.replace(":", "_"), name, float(l) if l else lam))
    return out


def export_for_baselines(train, test, out):
    """Same split, evaluated users and static trust graph for the baselines."""
    train[["user", "item", "rating", "timestamp"]].to_csv(f"{out}/train.csv", index=False)
    test[["user", "item", "rating", "timestamp"]].to_csv(f"{out}/test.csv", index=False)
    edges = []
    for u in range(S["U"]):
        vs = eligible(u)
        if len(vs):
            keep, val = static_neighbors(u, vs)
            edges.append(pd.DataFrame({"user": S["users"][u], "friend": S["users"][keep], "trust": val}))
    edges = pd.concat(edges) if edges else pd.DataFrame(columns=["user", "friend", "trust"])
    edges.to_csv(f"{out}/trust_edges.csv", index=False)
    print(f"[export] train.csv, test.csv, trust_edges.csv ({len(edges):,} edges)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ratings", required=True)
    p.add_argument("--format", default="csv", choices=["ml10m", "ml25m", "csv"])
    p.add_argument("--last-years", type=float, default=2)
    p.add_argument("--min-ratings", type=int, default=100)
    p.add_argument("--max-ratings", type=int, default=1000)
    p.add_argument("--train-frac", type=float, default=0.5, help="global split at this share of the ratings")
    p.add_argument("--eval-on", default="test", choices=["test", "validation"])
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--intervals", type=int, default=30, help="T")
    p.add_argument("--min-obs", type=int, default=3, help="observed intervals for an eligible neighbor")
    p.add_argument("--keep-share", type=float, default=1 / 3, help="share of eligible neighbors trusted")
    p.add_argument("--neighbors", default="hmm", choices=["hmm", "static"])
    p.add_argument("--horizon", type=int, default=1, help="trust forecast, intervals ahead")
    p.add_argument("--half-life", type=float, default=1.0, help="H, in intervals")
    p.add_argument("--classes", type=int, default=20, help="K")
    p.add_argument("--em-iters", type=int, default=30)
    p.add_argument("--alpha", type=float, default=0.1, help="smoothing of the class distributions")
    p.add_argument("--lam", type=float, default=0.7, help="lambda, weight of the preference forecast")
    p.add_argument("--item-groups", type=int, default=20, help="latest_group mode")
    p.add_argument("--window", type=int, default=1, help="last_interval mode: number of intervals")
    p.add_argument("--theta-c", type=float, default=3.5)
    p.add_argument("--theta-p", type=float, default=4.0)
    p.add_argument("--theta-rel", type=float, default=3.0)
    p.add_argument("--eta", type=float, default=1e-8, help="time decay per second")
    p.add_argument("--top-n", type=int, default=10)
    p.add_argument("--cutoffs", type=int, nargs="+", default=[1, 3, 5, 10])
    p.add_argument("--no-fill", dest="fill", action="store_false")
    p.add_argument("--no-sim", dest="use_sim", action="store_false", help="score = f_ui only")
    p.add_argument("--modes", default="pop,full")
    p.add_argument("--max-users", type=int, default=0, help="evaluate a random sample of users")
    p.add_argument("--max-mem-gb", type=float, default=32)
    p.add_argument("--n-jobs", type=int, default=os.cpu_count())
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="results")
    a = p.parse_args()
    modes = parse_modes(a.modes, a.lam)
    os.makedirs(a.out, exist_ok=True)

    t_start = time.time()
    df = prepare(load_ratings(a.ratings, a.format), a)
    train, test = build_state(df, a)
    if a.eval_on == "test":
        export_for_baselines(train, test, a.out)

    # evaluated users: at least one relevant test item and one training rating
    eval_users = [u for u in sorted(S["test_rel"]) if len(S["rows_by_user"].get(u, [])) >= 1]
    print(f"[eval] {len(eval_users)} users")
    if a.max_users:
        eval_users = list(np.random.default_rng(a.seed).choice(
            eval_users, min(a.max_users, len(eval_users)), replace=False))
    pd.Series(S["users"][eval_users], name="user").to_csv(f"{a.out}/eval_users.csv", index=False)

    names = {m for _, m, _ in modes}
    if "latest_group" in names:
        item_groups(a.item_groups)
    if names & set(CLASS_MODES):
        fit_preference_hmm(a.classes, a.em_iters, a.alpha)
    print(f"[prepare] {(time.time() - t_start) / 60:.1f} min")

    summary = {}
    ctx = mp.get_context("fork")
    for tag, mode, lam in modes:
        t0 = time.time()
        with ctx.Pool(a.n_jobs) as pool:
            rows = pool.map(run_user, [(u, mode, lam) for u in eval_users], chunksize=4)
        res = pd.DataFrame(rows)
        res.to_csv(f"{a.out}/per_user_{tag}.csv", index=False)
        summary[tag] = {c: round(float(res[c].mean()), 5) for c in res.columns if "@" in c}
        summary[tag].update(users=len(res), avg_trusted=round(float(res.n_trusted.mean()), 2),
                            users_without_own_recs=int((res.n_own_recs == 0).sum()),
                            minutes=round((time.time() - t0) / 60, 1))
        if "phi" in res and res.phi.notna().any():
            summary[tag]["phi_median"] = round(float(res.phi.median()), 3)
            summary[tag]["drift_share_median"] = round(float(res.drift_share.median()), 3)
        print(f"[{tag}] " + "  ".join(f"{c}={summary[tag][c]:.4f}"
                                      for c in ("MAP@10", "NDCG@10", "HR@10", "NDCG@1") if c in summary[tag]))

    path = f"{a.out}/summary.json"
    old = json.load(open(path)).get("results", {}) if os.path.exists(path) else {}
    old.update(summary)
    with open(path, "w") as f:
        json.dump({"config": vars(a), "results": old}, f, indent=2, default=str)


if __name__ == "__main__":
    main()
