"""models.py - the baseline: MAP logistic regression with a Normal prior, fit by
full-batch gradient descent, and Table 1 (E1).

AI-WRITTEN IN FULL (Claude, Dec 8 2026), at Abi's request. Disclose in the report,
and check the gradient by hand: Abi must be able to derive grad() without notes.

Model, for question n with inputs x_n (standardised) and label y_n = 1[k_n <= tau]:
    w_d ~ Normal(0, sigma2)        prior on each weight (bias b has no prior)
    y_n ~ Bernoulli(sigmoid(w.x_n + b))
MAP objective (what we minimise; dividing by N_train does not move the minimum):
    L(w, b) = (1/N) * [ -sum_n log Bern(y_n | p_n) + ||w||^2 / (2 sigma2) ]
Gradient:
    dL/dw = (1/N) * [ X^T (p - y) + w / sigma2 ],   dL/db = (1/N) * sum_n (p_n - y_n)
Algorithm: gradient descent, fixed step 1/Lip, where
    Lip = (0.25 * ||X1||_2^2 + 1/sigma2) / N   (||X1||_2^2 by power iteration, +5%)   (X1 = X with a column of ones)
bounds the curvature, so each step cannot overshoot. Stop when ||grad|| < tol
or after max_iter steps.

Usage:
    python models.py gradcheck                       # finite-difference check of grad()
    python models.py table1 --run <run folder>       # writes <run>/table1.csv
    python models.py table2 --run <run folder>       # E2: likelihood ladder -> table2.csv, table2_by_k.csv
    python models.py table4 --run <run folder>       # E4: Normal vs Laplace prior -> table4.csv
Needs <run>/questions.csv (features.py). Hidden-state rows are added only if
<run>/clusters/ exists (loop.py extract step).
"""
import argparse, csv, os
import numpy as np

TAU = 8                                       # y = 1[k <= TAU]; the authors' files use 8
SIGMA2_GRID = [1e-3, 1e-2, 1e-1, 1e0, 1e1, 1e2]
SPLIT = (0.6, 0.2, 0.2)
MAX_ITER, TOL = 5000, 1e-6
GROUPS = ["necessary_called", "necessary_Notcalled", "unnecessary_called", "unnecessary_Notcalled"]
SURFACE = ["n_operands", "max_digits", "n_plus", "n_minus", "n_times", "n_mod", "has_paren"]


# ---------- data ----------
def load_questions(run):
    with open(os.path.join(run, "questions.csv")) as f:
        rows = list(csv.DictReader(f))
    k = np.array([int(r["k"]) for r in rows])
    S = np.array([[float(r[c]) for c in SURFACE] for r in rows])
    return rows, k, S


def load_hidden(run, rows, layer, model_name="Qwen3-4B", data_name="math_arithmetic_union"):
    """Hidden states in the same row order as questions.csv. The authors' extractor
    saves one [n_group, 2560] tensor per group file, in that file's order."""
    import torch
    blocks = {}
    for g in GROUPS:
        path = os.path.join(run, "clusters", model_name, data_name, g, f"{g}_L{layer}_K-1.pt")
        blocks[g] = torch.load(path, map_location="cpu").float().numpy()
    H = np.stack([blocks[r["group"]][int(r["row_in_group"])] for r in rows])
    for g in GROUPS:                          # every saved row must be used exactly once
        assert sum(r["group"] == g for r in rows) == len(blocks[g]), g
    return H


def stratified_split(y, seed):
    """60/20/20 split of indices, stratified by y."""
    rng = np.random.default_rng(seed)
    parts = ([], [], [])
    for label in (0, 1):
        idx = rng.permutation(np.flatnonzero(y == label))
        a = int(round(SPLIT[0] * len(idx)))
        b = a + int(round(SPLIT[1] * len(idx)))
        for part, chunk in zip(parts, (idx[:a], idx[a:b], idx[b:])):
            part.extend(chunk)
    return [np.sort(p) for p in parts]


def family_splits(rows, y, seed, min_each=50):
    """Leave one family out: test = one whole question family, the other families are split
    80/20 into train/validation. Only families with at least min_each questions of each label
    are held out, so both labels appear in every test set."""
    fam = np.array([r["family"] for r in rows])
    out = []
    for f in sorted(set(fam)):
        te, rest = np.flatnonzero(fam == f), np.flatnonzero(fam != f)
        if min(y[te].sum(), (1 - y[te]).sum()) >= min_each:
            tr, va, more = stratified_split(y[rest], seed)
            out.append((f, seed, np.sort(rest[np.r_[tr, more]]), rest[va], te))
    return out


def standardise(X, train):
    mu, sd = X[train].mean(0), X[train].std(0)
    sd[sd == 0] = 1.0                         # constant columns stay 0
    return (X - mu) / sd


# ---------- model ----------
def sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))      # numerically stable form


def loss(w, b, X, y, sigma2):
    z = X @ w + b
    nll = np.sum(np.logaddexp(0.0, z) - y * z)   # -sum log Bern(y | sigmoid(z))
    return (nll + w @ w / (2 * sigma2)) / len(y)


def grad(w, b, X, y, sigma2):
    r = sigmoid(X @ w + b) - y
    return (X.T @ r + w / sigma2) / len(y), r.sum() / len(y)


def top_eig(X1, iters=100):
    """Largest eigenvalue of X1^T X1 (= ||X1||_2^2) by power iteration, padded 5%
    so the step stays safe. A full SVD would take ~30 s on 2,400 x 2,568."""
    v = np.ones(X1.shape[1]) / np.sqrt(X1.shape[1])
    for _ in range(iters):
        v = X1.T @ (X1 @ v)
        lam = np.linalg.norm(v)
        v /= lam
    return 1.05 * lam


def fit(X, y, sigma2):
    """Same gradient descent on the GPU when there is one (float64, so results match
    the NumPy path up to rounding); otherwise plain NumPy."""
    try:
        import torch
        if torch.cuda.is_available():
            return fit_gpu(X, y, sigma2, torch)
    except ImportError:
        pass
    N, D = X.shape
    X1 = np.hstack([X, np.ones((N, 1))])
    lip = (0.25 * top_eig(X1) + 1.0 / sigma2) / N
    w, b = np.zeros(D), 0.0
    for it in range(MAX_ITER):
        gw, gb = grad(w, b, X, y, sigma2)
        if np.sqrt(gw @ gw + gb * gb) < TOL:
            break
        w, b = w - gw / lip, b - gb / lip
    return w, b, it + 1


def fit_gpu(X, y, sigma2, torch):
    """Line-for-line the loop in fit(), with grad() written in torch."""
    N, D = X.shape
    X1 = np.hstack([X, np.ones((N, 1))])
    lip = (0.25 * top_eig(X1) + 1.0 / sigma2) / N
    Xt = torch.tensor(X, dtype=torch.float64, device="cuda")
    yt = torch.tensor(y, dtype=torch.float64, device="cuda")
    w = torch.zeros(D, dtype=torch.float64, device="cuda")
    b = torch.zeros((), dtype=torch.float64, device="cuda")
    for it in range(MAX_ITER):
        r = torch.sigmoid(Xt @ w + b) - yt
        gw, gb = (Xt.T @ r + w / sigma2) / N, r.sum() / N
        if torch.sqrt(gw @ gw + gb * gb).item() < TOL:
            break
        w, b = w - gw / lip, b - gb / lip
    return w.cpu().numpy(), float(b), it + 1


def loglik_per_question(w, b, X, y):
    z = X @ w + b
    return -(np.logaddexp(0.0, z) - y * z)    # log Bern(y_n | p_n), one per question


def auroc(y, score):
    """P(score of a random positive > score of a random negative), ties count 1/2.
    Rank formula (Mann-Whitney U), so no scikit-learn is needed."""
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    s = score[order]
    i = 0
    while i < len(s):                          # average ranks over ties
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return (ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


# ---------- experiment E1 ----------
def evaluate(X, y, tr, va, te, shuffle_seed=None):
    """Pick sigma2 on validation, report test once."""
    X = standardise(X, tr)
    y_tr = y[tr].copy()
    if shuffle_seed is not None:              # control: break the x-y link in training only
        np.random.default_rng(shuffle_seed).shuffle(y_tr)
    best = None
    for s2 in SIGMA2_GRID:
        w, b, iters = fit(X[tr], y_tr, s2)
        v = loglik_per_question(w, b, X[va], y[va]).mean()
        if best is None or v > best[0]:
            best = (v, s2, w, b, iters)
    v, s2, w, b, iters = best
    ll = loglik_per_question(w, b, X[te], y[te])
    return dict(sigma2=s2, iters=iters, val_loglik=v, test_loglik=ll.mean(),
                test_loglik_se=ll.std(ddof=1) / np.sqrt(len(ll)), test_auroc=auroc(y[te], X[te] @ w + b))


def show(r):
    keep = ("input", "layer", "likelihood", "sigma2", "phi", "iters", "test_loglik", "test_loglik_se",
            "test_loglik_y", "test_loglik_y_se", "diff_vs_bern", "diff_se", "test_auroc",
            "seed", "prior", "lam", "nonzero", "diff_vs_normal", "held_out", "n_test", "n_train", "max_grad")
    print({c: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for c, v in r.items() if c in keep}, flush=True)


def table1(run, seeds, layers, surface_only=False):
    rows, k, S = load_questions(run)
    y = (k <= TAU).astype(float)
    have_h = os.path.isdir(os.path.join(run, "clusters")) and not surface_only
    H = {L: load_hidden(run, rows, L) for L in layers} if have_h else {}
    out = []
    for seed in seeds:
        tr, va, te = stratified_split(y, seed)
        base = dict(seed=seed, tau=TAU, n_train=len(tr), n_val=len(va), n_test=len(te), run=os.path.basename(os.path.normpath(run)))
        p = y[tr].mean()                      # base rate: same p for every question
        ll = y[te] * np.log(p) + (1 - y[te]) * np.log(1 - p)
        out.append(dict(input="none", layer="", sigma2="", iters="", val_loglik=(y[va] * np.log(p) + (1 - y[va]) * np.log(1 - p)).mean(),
                        test_loglik=ll.mean(), test_loglik_se=ll.std(ddof=1) / np.sqrt(len(ll)), test_auroc=0.5, **base))
        out.append(dict(input="s", layer="", **evaluate(S, y, tr, va, te), **base)); show(out[-2]); show(out[-1])
        for L, HL in H.items():
            out.append(dict(input="h", layer=L, **evaluate(HL, y, tr, va, te), **base)); show(out[-1])
            out.append(dict(input="s+h", layer=L, **evaluate(np.hstack([S, HL]), y, tr, va, te), **base)); show(out[-1])
            out.append(dict(input="h_shuffled", layer=L, **evaluate(HL, y, tr, va, te, shuffle_seed=seed), **base)); show(out[-1])
    path = os.path.join(run, "table1.csv")
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(out[1]))
        wr.writeheader()
        wr.writerows(out)
    print(f"wrote {len(out)} rows to {path}" + ("" if have_h else "  (surface only: no clusters/ folder yet)"))


def gradcheck():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(50, 7)), rng.integers(0, 2, 50).astype(float)
    w, b, s2, eps = rng.normal(size=7), 0.3, 0.5, 1e-6
    gw, gb = grad(w, b, X, y, s2)
    num = [(loss(w + eps * e, b, X, y, s2) - loss(w - eps * e, b, X, y, s2)) / (2 * eps) for e in np.eye(7)]
    numb = (loss(w, b + eps, X, y, s2) - loss(w, b - eps, X, y, s2)) / (2 * eps)
    err = max(np.max(np.abs(gw - num)), abs(gb - numb))
    print(f"max |analytic - numeric| = {err:.2e}  ->  {'OK' if err < 1e-6 else 'FAIL'}")
    assert err < 1e-6


# ---------- upgrade: model the count k instead of the label y (E2) ----------
# AI-WRITTEN (Claude, Dec 14 2026), at Abi's request. Disclose.
# Also AI-written, same day: fit_lbfgs (E6 solver), the hall input and --n_train.
#
# mu_n = sigmoid(w.x_n + b) is the chance one of the T = 10 tool-free tries is right.
#   Binomial:       k_n ~ Binom(T, mu_n)
#   beta-binomial:  p_n ~ Beta(mu_n phi, (1 - mu_n) phi),  k_n ~ Binom(T, p_n)
#                   phi > 0 is fit as rho = log phi (no prior); phi -> infinity gives the Binomial.
# Same prior and objective shape as the baseline:
#   L(w, b, rho) = (1/N) * [ -sum_n log p(k_n | mu_n, phi) + ||w||^2 / (2 sigma2) ]
# Gradient, with z_n = w.x_n + b:  dL/dw = (1/N) [X^T g + w / sigma2],  dL/db = (1/N) sum_n g_n,
# where g_n = d(-log p_n)/dz_n is given by count_grad. The label is read off afterwards:
#   P(y_n = 1 | x_n) = P(k_n <= tau | x_n) = sum_{j <= tau} p(j | mu_n, phi).
# Algorithm: gradient descent with backtracking (halve the step until the loss drops enough),
# because the beta-binomial has no simple curvature bound. Torch float64, on the GPU if present.
import torch
from torch import lgamma, digamma

T = 10                                        # tries per question: the authors' instrument
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def count_logpmf(k, z, rho, lik):
    """log p(k | z, phi), elementwise. lik is 'binomial' or 'betabinomial'."""
    logC = lgamma(T + 1.0 + 0 * k) - lgamma(k + 1) - lgamma(T - k + 1)
    if lik == "binomial":
        return logC + k * torch.nn.functional.logsigmoid(z) + (T - k) * torch.nn.functional.logsigmoid(-z)
    phi = rho.exp()
    a, c = phi * torch.sigmoid(z), phi * torch.sigmoid(-z)
    return logC + lgamma(k + a) - lgamma(a) + lgamma(T - k + c) - lgamma(c) + lgamma(phi) - lgamma(T + phi)


def count_grad(k, z, rho, lik):
    """Per question: g_n = d(-log p_n)/dz_n and d(-log p_n)/drho. Derive these by hand."""
    mu = torch.sigmoid(z)
    if lik == "binomial":
        return T * mu - k, 0 * z
    phi = rho.exp()
    a, c = phi * mu, phi * (1 - mu)
    da = digamma(k + a) - digamma(a)          # d log p / d a
    dc = digamma(T - k + c) - digamma(c)      # d log p / d c
    dz = -phi * mu * (1 - mu) * (da - dc)     # chain rule: da/dz = -dc/dz = phi mu (1 - mu)
    drho = -phi * (mu * da + (1 - mu) * dc + digamma(phi) - digamma(T + phi))
    return dz, drho


def count_loss(w, b, rho, X, k, sigma2, lik):
    return (-count_logpmf(k, X @ w + b, rho, lik).sum() + w @ w / (2 * sigma2)) / len(k)


def soft(v, a):
    """Soft-threshold: pull every entry of v toward 0 by a, and stop at 0."""
    return v.sign() * (v.abs() - a).clamp(min=0)


def fit_count(X, k, sigma2, lik, rho0, lam=0.0):
    """Gradient descent with backtracking. Starts at w = 0, b = 0 like the baseline.
    lam > 0 swaps the Normal prior for a Laplace prior: the penalty ||w||^2 / (2 sigma2) becomes
    lam * ||w||_1 (pass sigma2 = inf). |w| has no gradient at 0, so each step is a gradient step
    on the likelihood followed by soft(), which sets small weights to exactly 0 (proximal gradient)."""
    X, k = (torch.tensor(a, device=DEV, dtype=torch.float64) for a in (X, k))
    w = torch.zeros(X.shape[1], device=DEV, dtype=torch.float64)
    b, rho = torch.zeros((), device=DEV, dtype=torch.float64), torch.tensor(rho0, device=DEV)
    step, N = 1.0, len(k)
    for it in range(MAX_ITER):
        gz, gr = count_grad(k, X @ w + b, rho, lik)
        gw, gb, gr = (X.T @ gz + w / sigma2) / N, gz.sum() / N, gr.sum() / N
        sq = (gw @ gw + gb ** 2 + gr ** 2).item()
        if sq ** 0.5 < TOL:
            break
        L, step = count_loss(w, b, rho, X, k, sigma2, lik).item(), step * 2
        while True:                           # halve the step until the loss drops enough
            w2 = soft(w - step * gw, step * lam / N)
            dw = w2 - w                       # with lam = 0: dw = -step * gw, and the bound below is L - step * sq / 2
            bound = L - step * sq / 2 if lam == 0 else L + (gw @ dw - step * (gb ** 2 + gr ** 2) / 2 + dw @ dw / (2 * step)).item()
            if count_loss(w2, b - step * gb, rho - step * gr, X, k, sigma2, lik).item() <= bound:
                break                         # a NaN loss fails this test, so the step is halved
            step /= 2
        w, b, rho = w2, b - step * gb, rho - step * gr
        if lam > 0 and ((dw @ dw).item() / step ** 2 + gb.item() ** 2 + gr.item() ** 2) ** 0.5 < TOL:
            break                             # Laplace: stop when the step taken, per unit step size, is tiny
    return w, b, rho, it + 1


SOLVER = "gd"                                 # "lbfgs" = the E6 refit, set by --solver


def fit_lbfgs(X, t, sigma2, lik, rho0):
    """E6: the same objective as fit() / fit_count(), minimised by L-BFGS, for all three rungs.
    L-BFGS builds a curvature estimate from the last 20 gradients, so it needs far fewer steps
    than plain gradient descent. Package code: torch.optim.LBFGS with torch autograd gradients
    (gradcheck shows autograd and the hand gradients agree). t is y for 'bernoulli', k otherwise.
    Stops when the largest gradient entry is below TOL. Returns w, b, rho, steps, largest gradient entry."""
    X, t = (torch.tensor(a, device=DEV, dtype=torch.float64) for a in (X, t))
    p = torch.zeros(X.shape[1] + 2, device=DEV, dtype=torch.float64)   # w, then b, then rho
    p[-1] = rho0
    p.requires_grad_()

    def objective():
        w, z = p[:-2], X @ p[:-2] + p[-2]
        nll = torch.nn.functional.softplus(z) - t * z if lik == "bernoulli" else -count_logpmf(t, z, p[-1], lik)
        return (nll.sum() + w @ w / (2 * sigma2)) / len(t)

    opt = torch.optim.LBFGS([p], max_iter=MAX_ITER, tolerance_grad=TOL, tolerance_change=0,
                            history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        L = objective()
        L.backward()
        return L

    opt.step(closure)
    closure()                                 # gradient at the final point
    steps, max_grad, p = opt.state[opt._params[0]]["n_iter"], p.grad.abs().max().item(), p.detach()
    return p[:-2], p[-2], p[-1], steps, max_grad


def lam_grid(X, k):
    """Laplace strengths as fractions of lam_max = max |X^T g| at the start point.
    At lam >= lam_max the first step leaves every weight at 0."""
    g = T * 0.5 - k                           # Binomial g_n at w = 0, b = 0; used only to set the scale
    return [f * float(np.abs(X.T @ g).max()) for f in (0.3, 0.1, 0.03, 0.01, 0.003, 0.001)]


def phi_start(k):
    """Method of moments on training k: Var k = T m (1-m) (1 + (T-1)/(phi+1))."""
    m = k.mean() / T
    r = np.clip((k.var() / (T * m * (1 - m)) - 1) / (T - 1), 1e-3, 1 - 1e-3)
    return float(np.log(1 / r - 1))


def count_predict(w, b, rho, X, lik, tau):
    """Rows of log p(k = j | x) for j = 0..T, then log P(y = 1) and log P(y = 0)."""
    z = torch.tensor(X, device=DEV, dtype=torch.float64) @ w + b
    J = torch.arange(T + 1, device=DEV, dtype=torch.float64)
    LP = count_logpmf(J[None, :], z[:, None], rho, lik)
    return [t.cpu().numpy() for t in (LP, LP[:, :tau + 1].logsumexp(1), LP[:, tau + 1:].logsumexp(1))]


def run_rung(lik, X, k, y, tau, tr, va, te, prior="normal"):
    """Fit one rung for every sigma2 (or every lam, for prior='laplace'), pick it on validation
    log lik of y, score test once. Returns a summary dict and the per-question test log lik of y
    (for paired comparisons)."""
    best = None
    for s2, lam in [(s, 0.0) for s in SIGMA2_GRID] if prior == "normal" else [(float("inf"), l) for l in lam_grid(X[tr], k[tr])]:
        max_grad = np.nan
        if SOLVER == "lbfgs":
            w, b, rho, iters, max_grad = fit_lbfgs(X[tr], y[tr] if lik == "bernoulli" else k[tr], s2, lik, phi_start(k[tr]))
        if lik == "bernoulli":                # the baseline, exactly as in table1
            if SOLVER == "gd":
                w, b, iters = fit(X[tr], y[tr], s2)
            else:
                w, b = w.cpu().numpy(), b.item()
            ll = lambda idx: (loglik_per_question(w, b, X[idx], y[idx]), np.full(len(idx), np.nan), X[idx] @ w + b)
            phi = np.nan
        else:
            if SOLVER == "gd":
                w, b, rho, iters = fit_count(X[tr], k[tr], s2, lik, phi_start(k[tr]), lam)
            def ll(idx):
                LP, need, notneed = count_predict(w, b, rho, X[idx], lik, tau)
                return np.where(y[idx] == 1, need, notneed), LP[np.arange(len(idx)), k[idx]], need
            phi = rho.exp().item() if lik == "betabinomial" else np.nan
        v = ll(va)[0].mean()
        if best is None or v > best[0]:
            best = (v, s2, iters, phi, ll(te), lam, int((torch.as_tensor(w) != 0).sum()), max_grad)
    v, s2, iters, phi, (lly, llk, score), lam, nonzero, max_grad = best
    se = lambda a: a.std(ddof=1) / np.sqrt(len(a))
    r = dict(likelihood=lik, sigma2=s2, phi=phi, iters=iters, val_loglik_y=v, test_loglik_y=lly.mean(),
             test_loglik_y_se=se(lly), test_loglik_k=llk.mean(), test_loglik_k_se=se(llk),
             test_auroc=auroc(y[te], score))
    if prior == "laplace":
        r.update(lam=lam, nonzero=nonzero)
    if SOLVER == "lbfgs":
        r.update(solver="lbfgs", max_grad=max_grad)
    return r, lly


def write_csv(run, name, table):
    with open(os.path.join(run, name), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(table[-1]), restval="")
        wr.writeheader()
        wr.writerows(table)
    print(f"wrote {len(table)} rows to {os.path.join(run, name)}")


def table2(run, seeds, layers, tau, inputs=("s", "h", "s+h"), tag="", family=False, n_train=0):
    """E2: Bernoulli vs Binomial vs beta-binomial on s, h and s+h. Writes table2.csv
    (table2_tau9.csv etc. for other cuts) and table2_by_k.csv. The split is always
    stratified by the main cut TAU, so every tau is scored on the same test questions.
    family=True swaps the random split for family_splits (E5).
    E6: input 'hall' is the hidden states of all the layers side by side; n_train > 0 trains on a
    random n_train of the training questions (validation and test stay the same)."""
    rows, k, S = load_questions(run)
    y = (k <= tau).astype(float)
    H = {L: load_hidden(run, rows, L) for L in layers}
    all_inputs = [("s", "", S)] + [x for L in layers for x in (("h", L, H[L]), ("s+h", L, np.hstack([S, H[L]])))]
    all_inputs.append(("hall", "all", np.hstack([H[L] for L in layers])))
    out, by_k = [], []
    y_main = (k <= TAU).astype(float)
    splits = family_splits(rows, y_main, seeds[0]) if family else [("", s, *stratified_split(y_main, s)) for s in seeds]
    for held_out, seed, tr, va, te in splits:
        meta = dict(seed=seed, tau=tau, run=os.path.basename(os.path.normpath(run)))
        if family:
            meta.update(held_out=held_out, n_test=len(te))
        if n_train:                           # the same seed gives nested subsets: 600 is inside 1,200
            tr = np.sort(np.random.default_rng(seed).permutation(tr)[:n_train])
            meta.update(n_train=len(tr))
        for name, L, X in [x for x in all_inputs if x[0] in inputs]:
            X = standardise(X, tr)
            lly = {}
            for lik in ("bernoulli", "binomial", "betabinomial"):
                r, lly[lik] = run_rung(lik, X, k, y, tau, tr, va, te)
                d = lly[lik] - lly["bernoulli"]   # paired: same test questions
                out.append(dict(input=name, layer=L, **r, diff_vs_bern=d.mean(),
                                diff_se=d.std(ddof=1) / np.sqrt(len(d)), **meta)); show(out[-1])
                for j in range(T + 1):
                    m = k[te] == j
                    if m.sum() > 1:
                        by_k.append(dict(input=name, layer=L, likelihood=lik, k=j, n=int(m.sum()),
                                         test_loglik_y=lly[lik][m].mean(), diff_vs_bern=d[m].mean(),
                                         diff_se=d[m].std(ddof=1) / np.sqrt(m.sum()), **meta))
    suffix = ("" if tau == TAU else f"_tau{tau}") + tag
    write_csv(run, f"table2{suffix}.csv", out)
    write_csv(run, f"table2{suffix}_by_k.csv", by_k)


def table4(run, seeds, layer, tau):
    """E4 ablation: beta-binomial on h at one layer, Normal prior vs Laplace prior. Writes table4.csv.
    diff_vs_normal is paired on the same test questions; nonzero counts weights that are not exactly 0."""
    rows, k, S = load_questions(run)
    y = (k <= tau).astype(float)
    H = load_hidden(run, rows, layer)
    out = []
    for seed in seeds:
        tr, va, te = stratified_split((k <= TAU).astype(float), seed)
        X = standardise(H, tr)
        lly = {}
        for prior in ("normal", "laplace"):
            r, lly[prior] = run_rung("betabinomial", X, k, y, tau, tr, va, te, prior)
            d = lly[prior] - lly["normal"]
            out.append(dict(input="h", layer=layer, prior=prior, lam="", nonzero=X.shape[1]) | r | dict(
                diff_vs_normal=d.mean(), diff_se=d.std(ddof=1) / np.sqrt(len(d)), seed=seed, tau=tau,
                run=os.path.basename(os.path.normpath(run)))); show(out[-1])
    write_csv(run, "table4.csv", out)


def gradcheck_counts():
    """Hand gradients of the count losses against torch autograd."""
    g = torch.Generator().manual_seed(0)
    X = torch.randn(50, 7, generator=g, dtype=torch.float64)
    k = torch.randint(0, T + 1, (50,), generator=g).double()
    for lik in ("binomial", "betabinomial"):
        w = torch.randn(7, generator=g, dtype=torch.float64, requires_grad=True)
        b, rho = torch.tensor(0.3, dtype=torch.float64, requires_grad=True), torch.tensor(1.2, dtype=torch.float64, requires_grad=True)
        count_loss(w, b, rho, X, k, 0.5, lik).backward()
        gz, gr = count_grad(k, (X @ w + b).detach(), rho.detach(), lik)
        hand = [(X.T @ gz + w.detach() / 0.5) / 50, gz.sum() / 50, gr.sum() / 50]
        auto = [w.grad, b.grad, rho.grad if lik == "betabinomial" else torch.tensor(0.0, dtype=torch.float64)]
        err = max((h - a).abs().max().item() for h, a in zip(hand, auto))
        total = count_logpmf(torch.arange(T + 1, dtype=torch.float64), torch.tensor(0.4, dtype=torch.float64), rho.detach(), lik).exp().sum().item()
        print(f"{lik}: max |hand - autograd| = {err:.2e}, pmf sums to {total:.12f}  ->  {'OK' if err < 1e-9 and abs(total - 1) < 1e-9 else 'FAIL'}")
        assert err < 1e-9 and abs(total - 1) < 1e-9


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["gradcheck", "table1", "table2", "table4"])
    ap.add_argument("--run")
    ap.add_argument("--seeds", default="0", help="comma-separated split seeds")
    ap.add_argument("--layers", default="9,18,27")
    ap.add_argument("--tau", type=int, default=TAU, help="table2 only: the cut used for y")
    ap.add_argument("--surface_only", action="store_true", help="skip hidden states (fallback)")
    ap.add_argument("--inputs", default="s,h,s+h", help="table2 only: which input sets to run")
    ap.add_argument("--max_iter", type=int, default=MAX_ITER, help="step cap for every fit")
    ap.add_argument("--family", action="store_true", help="table2 only: leave-one-family-out split (E5)")
    ap.add_argument("--tag", default="", help="table2 only: added to the output file names")
    ap.add_argument("--solver", default="gd", choices=["gd", "lbfgs"], help="table2 only: lbfgs = E6 refit of all three rungs")
    ap.add_argument("--n_train", type=int, default=0, help="table2 only: train on this many of the training questions")
    a = ap.parse_args()
    MAX_ITER, SOLVER = a.max_iter, a.solver
    if a.command == "gradcheck":
        gradcheck()
        gradcheck_counts()
    elif a.command == "table2":
        table2(a.run, [int(s) for s in a.seeds.split(",")], [int(s) for s in a.layers.split(",")], a.tau, a.inputs.split(","), a.tag, a.family, a.n_train)
    elif a.command == "table4":
        table4(a.run, [int(s) for s in a.seeds.split(",")], int(a.layers.split(",")[-1]), a.tau)
    else:
        table1(a.run, [int(s) for s in a.seeds.split(",")], [int(s) for s in a.layers.split(",")], a.surface_only)
