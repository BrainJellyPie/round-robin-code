"""Ten known laws of physics, engineering, pharmacology, biochemistry, and climate science (Supplementary Table 15).
Borehole, circuit, piston, wing, robot arm, cantilever, and spill follow the Virtual Library of Simulation Experiments
(Surjanovic and Bingham), and evapotranspiration follows FAO-56 (Penman-Monteith)."""
import numpy as np

P = np.pi


def borehole(x):
    rw, r, Tu, Hu, Tl, Hl, L, K = x.T
    a = np.log(r / rw)
    return 2 * P * Tu * (Hu - Hl) / (a * (1 + 2 * L * Tu / (a * rw ** 2 * K) + Tu / Tl))


def otl(x):
    b1, b2, f, c1, c2, B = x.T
    v = 12 * b2 / (b1 + b2)
    q = B * (c2 + 9)
    return (v + 0.74) * q / (q + f) + 11.35 * f / (q + f) + 0.74 * f * q / ((q + f) * c1)


def piston(x):
    M, S, V, k, Pa, Ta, T0 = x.T
    A = Pa * S + 19.62 * M - k * V / S
    v = S / (2 * k) * (np.sqrt(A ** 2 + 4 * k * Pa * V / T0 * Ta) - A)
    return 2 * P * np.sqrt(M / (k + S ** 2 * Pa * V / T0 * Ta / v ** 2))


def wing(x):
    S, W, A, L, q, l, t, N, D, p = x.T
    L = L * P / 180
    return 0.036 * S ** 0.758 * W ** 0.0035 * (A / np.cos(L) ** 2) ** 0.6 * q ** 0.006 * l ** 0.04 * (100 * t / np.cos(L)) ** -0.3 * (N * D) ** 0.49 + S * p


def robot(x):
    t, l = x[:, :4], x[:, 4:]
    a = np.cumsum(t, 1)
    return np.hypot((l * np.cos(a)).sum(1), (l * np.sin(a)).sum(1))


def drug(x):
    """Plasma concentration after an oral dose, one-compartment model with first-order absorption (mg per litre)."""
    D, F, ka, CL, V, t = x.T
    ke = CL / V
    return F * D * ka / (V * (ka - ke)) * (np.exp(-ke * t) - np.exp(-ka * t))


def enzyme(x):
    """Michaelis-Menten rate with a competitive inhibitor."""
    Vm, S, Km, I, Ki = x.T
    return Vm * S / (Km * (1 + I / Ki) + S)


def cantilever(x):
    R, E, X, Y, w, t = x.T
    return 4 * 100.0 ** 3 / (E * w * t) * np.sqrt((Y / t ** 2) ** 2 + (X / w ** 2) ** 2)


def spill(x):
    M, D, L, tau = x.T
    s, t = 1.0, 40.0
    o = M / np.sqrt(D * t) * np.exp(-s ** 2 / (4 * D * t))
    return o + np.where(t > tau, M / np.sqrt(D * np.maximum(t - tau, 1e-9)) * np.exp(-(s - L) ** 2 / (4 * D * np.maximum(t - tau, 1e-9))), 0) / 1.0


def penman(x):
    """Reference evapotranspiration, FAO-56 Penman-Monteith (mm per day)."""
    T, Rn, u, rh = x.T
    es = 0.6108 * np.exp(17.27 * T / (T + 237.3))
    ea = es * rh / 100
    D = 4098 * es / (T + 237.3) ** 2
    g = 0.0665
    return (0.408 * D * Rn + g * 900 / (T + 273) * u * (es - ea)) / (D + g * (1 + 0.34 * u))


LAWS = {
    "Borehole flow": (borehole, ["borehole radius", "influence radius", "upper transmissivity", "upper head", "lower transmissivity", "lower head", "length", "conductivity"],
                      [(0.05, 0.15), (100, 50000), (63070, 115600), (990, 1110), (63.1, 116), (700, 820), (1120, 1680), (9855, 12045)]),
    "Push-pull circuit": (otl, ["Rb1", "Rb2", "Rf", "Rc1", "Rc2", "gain"], [(50, 150), (25, 70), (0.5, 3), (1.2, 2.5), (0.25, 1.2), (50, 300)]),
    "Piston cycle time": (piston, ["mass", "surface area", "gas volume", "spring constant", "pressure", "ambient temperature", "gas temperature"],
                          [(30, 60), (0.005, 0.020), (0.002, 0.010), (1000, 5000), (90000, 110000), (290, 296), (340, 360)]),
    "Aircraft wing weight": (wing, ["wing area", "fuel weight", "aspect ratio", "sweep", "dynamic pressure", "taper", "thickness", "load factor", "design weight", "paint weight"],
                             [(150, 200), (220, 300), (6, 10), (-10, 10), (16, 45), (0.5, 1), (0.08, 0.18), (2.5, 6), (1700, 2500), (0.025, 0.08)]),
    "Robot arm reach": (robot, [f"angle {i}" for i in range(1, 5)] + [f"segment {i}" for i in range(1, 5)], [(0, 2 * P)] * 4 + [(0, 1)] * 4),
    "Oral drug concentration": (drug, ["dose", "bioavailability", "absorption rate", "clearance", "volume", "time"], [(50, 500), (0.4, 1.0), (1.0, 3.0), (2, 15), (20, 60), (0.25, 12)]),
    "Cantilever deflection": (cantilever, ["yield stress", "elastic modulus", "horizontal load", "vertical load", "width", "thickness"],
                              [(36000, 44000), (2.0e7, 3.8e7), (300, 700), (700, 1300), (2, 4), (2, 4)]),
    "Chemical spill": (spill, ["spill mass", "diffusion rate", "second location", "second time"], [(7, 13), (0.02, 0.12), (0.01, 3), (30.01, 30.295)]),
    "Evapotranspiration": (penman, ["air temperature", "net radiation", "wind speed", "relative humidity"], [(5, 38), (3, 22), (0.5, 7), (20, 95)]),
    "Enzyme kinetics": (enzyme, ["maximum rate", "substrate", "Michaelis constant", "inhibitor", "inhibition constant"], [(50, 150), (0.1, 20), (0.5, 8), (0, 20), (1, 10)]),
}


def make_law(name, s, n=700, noise=None):
    """One sample from a known law: standardized inputs, noisy outcome, and law."""
    f, names, rg = LAWS[name]
    rng = np.random.default_rng([s, list(LAWS).index(name), 31])
    lo, hi = np.array(rg, float).T
    # correlated inputs from a Gaussian copula with a random correlation matrix
    d = len(lo)
    A = rng.normal(size=(d, d + 2))
    R = A @ A.T
    R /= np.sqrt(np.outer(np.diag(R), np.diag(R)))
    from scipy.stats import norm
    U = norm.cdf(rng.multivariate_normal(np.zeros(d), 0.5 * R + 0.5 * np.eye(d), n))
    X = lo + U * (hi - lo)
    m, sd = X.mean(0), X.std(0)
    g = lambda Z: f(np.clip(Z * sd + m, lo, hi))
    Z = (X - m) / sd
    y = g(Z)
    r = float(np.exp(rng.uniform(np.log(0.4), np.log(1.4)))) if noise is None else noise
    y = y + rng.normal(size=n) * r * y.std()
    return dict(X=Z, y=y, f=g, name=name, names=names, noise=r, active=np.arange(d), scale=(m, sd))
