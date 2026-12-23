"""Three-state conditional median for the course's simulated PV data.

All fitted quantities come from the supplied training frame. The shape,
logit bounds and AR persistence are fixed modelling choices for this dataset.
Check forecast consistency on the current day before applying the model.
No file access, clock dependence, mutable inference state or stochastic training.
"""
import numpy as np


def _days(frame, key):
    return frame[key].to_numpy(dtype=float).reshape(-1, 96)


def _solve(design, response):
    # Small simultaneous normal equations, one system per day.
    xt = design.transpose(0, 2, 1)
    gram = xt @ design + 1e-10 * np.eye(design.shape[-1])
    return np.linalg.solve(gram, xt @ response[:, :, None])[:, :, 0]


def _geometry(frame, flexible=False):
    """Separate daylight geometry and the common variation in the two forecasts."""
    f, temp = (_days(frame, col) for col in ('nwp_ghi', 'nwp_temp'))
    j = np.arange(96)[None, :]
    lit = f > 0
    width = np.maximum(1., lit.sum(1)[:, None] * .5)
    center = lit.argmax(1)[:, None] + width - .5
    e = temp - 5 * np.sin((j - 32) * np.pi / 48)
    e -= e.mean(1, keepdims=True)
    # Variable projection: re-estimate level and slope at each geometry step.
    if flexible:
        sin, cos = np.sin(j * np.pi / 48), np.cos(j * np.pi / 48)
    steps = 7 if flexible else 6
    for step in range(steps):
        angle = (j - center) * (np.pi / 2) / width
        h = np.cos(angle).clip(0) * lit
        shape = h ** 1.18
        terms = [shape, shape * e]
        if flexible:
            terms.extend([shape * sin, shape * cos])
        design = np.stack(terms, 2)
        level, slope, *extra = _solve(design, f).T
        term = e
        if flexible:
            den = np.where(abs(slope) < .001, .001, slope)[:, None]
            term = e + (extra[0][:, None]*sin + extra[1][:, None]*cos) / den
        if step == steps - 1:
            break
        amp = level[:, None] + slope[:, None] * term
        dc = 1.18 * h ** .18 * np.sin(angle) * (np.pi / 2) / width * amp
        derivatives = np.stack([dc, dc * angle * 2 / np.pi], 2)
        jacobian = np.concatenate([design, derivatives], axis=2)
        shift = _solve(jacobian, f - amp * shape)[:, -2:].clip(-.75, .75)
        center += shift[:, :1]
        width = (width + shift[:, 1:]).clip(1, 48)
    return 2 * width[:, 0], shape, level, slope, term


def _logit(x, lower, upper):
    return np.log((x - lower).clip(.002) / (upper - x).clip(.002))


def _forecast(geometry):
    _, _, level, slope, e = geometry
    x = level[:, None] / slope[:, None].clip(1) + e
    z = _logit(x, .57, 3.57)
    daily = z.mean(axis=1)
    innovation = z[:, 1:] - .93 * z[:, :-1]
    features = np.column_stack([daily, np.log(innovation.std(1).clip(.001))])
    design = np.stack([np.ones_like(z), daily[:, None] + 0 * z,
                       z - daily[:, None]], axis=2)
    return features, design


def _audit_day(frame, geo, line):
    """One day only. Return original features exactly on coherent forecasts."""
    f = _days(frame, 'nwp_ghi')
    duration, h, a, b, e = geo
    residual = f - h * (a[:, None] + b[:, None] * e)
    if np.max(np.abs(residual)) < .01 or (f > 0).sum() < 8:
        return geo, _forecast(geo)
    # A changed daily temperature cycle can be separated from cloud variation.
    flexible = _geometry(frame, flexible=True)
    _, hh, aa, bb, ee = flexible
    err = f - hh * (aa[:, None] + bb[:, None] * ee)
    if bb[0] > 1 and np.linalg.norm(err) < .1 * np.linalg.norm(residual):
        return flexible, _forecast(flexible)

    # Noisy temperature: regress H*e on H and F/ref. Shrink inverse slope
    # toward one using the roughly 5% spread seen in clean training inputs.
    ref = np.polyval(line, duration[0]).clip(50)
    y = f / ref
    total = max(np.sum(h*h), .001)
    u = y - h * np.sum(h*y) / total
    noise = np.linalg.norm(residual / ref) / np.sqrt(total)
    temperature = _days(frame, 'nwp_temp')
    for dp in (0, 1, 2, 3):
        if np.max(np.abs(temperature - temperature.round(dp))) < 1e-8:
            noise = max(noise, 10.**(-dp) / np.sqrt(12))
            break
    penalty = max(1e-10, (noise / .05)**2)
    denom = np.sum(u*u) + penalty
    inv = (np.sum(u*h*e) + penalty) / denom
    level = np.sum((inv*y - h*e)*h) / total
    x = np.where(h > .15, inv*y/h.clip(.15), level + e)
    z = _logit(x, .57, 3.57)
    daily = z.mean(1).clip(-4, 4)

    # Logit magnifies rounding near its bounds. Propagate temperature and
    # slope uncertainty to discount unreliable log-volatility estimates.
    vol = (z[:, 1:] - .93*z[:, :-1]).std(1).clip(.12, .28)
    left, right = max(level-.57, .01), max(3.57-level, .01)
    temp_err = noise * (1/left + 1/right)
    scale_err = abs(1/left - 1/right) * level * .05 * np.sqrt(penalty/denom)
    w = 1 / (1 + (temp_err/.10)**2 + (scale_err/.15)**2)
    logvol = w * np.log(vol) + (1-w) * np.log(.16)
    design = np.stack([np.ones_like(z), daily[:, None] + 0*z,
                       z - z.mean(1, keepdims=True)], 2)
    return geo, (np.column_stack([daily, logvol]), design)



def _observed(frame, geometry, line):
    """Labels are observable proxies, never assumed to be the true HMM states."""
    duration, shape = geometry[:2]
    ref = np.polyval(line, duration).clip(50)[:, None]
    ratio = _days(frame, 'lmd_ghi') / (ref * shape).clip(1)
    target = _logit(ratio, .50, 3.60)
    mask = shape > .15
    w = (mask[:, 1:] & mask[:, :-1]).astype(float)
    w /= w.sum(1, keepdims=True).clip(1)
    innovation = target[:, 1:] - .90 * target[:, :-1]
    centered = innovation - (w * innovation).sum(1, keepdims=True)
    volatility = np.sqrt((w * centered ** 2).sum(1))
    mean = (shape * target).sum(1) / shape.sum(1).clip(1)
    state = np.where(volatility > .47, 1, np.where(mean > .6, 2, 0))
    return state, target, mask


def _conversion(ghi, temperature):
    x = ghi.ravel() / 1000
    return np.column_stack([x, x * x, x * (temperature.ravel() - 20) / 20])


def fit(train):
    groups = {site: g.sort_values('time') for site, g in train.groupby('site')}
    data = [(g, _geometry(g)) for g in groups.values()]
    durations = np.concatenate([geo[0] for _, geo in data])
    slopes = np.concatenate([geo[3] for _, geo in data])
    line = np.polyfit(durations, slopes, 1)
    power = {}
    for site, g in groups.items():
        design = _conversion(_days(g, 'lmd_ghi'), _days(g, 'lmd_temp'))
        power[site] = np.linalg.lstsq(design, (g.power_mw / g.capacity_mw).to_numpy(),
                                      rcond=None)[0]
    trans = np.full((3, 3), 2.)
    records = []
    for g, geo in data:
        state, target, mask = _observed(g, geo, line)
        np.add.at(trans, (state[:-1], state[1:]), 1)
        records.append((state, target, mask, *_forecast(geo)))
    state, target, mask, features, design = [np.concatenate(x) for x in zip(*records)]
    prior = (np.bincount(state, minlength=3) + 2) / (len(state) + 6)
    trans /= trans.sum(1, keepdims=True)
    emission, regressions, scales = [], [], []
    for k in range(3):
        idx = state == k
        if idx.sum() < 5:
            idx = np.ones_like(idx, dtype=bool)
        x = features[idx]
        center = x.mean(0)
        cov = np.cov(x.T)
        # Shrink the off-diagonal element for the shorter initial folds.
        cov = .35 * cov + .65 * np.diag(cov.diagonal()) + np.eye(2) * 1e-7
        emission.append((center, np.linalg.inv(cov), np.linalg.slogdet(cov)[1]))
        usable = idx[:, None] & mask
        y = target[usable]
        coef = np.linalg.lstsq(design[usable], y, rcond=None)[0]
        regressions.append(coef)
        scales.append(max(.05, (y - design[usable] @ coef).std()))
    return line, power, trans, prior, emission, np.array(regressions).T, np.array(scales)


def _mixture_median(mu, sigma, weights):
    # Bisection for the median of a Gaussian mixture. Tanh approximation to Phi.
    low, high = -8., 8.
    for _ in range(22):
        mid = (low + high) / 2
        z = (mid - mu) / sigma
        signed_cdf = np.tanh(.79788456 * (z + .044715 * z ** 3)) @ weights
        low = np.where(signed_cdf[:, None] < 0, mid, low)
        high = np.where(signed_cdf[:, None] < 0, high, mid)
    return ((low + high) / 2).ravel()


def estimate(models, history, forecast, use_history=True, use_local=True, use_vol=True):
    """Same trained model for the official prediction and the reported ablations."""
    line, power, trans, prior, emission, coef, sigma = models
    geo = _geometry(forecast)
    geo, (features, design) = _audit_day(forecast, geo, line)
    duration, shape = geo[:2]
    if use_history:
        last = history.iloc[-96:]
        state = _observed(last, _geometry(last), line)[0][0]
        prior = trans[state]
    scores = []
    for k, (center, precision, logdet) in enumerate(emission):
        d = features[0] - center
        if use_vol:
            score = d @ precision @ d + logdet
        else:
            variance = np.linalg.inv(precision)[0, 0]
            score = d[0] ** 2 / variance + np.log(variance)
        scores.append(np.log(prior[k]) - .5 * score)
    weights = np.exp(np.asarray(scores) - max(scores))
    weights /= weights.sum()
    if not use_local:
        design[:, :, 2] = 0
    median = _mixture_median(design[0] @ coef, sigma, weights)
    ghi = shape[0] * np.polyval(line, duration[0]).clip(50) * (.50 + 3.10 / (1 + np.exp(-median)))
    site = forecast.site.iloc[0]
    ratio = _conversion(ghi, _days(forecast, 'nwp_temp')) @ power[site]
    return ratio.clip(0, 1) * forecast.capacity_mw.to_numpy()


def predict(models, history, forecast):
    return estimate(models, history, forecast)

