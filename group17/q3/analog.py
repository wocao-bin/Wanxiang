"""Daily analogue calibration. Only NumPy and pandas are needed at inference."""
import numpy as np


def days(df, key):
    return df[key].to_numpy(dtype=float).reshape(-1, 96)


def length(ghi):
    return np.maximum(1, (ghi > 0).sum(axis=1))


def features(f, scale, temp, template_power=1.15):
    """Level, high frequency variation, departure from a smooth daylight curve."""
    lit = f > 0
    n = length(f)
    mean = f.sum(1) / n
    phase = (lit.cumsum(1) - .5) / n[:, None]
    shape = np.sin(np.pi * phase).clip(0) ** template_power * lit
    shape /= np.maximum(shape.sum(1) / n, .01)[:, None]
    err = f / np.maximum(mean[:, None], 1) - shape
    rough = np.diff(err, n=2, axis=1).std(1)
    return np.column_stack((mean / scale, np.log(.005 + rough),
                            np.log(.01 + err.std(1)), np.diff(temp, n=2, axis=1).std(1))), shape


def irradiance_index(ghi, scale):
    return ghi.sum(1) / length(ghi) / scale


def conversion(ghi, temp):
    x = np.ravel(ghi) / 1000
    return np.column_stack((x, x*x, x * (temp.ravel()-20) / 20))


def fit(train, template_power=1.15):
    # Estimate an upper reference level as a function of day length.
    groups = {s: d.sort_values('time') for s, d in train.groupby('site')}
    obs = np.vstack([days(d, 'lmd_ghi') for d in groups.values()])
    n = length(obs)
    u = obs.sum(1) / n
    grid = np.unique(n)
    envelope = np.polyfit(grid, [np.quantile(u[n == k], .9) for k in grid], 1)
    coef, library = {}, []
    for site, d in groups.items():
        g = days(d, 'lmd_ghi')
        z = conversion(g, days(d, 'lmd_temp'))
        coef[site] = np.linalg.lstsq(z, (d.power_mw/d.capacity_mw).to_numpy(),
                                     rcond=None)[0]
        f = days(d, 'nwp_ghi')
        scale = np.polyval(envelope, length(f)).clip(100)
        x, _ = features(f, scale, days(d, 'nwp_temp'), template_power)
        q = irradiance_index(g, scale)
        past = np.lib.stride_tricks.sliding_window_view(q, 8)
        # Each record uses only the preceding seven days as historical features.
        library.append(np.column_stack((x[7:], past[:, -2], past[:, :7].mean(1), q[7:])))
    return envelope, coef, np.vstack(library)


def estimate(models, history, forecast, mode='full', template_power=1.15,
             residual_weight=.45, history_width_scale=1.0):
    envelope, coef, library = models
    f = days(forecast, 'nwp_ghi')
    scale = np.polyval(envelope, length(f)).clip(100)
    x, shape = features(f, scale, days(forecast, 'nwp_temp'), template_power)
    g = days(history, 'lmd_ghi')
    q = irradiance_index(g, np.polyval(envelope, length(g)).clip(100))
    query = np.r_[x[0], q[-1], q.mean()]
    widths = np.array([.10, .55, .65, .04, .18, .5])
    widths[4:] *= history_width_scale
    dim = {'level': 1, 'forecast': 4, 'yesterday': 5, 'full': 6}[mode]
    distance = np.sum(((library[:, :dim]-query[:dim])/widths[:dim])**2, axis=1)
    w = np.exp(-.5 * (distance - distance.min()))
    order = library[:, -1].argsort()
    median = library[order[np.searchsorted(w[order].cumsum(), .5*w.sum())], -1]
    # Keep some intraday forecast variation around the calibrated profile.
    level = x[0, 0]
    ghi = scale[0] * median * shape + residual_weight * (f - scale[0]*level*shape)
    z = conversion(ghi.clip(0), days(forecast, 'nwp_temp'))
    ratio = z @ coef[forecast.site.iloc[0]]
    return np.clip(ratio, 0, 1) * forecast.capacity_mw.to_numpy()


def predict(models, history, forecast):
    return estimate(models, history, forecast)

