"""Build a balanced, real Kepler data set -> data/kepler_balanced.npz

Picks N confirmed planets and N false positives from the NASA cumulative table
(one KOI per host star, so no star can be on both sides of a split), downloads
the light curves from NASA's public S3 mirror and saves the prepared views.
Raw curves are cached in data/cache, so the script can be stopped and rerun.

    python src/build_dataset.py --per-class 300 --quarters 10
"""
import argparse, io, os, re, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from transit_views import centroid_scalars, detrend, diagnostic_views, phase_fold, signal_scalars, star_scalars

TAP = 'https://exoplanetarchive.ipac.caltech.edu/TAP/sync'
S3 = 'https://stpubdata.s3.us-east-1.amazonaws.com/'
COLS = 'kepoi_name,kepid,koi_disposition,koi_period,koi_time0bk,koi_duration,koi_depth,koi_model_snr'


STARS = 'https://exoplanetarchive.ipac.caltech.edu/cgi-bin/nstedAPI/nph-nstedAPI'


def add_star_properties(df, cache='data/star_properties.csv'):
    """Star radius and temperature, all from one catalogue (Kepler DR25).

    The KOI table's own values are not used: it mixes catalogues, and the older one and
    the Sun-like placeholders occur only for false positives, which would give the
    answer away."""
    cols = ['kepid', 'radius', 'teff', 'prov_sec']
    have = pd.read_csv(cache) if os.path.exists(cache) else pd.DataFrame(columns=cols)
    ids = sorted(set(df.kepid) - set(have.kepid))
    def fetch(chunk):
        text = _get(STARS, params={'table': 'q1_q17_dr25_stellar', 'select': ','.join(cols), 'format': 'csv',
                                   'where': f"kepid in ({','.join(map(str, chunk))})"}).text
        got = pd.read_csv(io.StringIO(text))
        if list(got.columns) != cols:                   # the service reports errors as plain text
            raise RuntimeError(f'DR25 star catalogue: {text[:200]}')
        got = got[pd.to_numeric(got.kepid, errors='coerce').notna()]      # drop the status line
        return got.astype({'kepid': int, 'radius': float, 'teff': float})
    if ids:
        with ThreadPoolExecutor(4) as ex:
            have = pd.concat([d for d in [have, *ex.map(fetch, [ids[i:i + 300] for i in range(0, len(ids), 300)])] if len(d)])
        os.makedirs(os.path.dirname(cache) or '.', exist_ok=True)
        have.to_csv(cache + '.tmp', index=False); os.replace(cache + '.tmp', cache)
    return df.merge(have.drop_duplicates('kepid'), on='kepid', how='left')


def fetch_table(firm_only=True):
    """NASA's KOI table, with the same cuts for both classes: enough transits for an
    odd/even test, clear signal. firm_only=False returns every usable KOI."""
    df = pd.read_csv(io.StringIO(_get(TAP, params={'query': f'select {COLS} from cumulative', 'format': 'csv'}).text))
    df = df.dropna(subset=['koi_period', 'koi_time0bk', 'koi_duration'])
    if not firm_only:                                   # unknown star: assume Sun-like
        return add_star_properties(df).fillna({'radius': 1.0, 'teff': 5780.0})
    df = df.dropna()
    df = df[df.koi_period.between(0.5, 100) & (df.koi_model_snr >= 10)
            & (df.koi_duration / 24 < 0.2 * df.koi_period)]
    df = add_star_properties(df[df.koi_disposition.isin(['CONFIRMED', 'FALSE POSITIVE'])])
    # placeholder stars are all false positives: leave them out rather than leak the label
    return df[df.radius.notna() & df.teff.notna() & (df.prov_sec != 'Solar')]


def select_targets(per_class, seed=0):
    df = fetch_table().sample(frac=1, random_state=seed).drop_duplicates('kepid')
    return pd.concat([g.head(per_class) for _, g in df.groupby('koi_disposition')])


def _get(url, **kw):
    for attempt in range(8):              # rides out about 1.5 minutes offline
        try:
            r = requests.get(url, timeout=40, **kw)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == 7:
                raise
            time.sleep(min(2 ** attempt, 20))


def _save(path, **arrays):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path + '.tmp.npz', **arrays)
    os.replace(path + '.tmp.npz', path)                 # never leave a half-written file


def download_star(kepid, quarters, cache, progress=None):
    """Fetch a star once; cache its brightness (cache/) and centroid (cache_centroid/).
    progress(done, total, times, brightness) is called before each file and after the last one."""
    k = f'{int(kepid):09d}'
    listing = _get(S3, params={'list-type': 2, 'prefix': f'kepler/public/lightcurves/{k[:4]}/{k}/'}).text
    keys = sorted(re.findall(r'<Key>([^<]+_llc\.fits)</Key>', listing))[-quarters:]
    ts, fs, cs = [], [], []
    for i, key in enumerate(keys):
        if progress:
            progress(i, len(keys), ts, fs)
        with fits.open(io.BytesIO(_get(S3 + key).content)) as h:
            d = h[1].data
            t, f = d['TIME'].astype(float), d['PDCSAP_FLUX'].astype(float)
            good = np.isfinite(t) & (d['SAP_QUALITY'] == 0)
            # centroid minus the spacecraft's own pointing drift
            xy = np.stack([d['MOM_CENTR1'] - d['POS_CORR1'], d['MOM_CENTR2'] - d['POS_CORR2']]).astype(float)
        ok = good & np.isfinite(f)
        if ok.sum() > 100:
            ts.append(t[ok]); fs.append(f[ok] / np.median(f[ok]))
        ok = good & np.isfinite(xy).all(0)
        if ok.sum() > 100:
            c = xy[:, ok]
            cs.append(np.vstack([t[ok], c - np.median(c, axis=1, keepdims=True), np.full(ok.sum(), i)]))
    if not ts:
        raise ValueError('no usable quarters')
    if progress:
        progress(len(keys), len(keys), ts, fs)
    t, f = np.concatenate(ts), np.concatenate(fs)
    keep = f < 1 + 5 * f.std()                          # clip upward spikes only
    c = np.hstack(cs) if cs else np.zeros((4, 0))
    _save(f'{cache}_centroid/{int(kepid)}.npz', t=c[0], xy=c[1:3].astype(np.float32), q=c[3].astype(np.int8))
    _save(f'{cache}/{int(kepid)}.npz', t=t[keep], f=f[keep].astype(np.float32))


def prepare(row, quarters, cache, progress=None):
    """-> folded curve (2000,), diagnostic views (4, 101), scalars (8,):
    log depth, log period, log duration, centroid-shift significance and size,
    log star radius, star temperature, log object size."""
    paths = f'{cache}/{int(row.kepid)}.npz', f'{cache}_centroid/{int(row.kepid)}.npz'
    if not all(map(os.path.exists, paths)):
        download_star(row.kepid, quarters, cache, progress)
    with np.load(paths[0]) as z:
        t, f = z['t'], z['f'].astype(float)
    with np.load(paths[1]) as z:
        cen = z['t'], z['xy'].astype(float), z['q']
    dur, period, t0 = row.koi_duration / 24, row.koi_period, row.koi_time0bk
    f = detrend(t, f, period, t0, dur)
    views, depth = diagnostic_views(t, f, period, t0, dur, return_depth=True)
    return (phase_fold(t, f, period, t0)[1].astype(np.float32), views,
            np.concatenate([signal_scalars(depth, period, dur), centroid_scalars(*cen, period, t0, dur, depth),
                            star_scalars(row.radius, row.teff, depth)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--per-class', type=int, default=300)
    ap.add_argument('--quarters', type=int, default=10)
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--out', default='data/kepler_balanced.npz')
    a = ap.parse_args()
    cache = os.path.join(os.path.dirname(a.out) or '.', f'raw_q{a.quarters}')
    os.makedirs(cache, exist_ok=True)
    targets = select_targets(a.per_class).sample(frac=1, random_state=1)   # mix the classes
    done, t0 = {}, time.time()
    with ThreadPoolExecutor(a.threads) as ex:
        jobs = {ex.submit(prepare, r, a.quarters, cache): r for r in targets.itertuples()}
        for n, j in enumerate(as_completed(jobs), 1):
            r = jobs[j]
            try:
                done[r.kepoi_name] = j.result()
            except Exception as e:
                print(f'SKIP {r.kepoi_name}: {type(e).__name__} {e}', flush=True)
            if n % 100 == 0:
                print(f'{n}/{len(jobs)}  {time.time() - t0:.0f}s', flush=True)
    ok = targets[targets.kepoi_name.isin(done)]
    if len(ok) < 0.95 * len(targets):
        raise SystemExit(f'Only {len(ok)} of {len(targets)} stars downloaded (network problem?). Nothing saved; '
                         'finished stars are cached, so run the same command again.')
    np.savez_compressed(
        a.out, ids=ok.kepoi_name.values.astype(str), kepid=ok.kepid.values.astype(int),
        y=(ok.koi_disposition == 'CONFIRMED').astype(int).values,
        durfrac=(ok.koi_duration / 24 / ok.koi_period).values,
        flux=np.stack([done[i][0] for i in ok.kepoi_name]),
        views=np.stack([done[i][1] for i in ok.kepoi_name]),
        scalars=np.stack([done[i][2] for i in ok.kepoi_name]))
    print(f'saved {a.out}: {len(ok)} stars, {ok.koi_disposition.value_counts().to_dict()}')


if __name__ == '__main__':
    main()
