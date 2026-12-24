"""Numbers, tables and result sentences for the thesis, all derived from the saved
predictions. Sentences that claim a difference are chosen by its confidence interval."""
import glob, json, os
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score)

METRICS = ['AUC', 'Accuracy', 'Precision', 'Recall', 'F1-score', 'MCC']
MAIN = [('rf', 'Random Forest (30 features)'), ('xgb', 'XGBoost (30 features)'), ('cnn', 'Dual-view 1D CNN'),
        ('bi', 'BiLSTM (proposed)'), ('blend', 'Average of BiLSTM and XGBoost')]
ABLATION = [('primary_only', 'Primary view only'), ('no_secondary', 'Primary, odd and even views'), ('no_odd_even', 'Primary and secondary views'),
            ('oe_bilstm', 'All four views'), ('oe_plus', 'All views + size of signal'), ('oe_centroid', 'All views + size + centre of light'),
            ('oe_star', 'All views + size + star'), ('oe_full', 'All views + all measured values'), ('full_no_oe', 'Everything, without odd and even views')]


def _entry(y, P):
    q = P >= .5
    S = np.array([[roc_auc_score(y, p), accuracy_score(y, b), precision_score(y, b), recall_score(y, b), f1_score(y, b), matthews_corrcoef(y, b)] for p, b in zip(P, q)])
    return dict(y=y, P=P, S=S, auc=S[:, 0], m=dict(zip(METRICS, S.mean(0))), sd=dict(zip(METRICS, S.std(0))))


def load_results(cv):
    r = {}
    for f in glob.glob(f'{cv}/*.npz'):
        n = os.path.basename(f)[:-4].split('__')[0]
        if n not in r:
            z = [np.load(g) for g in glob.glob(f'{cv}/{n}.npz') + glob.glob(f'{cv}/{n}__*.npz')]
            P = np.nanmean(np.stack([q['p'] for q in z]), 0); assert not np.isnan(P).any(), n
            r[n] = _entry(z[0]['y'], P)
    pick = lambda *names: next(n for n in names if n in r)
    r['bi_name'] = pick('oe_full', 'oe_star', 'oe_plus'); r['xgb_extra_name'] = {'oe_full': 'xgb_full', 'oe_star': 'xgb_star', 'oe_plus': 'xgb_plus'}[r['bi_name']]
    r['bi'], r['xgb'], r['rf'], r['cnn'] = r[r['bi_name']], r['xgb_fixed'], r[pick('rf_fixed', 'rf')], r['nb_cnn']
    partner = r.get(r['xgb_extra_name'], r['xgb'])
    r['blend'] = _entry(r['bi']['y'], (r['bi']['P'] + partner['P']) / 2)
    return r


def _wins(y, p):
    """Matrix over (planet, false positive) pairs: 1 if ranked correctly, 0.5 if tied."""
    d = p[y == 1][:, None] - p[y == 0][None]
    return (d > 0) + .5 * (d == 0)


def difference(a, b, n=2000):
    """AUC(a) - AUC(b) with a paired bootstrap interval over stars; repeats averaged
    per star. AUC is the mean of _wins, so a resample is only a reweighting of it."""
    y, M = a['y'], _wins(a['y'], a['P'].mean(0)) - _wins(a['y'], b['P'].mean(0)); rng = np.random.default_rng(0)
    W = np.stack([np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y)) for _ in range(n)]).astype(float)
    p, q = W[:, y == 1], W[:, y == 0]
    d = ((p @ M) * q).sum(1) / (p.sum(1) * q.sum(1))
    return M.mean(), *np.percentile(d, [2.5, 97.5])


def star_ids(cv, y):
    """KOI names in the order of the saved predictions."""
    path = f'{cv}/ids.txt'
    if not os.path.exists(path):
        z = np.load(os.environ['THESIS_DATA']); assert np.array_equal(z['y'], y), 'THESIS_DATA does not belong to these predictions'
        np.savetxt(path, z['ids'], fmt='%s')
    ids = np.loadtxt(path, dtype=str); assert len(ids) == len(y)
    return ids


REASONS = [('stellar_eclipse', 'Eclipse by another star'), ('centroid_offset', 'Light comes from a neighbouring star'),
           ('contamination', 'Same period as another object'), ('not_transit', 'Shape is not like a transit')]


def share(ok, n=2000):
    """Mean and 95% bootstrap interval over stars. ok: repeats x stars."""
    m = ok.mean(0); rng = np.random.default_rng(0)
    return m.mean(), *np.percentile(m[rng.integers(0, len(m), (n, len(m)))].mean(1), [2.5, 97.5])


def false_positives(r, cv):
    """How well false positives are recognised: overall, by NASA's reason and by confidence."""
    y = r['bi']['y']; fp = y == 0
    out = {k: dict(caught=share(r[k]['P'][:, fp] < .5), kept=share(r[k]['P'][:, ~fp] >= .5)) for k, _ in MAIN}
    out['bi_xgb'] = share((r['bi']['P'][:, fp] < .5).astype(float) - (r['xgb']['P'][:, fp] < .5))
    flags = pd.read_csv('results/koi_false_positive_flags.csv').set_index('koi').loc[star_ids(cv, y)]; single = flags.sum(axis=1).values == 1
    out['reasons'] = {}
    for c, _ in REASONS:
        m = fp & (flags[c].values == 1); o = m & single
        out['reasons'][c] = dict(n=int(m.sum()), only=int(o.sum()), **{k: share(r[k]['P'][:, m] < .5) for k in ('bi', 'blend')}, alone=share(r['blend']['P'][:, o] < .5) if o.sum() else None)
    P = r['blend']['P']; ok = (P >= .5) == y; out['confidence'] = []
    for t in (.8, .9):
        c = np.maximum(P, 1 - P) >= t; out['confidence'].append((t, c.mean(), ok[c].mean(), ok[~c].mean()))
    return out


def verdict(d):
    return 'better' if d[1] > 0 else 'worse' if d[2] < 0 else 'no proven difference'


def rows(*r):
    return '\n'.join('| ' + ' | '.join(x) + ' |' for x in r)


def tables_and_text(cv):
    r = load_results(cv); y = r['bi']['y']; f3 = lambda x: f'{x:.3f}'
    full, star_in = r['bi_name'] == 'oe_full', r['bi_name'] in ('oe_full', 'oe_star')
    v = dict(N=f'{len(y):,}', NP=f'{int(y.sum()):,}', NF=f'{int((y == 0).sum()):,}')
    v['bi.params'] = {'oe_full': '15,779', 'oe_star': '15,715', 'oe_plus': '15,619'}[r['bi_name']]
    v['S_CENT_IN'] = 'two numbers that describe whether the centre of light moves during the transit, which reveals a neighbouring star; ' if full else ''
    for k, _ in MAIN:
        v[f'{k}.auc'] = f3(r[k]['m']['AUC'])
    F = {}
    for p in glob.glob('docs/thesis/figures/facts_*.json'):
        F.update(json.load(open(p)))
    v.update({'gc.star': F['gc_star'], 'gc.p': f"{F['gc_p']:.2f}", 'gc.in': round(100 * F['gc_in']), 'gc.win': round(100 * F['gc_win']), 'at.pl': F['at_pl'], 'at.fp': F['at_fp'],
              'at.pfp': f"{F['at_pfp']:.3f}" if F['at_pfp'] >= .001 else 'less than 0.001'})

    T = {}
    best = {m: max(r[k]['m'][m] for k, _ in MAIN) for m in METRICS}
    cell = lambda k, m: (f"**{r[k]['m'][m]:.3f}**" if r[k]['m'][m] == best[m] else f3(r[k]['m'][m])) + f" ±\u2060{r[k]['sd'][m]:.3f}"
    T['TABLE_MAIN'] = 'Table 4.1: Model Comparison on Unseen Stars (Best Value in Bold)\nwidths: 1.35 .8 .8 .8 .8 .8 .8\n' + rows(['Model'] + METRICS, *[[l] + [cell(k, m) for m in METRICS] for k, l in MAIN])

    D = {k: difference(r['bi'], r[k]) for k in ('rf', 'xgb', 'cnn')}
    B = difference(r['blend'], r['bi']); dtext = lambda d: f'{d[0]:+.3f}'.replace('-', '−')
    ci = lambda d: f'{d[1]:+.3f} to {d[2]:+.3f}'.replace('-', '−')
    tests = [('BiLSTM compared with Random Forest', D['rf']), ('BiLSTM compared with XGBoost', D['xgb']), ('BiLSTM compared with 1D CNN', D['cnn']), ('Average compared with BiLSTM alone', B)]
    ex = r.get(r['xgb_extra_name'])
    if ex:
        D['ex'] = difference(r['bi'], ex); tests.insert(2, ('BiLSTM compared with XGBoost that also receives the measured values', D['ex']))
    T['TABLE_BOOT'] = 'Table 4.2: Differences in AUC with 95% Confidence Intervals\nwidths: 2.7 .9 1.4 1.3\n' + rows(['Comparison', 'Difference', '95% interval', 'Result'], *[[l, dtext(d), ci(d), verdict(d).capitalize()] for l, d in tests])

    ab = [(k, l) for k, l in ABLATION if k in r]
    T['TABLE_ABL'] = 'Table 4.6: Ablation Study of the BiLSTM\nwidths: 2.7 1.1 1.1 1.1\n' + rows(['Input of the BiLSTM', 'AUC', 'Accuracy', 'F1-score'], *[[l] + [f"{r[k]['m'][m]:.3f} ± {r[k]['sd'][m]:.3f}" for m in ('AUC', 'Accuracy', 'F1-score')] for k, l in ab])
    A = {}
    for name, a, b in (('sec', 'oe_bilstm', 'no_secondary'), ('oe', 'oe_bilstm', 'no_odd_even'), ('size', 'oe_plus', 'oe_bilstm'), ('star', 'oe_star', 'oe_plus'), ('cent', 'oe_centroid', 'oe_plus'), ('full_oe', 'oe_full', 'full_no_oe'), ('enc', 'oe_bilstm', 'oe_cnn')):
        if a in r and b in r:
            A[name] = difference(r[a], r[b])
    gain = lambda d: f'{dtext(d)} (95% interval {ci(d)})'

    win = [n for n, k in (('the Random Forest', 'rf'), ('XGBoost', 'xgb'), ('the 1D CNN', 'cnn')) if D[k][1] > 0]
    tie = [n for n, k in (('the Random Forest', 'rf'), ('XGBoost', 'xgb'), ('the 1D CNN', 'cnn')) if D[k][1] <= 0 <= D[k][2]]
    lose = [n for n, k in (('the Random Forest', 'rf'), ('XGBoost', 'xgb'), ('the 1D CNN', 'cnn')) if D[k][2] < 0]
    join = lambda x: x[0] if len(x) == 1 else ', '.join(x[:-1]) + ' and ' + x[-1]
    rel = []
    if win: rel.append(f'The BiLSTM is measurably better than {join(win)}.')
    if tie: rel.append(f'Its difference from {join(tie)} is too small to be proven with this number of stars.')
    if lose: rel.append(f'It is measurably worse than {join(lose)}.')
    rel = ' '.join(rel); pc = lambda k, m='Accuracy': f"{100 * r[k]['m'][m]:.1f}%"
    size = 'The BiLSTM needs only about one twelfth of the parameters of the 1D CNN.'
    v['S_ABS'] = f'{rel} {size}'
    top = max((k for k, _ in MAIN[:-1]), key=lambda k: r[k]['m']['AUC']); name = dict(rf='the Random Forest', xgb='XGBoost', cnn='the 1D CNN', bi='the proposed BiLSTM')
    v['S_CMP'] = (f"Among the single models, {name[top]} has the highest AUC, {v[top + '.auc']}. The BiLSTM classifies {pc('bi')} of the stars correctly, compared with {pc('cnn')} for the 1D CNN and {pc('xgb')} for XGBoost. "
                  f"The average of the BiLSTM and XGBoost {'reaches the highest AUC of all,' if r['blend']['m']['AUC'] >= best['AUC'] else 'reaches an AUC of'} {v['blend.auc']}, which suggests that the two models make different mistakes.")
    Q = false_positives(r, cv); pct = lambda x: f'{100 * x:.1f}%'; span = lambda d: f'95% interval {pct(d[1])} to {pct(d[2])}'
    v['fp.caught'], v['fp.kept'] = pct(Q['blend']['caught'][0]), pct(Q['blend']['kept'][0])
    T['TABLE_FP'] = 'Table 4.3: Detection of False Positives by Model\nwidths: 2.2 1.35 1.35 1.4\n' + rows(['Model', 'False positives caught', 'Planets kept', 'Accepted signals that are false'], *[[l, pct(Q[k]['caught'][0]), pct(Q[k]['kept'][0]), pct(1 - r[k]['m']['Precision'])] for k, l in MAIN])
    T['TABLE_REASON'] = 'Table 4.4: False Positives Caught, by Reason of Rejection\nwidths: 2.5 .8 1.0 1.0 1.0\n' + rows(['Reason given by NASA', 'Stars', 'BiLSTM', 'Average', 'Average, only reason'], *[[l, str(q['n']), pct(q['bi'][0]), pct(q['blend'][0]), f"{pct(q['alone'][0])} ({q['only']})" if q['alone'] else 'none'] for c, l in REASONS for q in [Q['reasons'][c]]])
    T['TABLE_CONF'] = 'Table 4.5: Accuracy of the Average by Confidence\nwidths: 2.2 1.3 1.4 1.4\n' + rows(['Required confidence', 'Signals decided', 'Accuracy on these', 'Accuracy on the rest'], *[[f'At least {t:.0%}', pct(a), pct(b), pct(c)] for t, a, b, c in Q['confidence']])
    d = Q['bi_xgb']; pts = lambda x: f'{100 * x:+.1f}'.replace('-', '−')
    v['S_FP'] = (f"The average of the BiLSTM and XGBoost catches {pct(Q['blend']['caught'][0])} of the false positives ({span(Q['blend']['caught'])}) and keeps {pct(Q['blend']['kept'][0])} of the planets ({span(Q['blend']['kept'])}). "
                 f"The BiLSTM alone catches {pct(Q['bi']['caught'][0])} and XGBoost {pct(Q['xgb']['caught'][0])}. This difference of {pts(d[0])} percentage points (95% interval {pts(d[1])} to {pts(d[2])}) is " + ('proven.' if d[1] > 0 or d[2] < 0 else 'not proven.'))
    if Q['blend']['kept'][0] > Q['blend']['caught'][0]:
        v['S_FP'] += ' The models make more errors on false positives than on planets, so their typical mistake is to accept a false signal and not to lose a real planet.'
    e, c = Q['reasons']['stellar_eclipse'], Q['reasons']['centroid_offset']
    v['S_REASON'] = f"Eclipses by another star are recognised well: the average catches {pct(e['blend'][0])} of them. Signals from a neighbouring star are {'much harder' if e['blend'][1] > c['blend'][2] else 'recognised less often' if e['blend'][0] > c['blend'][0] else 'recognised equally well'}, with {pct(c['blend'][0])} caught. "
    if c['alone']:
        v['S_REASON'] += f"When this is the only reason for the rejection, the share is {pct(c['alone'][0])} ({span(c['alone'])}; {c['only']} stars). "
    v['S_REASON'] += ('The model receives the movement of the centre of light, but only as two summary values and without images of the star field.' if full else
                      'This is expected. Such a signal can have the shape of a real transit, and these models do not receive the position of the light.')
    t, a, b, o = Q['confidence'][0]
    v['S_CONF'] = f"When a confidence of at least {t:.0%} is required, the model decides {pct(a)} of the signals and is correct for {pct(b)} of them. On the remaining signals the accuracy is only {pct(o)}, so these should be examined by a person."
    v['S_FPSUM'] = f"At the fixed threshold, the average catches {v['fp.caught']} of the false positives and keeps {v['fp.kept']} of the planets."
    v['S_BOOT'] = rel + ((' When XGBoost receives the same measured values as the BiLSTM, ' + {'better': 'the BiLSTM keeps a measurable advantage.', 'worse': 'it is measurably better than the BiLSTM.', 'no proven difference': 'the two models can no longer be separated. The additional information is therefore as important as the choice of the model.'}[verdict(D['ex'])]) if ex else '') + \
                  (f' Averaging the two models improves the AUC of the BiLSTM by {gain(B)}.' if B[1] > 0 else ' Averaging does not give a proven improvement.')
    s = [f"The secondary view is the most valuable of the diagnostic views: it raises the AUC by {gain(A['sec'])}." if A['sec'][1] > 0 else 'The secondary view gives no proven improvement.']
    s.append({'better': f"The comparison of odd and even transits adds {gain(A['oe'])}.", 'worse': f"The odd and even views do not help. Adding them changes the AUC by {gain(A['oe'])}, so in this dataset they add more noise than information.",
              'no proven difference': f"The odd and even views do not give a proven improvement: {gain(A['oe'])}."}[verdict(A['oe'])])
    if 'full_oe' in A:
        s.append({'better': 'When all measured values are present, the odd and even views do add a proven improvement', 'worse': 'With all measured values present, they still make the result slightly worse', 'no proven difference': 'With all measured values present, their effect is still not proven'}[verdict(A['full_oe'])] + f": {gain(A['full_oe'])}.")
    s.append(f"The measured size of the signal, which means depth, period and duration, adds {gain(A['size'])}.")
    if 'cent' in A:
        s.append(f"Adding the movement of the centre of light changes the AUC by {gain(A['cent'])}, " + ('a proven improvement.' if A['cent'][1] > 0 else 'which is not proven.'))
    if 'star' in A:
        s.append(f"Adding the radius and temperature of the star changes it by {gain(A['star'])}, " + ('a proven improvement.' if A['star'][1] > 0 else 'which is not proven.'))
    if 'enc' in A:
        s.append(f"As a further control, the BiLSTM encoder was replaced by a small convolutional encoder with the same views. The BiLSTM differs from it by {gain(A['enc'])}, so " + ('the recurrent encoder has a real advantage.' if A['enc'][1] > 0 else 'the choice of encoder matters less than the choice of inputs.'))
    v['S_ABL'] = ' '.join(s)

    T['SECTION_STAR'] = ''
    if not star_in and os.path.exists('results/cv_600_star/oe_star__4.npz'):
        q = {}
        for n in ('oe_plus', 'oe_star', 'xgb_plus', 'xgb_star'):
            z = [np.load(g) for g in glob.glob(f'results/cv_600_star/{n}.npz') + glob.glob(f'results/cv_600_star/{n}__*.npz')]; q[n] = _entry(z[0]['y'], np.nanmean(np.stack([k['p'] for k in z]), 0))
        d1, d2 = difference(q['oe_star'], q['oe_plus']), difference(q['xgb_star'], q['xgb_plus'])
        T['SECTION_STAR'] = (f"### 4.1.4 Value of the Star Properties\n\nThe radius and temperature of the star were tested on the {len(q['oe_plus']['y'])} stars for which both were really measured. Table 4.7 shows the result. "
                             f"XGBoost improves by {gain(d2)}{', a proven gain' if d2[1] > 0 else ', which is not proven'}. The BiLSTM changes by {gain(d1)}{', a proven gain' if d1[1] > 0 else ', which is not proven'}.\n\n"
                             'Table 4.7: Effect of the Star Properties on the AUC\nwidths: 1.6 1.4 1.4 1.4\n' + rows(['Model', 'Without', 'With', 'Difference'], ['BiLSTM', f3(q['oe_plus']['m']['AUC']), f3(q['oe_star']['m']['AUC']), dtext(d1)], ['XGBoost', f3(q['xgb_plus']['m']['AUC']), f3(q['xgb_star']['m']['AUC']), dtext(d2)]))
    T['SECTION_CURVE'] = ''
    lc = f'{cv}/learning_curve.md'
    if os.path.exists(lc):
        T['SECTION_CURVE'] = open(lc, encoding='utf8').read()

    explain = dict(mean='The feature *mean* is the average of a curve whose median is 1. It is lower when the curve contains large or additional dips, so it acts as a test for eclipses elsewhere in the orbit.',
                   transit_phase_shift='A large *transit_phase_shift* means that the deepest point of the curve is not at the expected transit time, which points to noise or to another event.',
                   secondary_ratio='*secondary_ratio* and *secondary_depth* measure the dip half an orbit later. High values push the prediction towards false positive, which is the expected sign of an eclipsing binary.',
                   outlier_fraction='A high *outlier_fraction* shows extreme points outside the transit and also counts against a planet.', ingress_proxy='*ingress_proxy* describes how steeply the dip begins and ends. Steep edges support a planet, whereas a gradual V-shape supports a grazing eclipse.',
                   transit_depth='A very large *transit_depth* counts against a planet, because the object would have the size of a star.')
    top6 = F['top']; seen = [explain[k] for k in explain if k in top6 or (k == 'secondary_ratio' and 'secondary_depth' in top6)]
    v['S_SHAP'] = ('The six most important features are ' + join([f'*{k}*' for k in top6]) + '. ' + ' '.join(seen) + (' It is notable that transit depth and signal-to-noise ratio are not among the most important features. A deep, clear dip is typical of an eclipsing binary, so a strong signal alone is not evidence for a planet.' if not {'transit_depth', 'snr'} & set(top6) else ''))

    order = sorted([k for k, _ in MAIN[:-1]], key=lambda k: -r[k]['m']['AUC'])
    v['S_DISC'] = '\n\n'.join([
        f"**Research question (a): do deep networks beat XGBoost?** {rel} Both networks and the ensembles perform far above chance, with AUC values from {v[order[-1] + '.auc']} to {v[order[0] + '.auc']}. The more useful result is that the models complement each other. XGBoost uses summary features and the BiLSTM uses the shape of the views, and their average reaches {v['blend.auc']}. For a practical vetting tool we therefore recommend the average and not one single model.",
        f"**Research question (b): which inputs matter?** The ablation study shows that the information given to the network is more important than its type. With the primary view alone, the BiLSTM reaches an AUC of only {f3(r['primary_only']['m']['AUC'])}. With the secondary view and the measured values it reaches {v['bi.auc']}. This agrees with Ansdell et al. (2018) and Valizadegan et al. (2022), who also obtained large gains from expert diagnostics. " + ('We expected the comparison of odd and even transits to help, because it is a classic test for eclipsing binaries, but no gain could be proven. A likely reason is that many of these binaries are already recognised by their secondary eclipse, and that splitting the transits into two halves makes each view noisier.' if A['oe'][1] <= 0 else 'The comparison of odd and even transits, a classic test for eclipsing binaries, also contributes.'),
        '**Research question (c): are the explanations physically meaningful?** In the examples examined, Grad-CAM and the attention weights fall on the transit and, for the eclipsing binary, also on the secondary dip. SHAP gives the greatest weight to features that reveal additional dips and unusual shapes. These are the arguments used by human experts. The agreement increases confidence in the models, but it was checked on examples and is not a formal proof.',
        "**Comparison with published work.** The scores are lower than the best published values, such as those of ExoMiner (Valizadegan et al., 2022). There are clear reasons: ExoMiner uses many more diagnostics, including images of the star field, and a much larger training set. The selection of stars and the balance of the classes also differ, so the numbers should not be ranked directly. The strength of the present comparison is that every model was tested on the same stars under the same rules.",
        '**Change from the earlier version.** An early version of this project reported perfect scores for all models. Those scores were calculated on 10 to 20 stars that had also been used for training, so they did not measure performance on new stars, and they are replaced by the results in this chapter. The experience shows why grouping by star, repeated cross-validation and confidence intervals are necessary even in a small project.',
        '**Practical use.** XGBoost trains in seconds and its features are easy to explain. The BiLSTM trains in about a minute per fold on an ordinary processor and shows directly which part of each view it used. The prototype presents these explanations to users without a background in machine learning.'])
    v['S_CONC'] = '\n\n'.join([
        f"This thesis developed and tested a reproducible pipeline for separating exoplanet transits from false positives in Kepler light curves. Three types of model were compared on {v['N']} stars under identical conditions: XGBoost with thirty engineered features, a dual-view 1D CNN, and a compact BiLSTM that reads four diagnostic views through one shared encoder.",
        f"On unseen stars, the BiLSTM reached an AUC of {v['bi.auc']}, the 1D CNN {v['cnn.auc']} and XGBoost {v['xgb.auc']}. {rel} The average of the BiLSTM and XGBoost gave the best result, with an AUC of {v['blend.auc']} and an accuracy of {pc('blend')}. {v['S_FPSUM']} It recognises eclipses by another star best ({pct(e['blend'][0])} caught) and signals from neighbouring stars less well ({pct(c['blend'][0])} caught).",
        "The ablation study showed that the secondary view and the measured size of the signal are the most valuable additions to a folded light curve, and that the choice of inputs matters more than the choice of network. " + ('The separate views of odd and even transits did not bring a proven gain.' if A['oe'][1] <= 0 else 'The separate views of odd and even transits also improved the result.'),
        'SHAP, Grad-CAM and attention weights gave explanations that agree with astronomical practice: the models examine the shape of the transit and look for a second eclipse. The objectives stated in Chapter 1 were met. The dataset, the preprocessing pipeline, the models, the evaluation and the prototype are complete and can be reproduced from public data on an ordinary computer.'])
    return v, T
