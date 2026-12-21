"""
safsbench.py - one shared code base for the SAFS benchmark.

Datasets : NSDUH 2021-2025, NHIS 2019/2022/2025, BRFSS 2024/2025
Models   : common models, published fairness methods, SAFS (ours) and SAFS ablations
Metrics  : survey-weighted accuracy, fairness (TPR and FPR gaps, worst group, intersections),
           design-based paired bootstrap with Holm correction, explanation stability (ESI)

Everything uses POSITIONAL indices (0..n-1) into Data.meta / Data.X.
"""
import os, glob, zipfile, json, time, warnings, copy, pickle
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import rankdata, norm
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.metrics import roc_curve
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier
import xgboost as xgb

warnings.filterwarnings('ignore')
FAST = os.environ.get('FAST', '0') == '1'
N_TREES = 80 if FAST else 300
META_C = float(os.environ.get('META_C', 0.1))
K_FOLDS = int(os.environ.get('K_FOLDS', 3 if FAST else 5))
MIN_POS = 20                      # a group needs >= 20 depressed people to get a sensitivity
MIN_NEG = 20

# =====================================================================================
# 1. DATA CONTAINER
# =====================================================================================
class Data:
    """Holds one survey after cleaning. d must contain: y, W, stratum, psu, YEAR, the predictor
    columns listed in `found`, and the group columns g_age, g_race, g_sex, g_pov, g_alone."""

    def __init__(self, name, d, found, age_var, age_order, band_of, skip_levels, outcome_desc, exps_fn):
        d = d.reset_index(drop=True)
        self.name, self.found, self.AGE_VAR = name, found, age_var
        self.AGE_ORDER, self.BAND_OF, self.SKIP = age_order, band_of, set(skip_levels) | {'NA', 'nan', 'None'}
        self.BANDS = list(dict.fromkeys(band_of[a] for a in age_order))
        self.outcome_desc = outcome_desc
        self.PRED = [v for vs in found.values() for v in vs]
        assert age_var in self.PRED, 'age must be a predictor'
        Xdf = pd.get_dummies(d[self.PRED].apply(pd.to_numeric, errors='coerce').astype('Int64').astype(str),
                             dtype=np.uint8)
        self.X = Xdf.values                                   # uint8 one-hot (small in memory)
        self.cols = list(Xdf.columns)
        VARS = sorted(self.PRED, key=len, reverse=True)
        self.col_var = [next(v for v in VARS if c.startswith(v + '_')) for c in self.cols]
        self.VAR_LIST = list(dict.fromkeys(self.col_var))
        self.AGE_J = self.VAR_LIST.index(age_var)
        self.M = np.zeros((len(self.cols), len(self.VAR_LIST)), dtype=np.float32)
        for j, v in enumerate(self.col_var): self.M[j, self.VAR_LIST.index(v)] = 1
        vc = {k: np.array([i for i, c in enumerate(self.col_var) if c in vs]) for k, vs in found.items()}
        self.VIEW_COLS = {k: v for k, v in vc.items() if len(v)}

        meta = pd.DataFrame({'y': d['y'].astype(int).values, 'W': d['W'].astype(float).values,
                             'YEAR': d['YEAR'].astype(int).values,
                             'stratum': d['stratum'].astype(str).values + '_' + d['YEAR'].astype(int).astype(str).values})
        meta['cluster'] = meta['stratum'] + '_' + d['psu'].astype(str).values
        for g in ['g_age', 'g_race', 'g_sex', 'g_pov', 'g_alone']:
            meta[g] = d[g].astype(str).values if g in d else 'NA'
        meta['band'] = meta['g_age'].map(band_of).fillna('NA')
        meta['g_agexsex'] = meta['g_age'] + '|' + meta['g_sex']
        meta['g_racexsex'] = meta['g_race'] + '|' + meta['g_sex']
        for g in ['g_agexsex', 'g_racexsex']:
            meta.loc[meta[g].str.contains('NA|nan', regex=True), g] = 'NA'
        self.meta = meta
        self.FAIR_GROUPS = ['g_age', 'g_race', 'g_sex', 'g_pov']          # gaps reported for these
        self.INTER_GROUPS = ['g_agexsex', 'g_racexsex']
        self.exps = exps_fn(self)

    # ---------- helpers ----------
    def Xf(self, idx): return self.X[idx].astype(np.float32)
    def y(self, idx): return self.meta['y'].values[idx]
    def w(self, idx): return self.meta['W'].values[idx]

    def cluster_split(self, idx, frac, seed):
        cl = self.meta['cluster'].values[idx]; u = np.unique(cl)
        r = np.random.default_rng(seed); r.shuffle(u)
        test_cl = set(u[:int(len(u) * frac)]); m = np.isin(cl, list(test_cl))
        return idx[~m], idx[m]

    def cluster_folds(self, idx, k, seed):
        cl = self.meta['cluster'].values[idx]; u = np.unique(cl)
        r = np.random.default_rng(seed); r.shuffle(u)
        f = dict(zip(u, np.arange(len(u)) % k))
        return np.array([f[c] for c in cl])

    def joint_groups(self, idx, ref_idx=None, min_pos=50):
        """Joint fairness group (age band x race x poverty) used by the fairness BASELINES.
        Cells with fewer than `min_pos` depressed people in ref_idx are pooled into 'band|other'."""
        m = self.meta
        key = m['band'].values + '|' + m['g_race'].values + '|' + m['g_pov'].values
        ref = idx if ref_idx is None else ref_idx
        pos_cnt = pd.Series(m['y'].values[ref]).groupby(key[ref]).sum()
        ok = set(pos_cnt[pos_cnt >= min_pos].index)
        k = key[idx]
        k = np.array([s if s in ok else s.split('|')[0] + '|other' for s in k])
        return k

    def summary(self):
        m = self.meta
        print(f'{self.name}: {len(m)} adults | {len(self.PRED)} predictors -> {len(self.cols)} one-hot columns')
        for yr, g in m.groupby('YEAR'):
            print(f'  {yr}: n={len(g):7d} | unweighted {g.y.mean():.3f} | WEIGHTED {np.average(g.y, weights=g.W):.3f}')
        for k, (tr, tes) in self.exps.items():
            print(' ', k, '| train', len(tr), '|', {t: len(v) for t, v in tes.items()})


def wnorm(w): return w / w.mean()


def onehot_print(found, missing):
    print('FOUND  :', json.dumps(found))
    print('MISSING:', json.dumps({k: v for k, v in missing.items() if v}))


def max_train(idx, seed):
    """Optional cap on training size (env MAX_TRAIN) to keep run time reasonable on a laptop."""
    cap = int(os.environ.get('MAX_TRAIN', 0))
    if cap and len(idx) > cap:
        return np.sort(np.random.default_rng(seed).choice(idx, cap, replace=False))
    return idx


# =====================================================================================
# 2. LOADERS
# =====================================================================================
def _unzip(z, out):
    os.makedirs(out, exist_ok=True)
    if not glob.glob(os.path.join(out, '**', '*.*'), recursive=True):
        zipfile.ZipFile(z).extractall(out)


# ---------------- NSDUH ----------------
def load_nsduh(data_dir):
    FILES = {'combined_2021_2024': 'NSDUH-2021_2024-DS0001-bndl-data-tsv_v1.zip',
             'single_2025': 'NSDUH-2025-DS0001-bndl-data-tsv_v1.zip'}
    VIEWS = {
        'demographics': ['AGE3', 'IRSEX', 'NEWRACE2', 'COUTYP4', 'SERVICE'],
        'social': ['IRMARIT', 'IRHHSIZ2', 'EDFAM18', 'NRCH17_2'],
        'socioeconomic': ['EDUHIGHCAT', 'IRWRKSTAT18', 'INCOME', 'POVERTY3', 'GOVTPROG'],
        'health_access': ['HEALTH2', 'IRINSUR4', 'PRVHLTIN', 'CAIDCHIP', 'MEDICARE', 'CHAMPUS'],
        'substance_use': ['CIGMON', 'TOBMON', 'NICVAPMON', 'ALCMON', 'BNGDRKMON', 'HVYDRKMON', 'MRJMON', 'MRJYR',
                          'COCYR', 'HERYR', 'HALLUCYR', 'METHAMYR', 'PNRNMYR', 'TRQNMYR', 'STMNMYR', 'SEDNMYR',
                          'ILLYR', 'ILLMON'],
        'justice': ['BOOKED']}
    want = {'AMDEYR', 'ANALWT2_C1', 'ANALWT2_C', 'VESTR_C', 'VEREP', 'YEAR'} | {v for vs in VIEWS.values() for v in vs}

    def path_of(key):
        z = os.path.join(data_dir, FILES[key])
        if os.path.exists(z):
            out = os.path.join(data_dir, key); _unzip(z, out)
        else:
            out = os.path.join(data_dir, key)
        tabs = [f for f in glob.glob(os.path.join(out, '**', '*'), recursive=True)
                if f.lower().endswith(('.tsv', '.txt', '.tab'))]
        return sorted(tabs, key=os.path.getsize)[-1] if tabs else None

    def read(path, year=None):
        head = open(path, errors='ignore').readline().rstrip('\n').split('\t')
        up = {h.upper(): h for h in head}
        f = pd.read_csv(path, sep='\t', usecols=[up[c] for c in want if c in up], low_memory=False)
        f.columns = [c.upper() for c in f.columns]
        if 'YEAR' not in f: f['YEAR'] = year
        f['W'] = f['ANALWT2_C1'] if 'ANALWT2_C1' in f else f['ANALWT2_C']
        return f

    p1, p2 = path_of('combined_2021_2024'), path_of('single_2025')
    assert p1, f'NSDUH 2021-2024 file not found in {data_dir}'
    df = read(p1)
    if p2: df = pd.concat([df, read(p2, 2025)], ignore_index=True)
    df['YEAR'] = pd.to_numeric(df['YEAR'], errors='coerce')
    found = {k: [v for v in vs if v in df] for k, vs in VIEWS.items()}
    onehot_print(found, {k: [v for v in vs if v not in df] for k, vs in VIEWS.items()})

    d = df[pd.to_numeric(df['AGE3'], errors='coerce') >= 4].copy()
    d['y'] = d['AMDEYR'].map({1: 1, 2: 0}); d = d.dropna(subset=['y', 'W']); d = d[d.W > 0].copy()
    d['stratum'], d['psu'] = d['VESTR_C'], d['VEREP']
    d['g_race'] = d['NEWRACE2'].map({1: 'White', 2: 'Black', 3: 'Other', 4: 'Other', 5: 'Asian', 6: 'Other',
                                     7: 'Hispanic'}).fillna('Other')
    d['g_sex'] = d['IRSEX'].map({1: 'Male', 2: 'Female'}).fillna('NA')
    d['g_age'] = pd.cut(pd.to_numeric(d['AGE3']), [3, 6, 8, 9, 10, 11],
                        labels=['18-25', '26-34', '35-49', '50-64', '65+']).astype(str)
    d['g_pov'] = d['POVERTY3'].map({1: 'Below poverty', 2: '1-2x poverty', 3: '>2x poverty'}).fillna('College dorm')
    d['g_alone'] = np.where(pd.to_numeric(d['IRHHSIZ2'], errors='coerce') == 1, 'Lives alone', 'Lives with others')

    def exps(D):
        yr = D.meta['YEAR'].values; allx = np.arange(len(yr))
        pool = allx[(yr >= 2021) & (yr <= 2024)]
        trA, teA = D.cluster_split(pool, 0.2, 42)
        E = {'A_random_2021_2024': (trA, {'test_2021_2024': teA})}
        tests = {f'test_{y}': allx[yr == y] for y in [2024, 2025] if (yr == y).any()}
        E['B_temporal'] = (allx[(yr >= 2021) & (yr <= 2023)], tests)
        return E

    return Data('NSDUH', d, found, 'AGE3', ['18-25', '26-34', '35-49', '50-64', '65+'],
                {'18-25': '18-34', '26-34': '18-34', '35-49': '35-64', '50-64': '35-64', '65+': '65+'},
                {'College dorm'}, 'Past-year major depressive episode (AMDEYR)', exps)


# ---------------- NHIS ----------------
def load_nhis(data_dir):
    PHQ = [f'PHQ8{i}_A' for i in range(1, 9)]
    VIEWS = {
        'demographics': ['AGEBIN', 'SEX_A', 'HISPALLP_A', 'URBRRL_H', 'REGION'],
        'social': ['MARSTAT_A', 'PCNTADLT_A', 'PCNTKIDS_A'],
        'socioeconomic': ['EDU4', 'RATCAT_A', 'EMPLWK'],
        'health_access': ['PHSTAT_A', 'HICOV_A', 'MEDICARE_A', 'MEDICAID_A', 'PRIVATE_A', 'HYPEV_A', 'CHDEV_A',
                          'DIBEV_A', 'ASEV_A', 'ARTHEV_A', 'COPDEV_A', 'CANEV_A', 'BMICAT_A'],
        'substance_use': ['SMKCIGST_A', 'ECIGNOW_A']}
    RAW = set(PHQ) | {'PHQCAT_A', 'AGEP_A', 'URBRRL', 'URBRRL23', 'POVRATTC_A', 'WTFA_A', 'PSTRAT', 'PPSU',
                      'EDUC_A', 'EDUCP_A', 'EMPWRKLSWK_A', 'EMPWRKLSW1_A'} | {v for vs in VIEWS.values() for v in vs}
    frames = []
    for y in [2019, 2022, 2025]:
        yy = str(y)[2:]; z = os.path.join(data_dir, f'adult{yy}csv.zip')
        if os.path.exists(z): _unzip(z, os.path.join(data_dir, f'adult{yy}'))
        f = glob.glob(os.path.join(data_dir, '**', f'adult{yy}*.csv'), recursive=True)
        if not f: print('NHIS', y, 'not found'); continue
        path = sorted(f, key=os.path.getsize)[-1]
        head = pd.read_csv(path, nrows=0).columns; up = {c.upper(): c for c in head}
        fr = pd.read_csv(path, usecols=[up[c] for c in RAW if c in up], low_memory=False)
        fr.columns = [c.upper() for c in fr.columns]; fr['YEAR'] = y
        fr['URBRRL_H'] = fr['URBRRL23'] if 'URBRRL23' in fr else fr.get('URBRRL')
        e = pd.to_numeric(fr.get('EDUCP_A', fr.get('EDUC_A')), errors='coerce')
        fr['EDU4'] = np.select([e <= 2, e <= 4, e <= 7, e <= 11], [1, 2, 3, 4], np.nan)
        m = pd.to_numeric(fr.get('EMPWRKLSW1_A', fr.get('EMPWRKLSWK_A')), errors='coerce')
        fr['EMPLWK'] = m.where(m.isin([1, 2]))
        frames.append(fr)
    df = pd.concat(frames, ignore_index=True)
    found = {k: [v for v in vs if v == 'AGEBIN' or all(v in fr.columns for fr in frames)] for k, vs in VIEWS.items()}
    onehot_print(found, {k: [v for v in vs if v not in found[k]] for k, vs in VIEWS.items()})

    d = df.copy(); age = pd.to_numeric(d['AGEP_A'], errors='coerce'); d = d[(age >= 18) & (age <= 85)].copy()
    items = d[PHQ].apply(pd.to_numeric, errors='coerce'); items = items.where(items.isin([1, 2, 3, 4])) - 1
    n_ok = items.notna().sum(1); score = items.sum(1) + np.where(n_ok == 7, items.mean(1), 0)
    d['PHQ8'] = np.where(n_ok >= 7, score, np.nan); d = d[d.PHQ8.notna()].copy()
    d['y'] = (d.PHQ8 >= 10).astype(int); d['W'] = pd.to_numeric(d['WTFA_A'], errors='coerce'); d = d[d.W > 0].copy()
    d['stratum'], d['psu'] = d['PSTRAT'], d['PPSU']
    d['g_age'] = pd.cut(d['AGEP_A'].astype(int), [17, 25, 34, 49, 64, 200],
                        labels=['18-25', '26-34', '35-49', '50-64', '65+']).astype(str)
    d['AGEBIN'] = d['g_age'].map({'18-25': 1, '26-34': 2, '35-49': 3, '50-64': 4, '65+': 5})
    d['g_sex'] = d['SEX_A'].map({1: 'Male', 2: 'Female'}).fillna('NA')
    d['g_race'] = d['HISPALLP_A'].map({1: 'Hispanic', 2: 'White', 3: 'Black', 4: 'Asian'}).fillna('Other')
    pr = pd.to_numeric(d['POVRATTC_A'], errors='coerce')
    d['g_pov'] = np.select([pr < 1, pr < 2, pr >= 2], ['Below poverty', '1-2x poverty', '>2x poverty'], 'NA')
    alone = (pd.to_numeric(d['PCNTADLT_A'], errors='coerce') == 1) & (pd.to_numeric(d['PCNTKIDS_A'], errors='coerce') == 0)
    d['g_alone'] = np.where(alone, 'Lives alone', 'Lives with others')
    if 'PHQCAT_A' in d: print('PHQCAT check:\n', pd.crosstab(d.y, d.PHQCAT_A))

    def exps(D):
        yr = D.meta['YEAR'].values; allx = np.arange(len(yr)); early = allx[yr < 2025]
        trA, teA = D.cluster_split(early, 0.2, 42)
        return {'A_random_2019_2022': (trA, {'test_2019_2022': teA}),
                'B_temporal': (early, {'test_2025': allx[yr == 2025]})}

    return Data('NHIS', d, found, 'AGEBIN', ['18-25', '26-34', '35-49', '50-64', '65+'],
                {'18-25': '18-34', '26-34': '18-34', '35-49': '35-64', '50-64': '35-64', '65+': '65+'},
                set(), 'Current depressive symptoms (PHQ-8 >= 10)', exps)


# ---------------- BRFSS ----------------
# concept -> candidate raw names (first one present in a year is used); BRFSS renames some items over time
BRFSS_CONCEPTS = {
    'SEX': ['SEXVAR', '_SEX'],
    'RACE': ['_RACE', '_RACE1', '_RACEPRV', '_RACEGR3'],
    'URBAN': ['_URBSTAT'],
    'STATE': ['_STATE'],
    'MARITAL': ['MARITAL'],
    'KIDS': ['_CHLDCNT', 'CHILDREN'],
    'RENT': ['RENTHOM1'],
    'VET': ['VETERAN3'],
    'EDUC': ['_EDUCAG', 'EDUCA'],
    'INCOME': ['_INCOMG1', '_INCOMG', 'INCOME3', 'INCOME2'],
    'EMPLOY': ['EMPLOY1'],
    'GENHLTH': ['GENHLTH'],
    'PHYSDAYS': ['PHYSHLTH'],
    'HLTHPLN': ['_HLTHPL2', '_HLTHPL1', '_HLTHPLN'],
    'PERSDOC': ['PERSDOC3', 'PERSDOC2'],
    'MEDCOST': ['MEDCOST1', 'MEDCOST'],
    'CHECKUP': ['CHECKUP1'],
    'EXERCISE': ['EXERANY2'],
    'SLEEP': ['SLEPTIM1'],
    'BMI': ['_BMI5CAT'],
    'HEARTATK': ['CVDINFR4'],
    'CHD': ['CVDCRHD4'],
    'STROKE': ['CVDSTRK3'],
    'ASTHMA': ['ASTHMA3'],
    'COPD': ['CHCCOPD3', 'CHCCOPD4', 'CHCCOPD2'],
    'KIDNEY': ['CHCKDNY2', 'CHCKDNY3'],
    'DIABETES': ['DIABETE4', 'DIABETE3'],
    'ARTHRITIS': ['HAVARTH4', 'HAVARTH5', 'HAVARTH3'],
    'SKINCANCER': ['CHCSCNC1', 'CHCSCNCR'],
    'OTHCANCER': ['CHCOCNC1', 'CHCOCNCR'],
    'DIFFWALK': ['DIFFWALK'],
    'DIFFDRES': ['DIFFDRES'],
    'DIFFALON': ['DIFFALON'],
    'DEAF': ['DEAF'],
    'BLIND': ['BLIND'],
    'SMOKER': ['_SMOKER3'],
    'ECIG': ['_CURECI2', '_CURECI1', 'ECIGNOW2', 'ECIGNOW1'],
    'BINGE': ['_RFBING6', '_RFBING5'],
    'HEAVYDRK': ['_RFDRHV9', '_RFDRHV8', '_RFDRHV7'],
}
# never used as predictors (mental health, cognition, leakage)
BRFSS_NEVER = ['ADDEPEV3', 'ADDEPEV2', 'MENTHLTH', '_MENT14D', 'POORHLTH', 'DECIDE', 'LSATISFY', 'EMTSUPRT',
               'SDHSTRE1', 'SDHSTRES', 'ACEDEPRS', 'MISTMNT']
BRFSS_VIEWS = {
    'demographics': ['AGEBIN', 'SEX', 'RACE', 'URBAN', 'STATE'],
    'social': ['MARITAL', 'KIDS', 'ADULTS', 'RENT', 'VET'],
    'socioeconomic': ['EDUC', 'INCOME', 'EMPLOY'],
    'health_access': ['GENHLTH', 'PHYSDAYS', 'HLTHPLN', 'PERSDOC', 'MEDCOST', 'CHECKUP', 'EXERCISE', 'SLEEP', 'BMI',
                      'HEARTATK', 'CHD', 'STROKE', 'ASTHMA', 'COPD', 'KIDNEY', 'DIABETES', 'ARTHRITIS',
                      'SKINCANCER', 'OTHCANCER', 'DIFFWALK', 'DIFFDRES', 'DIFFALON', 'DEAF', 'BLIND'],
    'substance_use': ['SMOKER', 'ECIG', 'BINGE', 'HEAVYDRK'],
}


def _read_brfss_year(data_dir, y):
    cache = os.path.join(data_dir, f'brfss{y}_subset.pkl')
    if os.path.exists(cache): return pd.read_pickle(cache)
    z = glob.glob(os.path.join(data_dir, f'LLCP{y}XPT*.zip')) + glob.glob(os.path.join(data_dir, f'LLCP{y}XPT*.ZIP'))
    out = os.path.join(data_dir, f'brfss{y}')
    if z: _unzip(z[0], out)
    cands = [f for f in glob.glob(os.path.join(data_dir, '**', '*'), recursive=True)
             if os.path.isfile(f) and f'{y}' in os.path.basename(f) and 'XPT' in os.path.basename(f).upper()
             and not f.lower().endswith('.zip')]
    if not cands: print('BRFSS', y, 'XPT file not found'); return None
    path = sorted(cands, key=os.path.getsize)[-1]
    need = {'ADDEPEV3', '_LLCPWT', '_STSTR', '_PSU', '_AGEG5YR', '_AGE_G', 'NUMADULT', 'HHADULT'} | \
           {c for cs in BRFSS_CONCEPTS.values() for c in cs}
    parts = []
    t0 = time.time()
    for chunk in pd.read_sas(path, format='xport', chunksize=50000, encoding='latin-1'):
        chunk.columns = [c.upper().strip() for c in chunk.columns]
        parts.append(chunk[[c for c in chunk.columns if c in need]].copy())
    f = pd.concat(parts, ignore_index=True)
    print(f'  read {path} -> {f.shape} in {time.time()-t0:.0f}s')
    f.to_pickle(cache)
    return f


BRFSS_ACCESS = ['HLTHPLN', 'PERSDOC', 'MEDCOST', 'CHECKUP']   # access-to-care items (sensitivity analysis drops them)


def load_brfss(data_dir, years=(2024, 2025), drop_access=False):
    frames, used = [], {}
    for y in years:
        f = _read_brfss_year(data_dir, y)
        if f is None: continue
        g = pd.DataFrame({'YEAR': y, 'ADDEPEV3': f['ADDEPEV3'], 'W': f['_LLCPWT'],
                          'stratum': f['_STSTR'], 'psu': f['_PSU'], '_AGEG5YR': f.get('_AGEG5YR')})
        used[y] = {}
        for c, cands in BRFSS_CONCEPTS.items():
            src = next((s for s in cands if s in f), None); used[y][c] = src
            g[c] = f[src] if src else np.nan
        na = f['NUMADULT'] if 'NUMADULT' in f else pd.Series(np.nan, index=f.index)
        ha = f['HHADULT'] if 'HHADULT' in f else pd.Series(np.nan, index=f.index)
        g['N_ADULTS'] = na.fillna(ha)
        frames.append(g)
    assert frames, 'No BRFSS year found'
    print('Raw BRFSS names used per year:'); print(pd.DataFrame(used))
    df = pd.concat(frames, ignore_index=True)
    present_all = {c for c in BRFSS_CONCEPTS if all(used[y][c] for y in used)}
    # numeric items -> categories
    num = lambda s: pd.to_numeric(s, errors='coerce')
    ph = num(df['PHYSDAYS']); df['PHYSDAYS'] = np.select([ph == 88, ph <= 13, ph <= 30], [0, 1, 2], 9)
    sl = num(df['SLEEP']); df['SLEEP'] = np.select([sl < 6, sl <= 8, sl <= 24], [1, 2, 3], 9)
    if 'KIDS' in present_all and used[list(used)[0]]['KIDS'] == 'CHILDREN':
        k = num(df['KIDS']); df['KIDS'] = np.select([k == 88, k <= 2, k <= 87], [1, 2, 3], 9)
    a = num(df['N_ADULTS']); df['ADULTS'] = np.select([a == 1, a == 2, a >= 3], [1, 2, 3], 9)
    found = {k: [v for v in vs if (v in ('AGEBIN', 'ADULTS') or v in present_all) and not (drop_access and v in BRFSS_ACCESS)]
             for k, vs in BRFSS_VIEWS.items()}
    if drop_access: print('Sensitivity analysis: access-to-care items removed:', BRFSS_ACCESS)
    onehot_print(found, {k: [v for v in vs if v not in found[k]] for k, vs in BRFSS_VIEWS.items()})
    assert not set(sum(found.values(), [])) & set(BRFSS_NEVER)

    d = df.copy()
    d['y'] = num(d['ADDEPEV3']).map({1: 1, 2: 0}); a5 = num(d['_AGEG5YR'])
    d = d[d.y.notna() & num(d.W).gt(0) & a5.between(1, 13)].copy(); a5 = num(d['_AGEG5YR'])
    d['g_age'] = np.select([a5 == 1, a5 <= 3, a5 <= 6, a5 <= 9, a5 <= 13], ['18-24', '25-34', '35-49', '50-64', '65+'], 'NA')
    d['AGEBIN'] = d['g_age'].map({'18-24': 1, '25-34': 2, '35-49': 3, '50-64': 4, '65+': 5})
    d['g_sex'] = num(d['SEX']).map({1: 'Male', 2: 'Female'}).fillna('NA')
    r = num(d['RACE']); src = used[list(used)[0]]['RACE']
    if src in ('_RACE', '_RACE1', '_RACEPRV'):
        d['g_race'] = r.map({1: 'White', 2: 'Black', 4: 'Asian', 8: 'Hispanic', 9: 'NA'}).fillna('Other')
    else:   # _RACEGR3 has no separate Asian group
        d['g_race'] = r.map({1: 'White', 2: 'Black', 5: 'Hispanic', 9: 'NA'}).fillna('Other')
    inc = num(d['INCOME'])
    d['g_pov'] = np.select([inc <= 2, inc <= 4, inc <= 7], ['Income <$25k', '$25-50k', '>=$50k'], 'NA')
    d['g_alone'] = np.where(num(d['N_ADULTS']) == 1, 'Lives alone', 'Lives with others')
    d.loc[num(d['N_ADULTS']).isna(), 'g_alone'] = 'NA'

    def exps(D):
        yr = D.meta['YEAR'].values; allx = np.arange(len(yr)); first = allx[yr == years[0]]
        trA, teA = D.cluster_split(first, 0.2, 42)
        E = {f'A_random_{years[0]}': (trA, {f'test_{years[0]}': teA})}
        if (yr == years[1]).any(): E['B_temporal'] = (first, {f'test_{years[1]}': allx[yr == years[1]]})
        return E

    D = Data('BRFSS', d, found, 'AGEBIN', ['18-24', '25-34', '35-49', '50-64', '65+'],
             {'18-24': '18-34', '25-34': '18-34', '35-49': '35-64', '50-64': '35-64', '65+': '65+'},
             set(), 'Ever told by a health professional: depressive disorder (ADDEPEV3)', exps)
    # harmonization check: weighted distribution of each predictor by year should look similar
    D.harmonization = {}
    for c in [c for vs in found.values() for c in vs if c != 'STATE']:
        t = pd.crosstab(d[c], d['YEAR'], values=d['W'], aggfunc='sum', normalize='columns')
        D.harmonization[c] = float(t.diff(axis=1).abs().max().max()) if t.shape[1] > 1 else 0.0
    return D


def load(name, data_dir):
    if name.lower() == 'brfss_noaccess':
        D = load_brfss(data_dir, drop_access=True); D.name = 'BRFSS (no access items)'; return D
    return {'nsduh': load_nsduh, 'nhis': load_nhis, 'brfss': load_brfss}[name.lower()](data_dir)


def split_experiments(D, n_splits=5):
    """Experiment A repeated with n different random test splits (by survey cluster) - instead of full k-fold CV."""
    tr0, tes0 = D.exps[list(D.exps)[0]]; pool = np.sort(np.concatenate([tr0] + list(tes0.values())))
    E = {}
    for k in range(n_splits):
        tr, te = D.cluster_split(pool, 0.2, 42 + 100 * k)
        E[f'A_split{k}'] = (tr, {f'test_split{k}': te})
    return E


# =====================================================================================
# 3. MODELS
# =====================================================================================
def xgb_model(pos_ratio, seed, n=None, depth=5, lr=0.05):
    return XGBClassifier(n_estimators=n or N_TREES, max_depth=depth, learning_rate=lr, subsample=0.8,
                         colsample_bytree=0.8, scale_pos_weight=(1 - pos_ratio) / pos_ratio,
                         eval_metric='logloss', n_jobs=-1, random_state=seed, tree_method='hist')


def lr_model(C=0.5): return LogisticRegression(max_iter=3000, C=C, class_weight='balanced')


def youden(y, p, w):
    f, t, th = roc_curve(y, p, sample_weight=w); return float(th[np.argmax(t - f)])


def wsens(y, p, t, w):
    pos = y == 1; return w[pos & (p >= t)].sum() / max(w[pos].sum(), 1e-12)


class ScoreModel:
    """Wraps a fitted model so every model has .score(D, idx) -> risk score (higher = more likely)."""
    def __init__(self, f, kind='score'): self.f, self.kind = f, kind
    def score(self, D, idx): return self.f(D, idx)


# ---------------- common models (survey-weighted) ----------------
def fit_common(D, tr, seed, which):
    X, y, w = D.Xf(tr), D.y(tr), wnorm(D.w(tr)); p = y.mean(); out = {}
    if 'XGB no weights' in which:
        m = xgb_model(p, seed).fit(X, y); out['XGB no weights'] = ScoreModel(lambda D, i, m=m: m.predict_proba(D.Xf(i))[:, 1]); out['_xgb_now'] = m
    if 'XGB (w)' in which:
        m = xgb_model(p, seed).fit(X, y, sample_weight=w); out['XGB (w)'] = ScoreModel(lambda D, i, m=m: m.predict_proba(D.Xf(i))[:, 1]); out['_xgb_w'] = m
    if 'LR (w)' in which:
        m = lr_model().fit(X, y, sample_weight=w); out['LR (w)'] = ScoreModel(lambda D, i, m=m: m.decision_function(D.Xf(i))); out['_lr'] = m
    if 'RF (w)' in which:
        m = RandomForestClassifier(n_estimators=100 if FAST else 300, min_samples_leaf=20, max_features='sqrt',
                                   class_weight='balanced', n_jobs=-1, random_state=seed).fit(X, y, sample_weight=w)
        out['RF (w)'] = ScoreModel(lambda D, i, m=m: m.predict_proba(D.Xf(i))[:, 1]); out['_rf'] = m
    if 'LightGBM (w)' in which:
        import lightgbm as lgb
        m = lgb.LGBMClassifier(n_estimators=N_TREES, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, scale_pos_weight=(1 - p) / p, random_state=seed, verbose=-1,
                               n_jobs=-1).fit(X, y, sample_weight=w)
        out['LightGBM (w)'] = ScoreModel(lambda D, i, m=m: m.predict_proba(D.Xf(i))[:, 1]); out['_lgb'] = m
    if 'Stacking (w)' in which:     # standard stacking (B3): random 5-fold CV, not survey-aware folds
        est = [('lr', lr_model()),
               ('rf', RandomForestClassifier(n_estimators=60 if FAST else 150, min_samples_leaf=20, max_samples=0.5,
                                             class_weight='balanced', n_jobs=-1, random_state=seed)),
               ('xgb', xgb_model(p, seed))]
        m = StackingClassifier(est, final_estimator=lr_model(), cv=3 if FAST else 5, stack_method='predict_proba',
                               n_jobs=1).fit(X, y, sample_weight=w)
        out['Stacking (w)'] = ScoreModel(lambda D, i, m=m: m.predict_proba(D.Xf(i))[:, 1])
    if 'MLP (w)' in which:          # neural-network baseline: 2 hidden layers, survey weights x class balance
        sw = w * np.where(y == 1, (1 - p) / p, 1.0); sw = sw / sw.mean()
        m = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, batch_size=512, learning_rate_init=1e-3,
                          max_iter=30 if FAST else 100, early_stopping=True, n_iter_no_change=5,
                          random_state=seed).fit(X, y, sample_weight=sw)
        out['MLP (w)'] = ScoreModel(lambda D, i, m=m: m.predict_proba(D.Xf(i))[:, 1])
    if 'Linear SVM (w)' in which:
        m = LinearSVC(C=0.05, dual=False, class_weight='balanced', max_iter=3000).fit(X, y, sample_weight=w)
        out['Linear SVM (w)'] = ScoreModel(lambda D, i, m=m: m.decision_function(D.Xf(i)))
    if 'Voting (w)' in which and all(k in out for k in ['_lr', '_rf', '_xgb_w', '_lgb']):
        ms = [out['_lr'], out['_rf'], out['_xgb_w'], out['_lgb']]   # soft voting = mean predicted probability
        out['Voting (w)'] = ScoreModel(lambda D, i, ms=ms: np.mean([m.predict_proba(D.Xf(i))[:, 1] for m in ms], 0))
    return out


def voting_from_predictions(P):
    """Soft voting from SAVED predictions (LR stores log-odds -> probability with the logistic function)."""
    parts = [1 / (1 + np.exp(-P['LR (w)'].astype(float))), P['RF (w)'], P['XGB (w)'], P['LightGBM (w)']]
    return np.mean([np.asarray(x, float) for x in parts], 0).astype(np.float32)


def fit_xgb_tuned(D, tr, va, seed):
    """Small grid search for XGB (same budget idea a reviewer expects for a strong baseline)."""
    X, y, w = D.Xf(tr), D.y(tr), wnorm(D.w(tr)); Xv, yv, wv = D.Xf(va), D.y(va), D.w(va)
    grid = [(d_, l_, n_) for d_ in (3, 5, 7) for l_ in (0.03, 0.1) for n_ in ((100, 300) if FAST else (200, 500))]
    best = None
    for d_, l_, n_ in grid:
        m = xgb_model(y.mean(), seed, n=n_, depth=d_, lr=l_).fit(X, y, sample_weight=w)
        auc = fast_auc(m.predict_proba(Xv)[:, 1], yv, wv)
        if best is None or auc > best[0]: best = (auc, m, (d_, l_, n_))
    m = best[1]; m.best_params_ = best[2]
    return ScoreModel(lambda D, i, m=m: m.predict_proba(D.Xf(i))[:, 1]), m


def fit_xgb_bag(D, tr, seed):
    """5 XGB models on the same cluster folds as SAFS, averaged: tests whether SAFS's stability is just averaging."""
    folds = D.cluster_folds(tr, K_FOLDS, seed + 11); ms = []
    for k in range(K_FOLDS):
        ii = tr[folds != k]; ms.append(xgb_model(D.y(ii).mean(), seed).fit(D.Xf(ii), D.y(ii), sample_weight=wnorm(D.w(ii))))
    f = lambda D, i: np.mean([m.predict(D.Xf(i), output_margin=True) for m in ms], 0)
    return ScoreModel(f), ms


# ---------------- published fairness methods ----------------
def kamiran_calders_weights(groups, y, w):
    """Reweighing (Kamiran & Calders 2012), computed with survey weights: w * P(A)P(Y) / P(A,Y)."""
    df = pd.DataFrame({'a': groups, 'y': y, 'w': w}); W = w.sum()
    pa = df.groupby('a').w.sum() / W; py = df.groupby('y').w.sum() / W; pay = df.groupby(['a', 'y']).w.sum() / W
    f = np.array([pa[a] * py[yy] / pay[(a, yy)] for a, yy in zip(groups, y)])
    return w * f


def fit_reweighing(D, tr, seed):
    g = D.joint_groups(tr); y = D.y(tr); w = kamiran_calders_weights(g, y, wnorm(D.w(tr)))
    m = xgb_model(y.mean(), seed).fit(D.Xf(tr), y, sample_weight=w)
    return ScoreModel(lambda D, i, m=m: m.predict_proba(D.Xf(i))[:, 1]), m


def weighted_resample(D, idx, seed, n=None):
    """fairlearn reductions/post-processing ignore sample weights for their constraints, so we apply the survey
    weights by drawing a weighted bootstrap sample (probability proportional to the survey weight)."""
    w = D.w(idx); r = np.random.default_rng(seed)
    return np.sort(r.choice(idx, n or len(idx), replace=True, p=w / w.sum()))


def fit_expgrad(D, tr, seed):
    from fairlearn.reductions import ExponentiatedGradient, TruePositiveRateParity
    rs = weighted_resample(D, tr, seed)
    g_rs = D.joint_groups(rs, ref_idx=tr)
    ref_groups = pool_for_postprocessing(g_rs, D.y(rs))(g_rs)       # every group has both labels
    eg = ExponentiatedGradient(xgb_model(D.y(rs).mean(), seed, n=80 if FAST else 150),
                               TruePositiveRateParity(), eps=0.02, max_iter=15 if FAST else 30)
    eg.fit(D.Xf(rs), D.y(rs), sensitive_features=ref_groups)
    lab = lambda D, i: eg.predict(D.Xf(i), random_state=seed).astype(float)
    prob = lambda D, i: eg._pmf_predict(D.Xf(i))[:, 1]
    return ScoreModel(lab, kind='label'), ScoreModel(prob)


class _F64(ClassifierMixin, BaseEstimator):
    """fairlearn ThresholdOptimizer needs float64 probabilities under pandas 3."""
    def __init__(self, m=None): self.m = m
    def fit(self, X, y, **k): self.classes_ = np.array([0, 1]); return self
    def predict_proba(self, X): return self.m.predict_proba(X).astype(np.float64)
    def predict(self, X): return (self.predict_proba(X)[:, 1] > 0.5).astype(int)


def pool_for_postprocessing(g_fit, y_fit, min_each=10):
    """Post-processing needs every group to contain both depressed and non-depressed people.
    Small cells are pooled: cell -> 'band|other' -> the largest valid group of the same age band
    (-> the largest valid group overall). Returns a function that maps any group label (also labels never
    seen during fitting) the same way, so fitting and prediction use identical groups."""
    g_fit = np.asarray(g_fit); y_fit = np.asarray(y_fit)
    def ok_set(g):
        t = pd.crosstab(g, y_fit)
        return {k for k in t.index if t.shape[1] == 2 and t.loc[k].min() >= min_each}
    band = lambda x: x.split('|')[0]
    ok1 = ok_set(g_fit)
    lvl2 = np.array([x if x in ok1 else band(x) + '|other' for x in g_fit])
    ok2 = ok_set(lvl2)
    ok = ok1 | ok2
    sizes = pd.Series(lvl2).value_counts()
    sizes = sizes[sizes.index.isin(ok)]
    if not len(sizes):                          # tiny data: one group for everyone
        return lambda g: np.array(['ALL'] * len(g))
    fallback = {}
    for x in sizes.index:                       # sizes sorted large -> small
        fallback.setdefault(band(x), x)
    overall = sizes.index[0]
    def mapper(g):
        out = []
        for x in g:
            if x in ok1: out.append(x); continue
            b = band(x) + '|other'
            out.append(b if b in ok2 else fallback.get(band(x), overall))
        return np.array(out)
    return mapper


def fit_threshold_optimizer(D, xgb_w, tr, va, seed):
    from fairlearn.postprocessing import ThresholdOptimizer
    rs = weighted_resample(D, va, seed)
    mapper = pool_for_postprocessing(D.joint_groups(rs, ref_idx=tr), D.y(rs))
    e = _F64(xgb_w).fit(None, None)
    to = ThresholdOptimizer(estimator=e, constraints='true_positive_rate_parity', objective='balanced_accuracy_score',
                            prefit=True, predict_method='predict_proba')
    to.fit(D.Xf(rs), D.y(rs), sensitive_features=mapper(D.joint_groups(rs, ref_idx=tr)))
    lab = lambda D, i: to.predict(D.Xf(i), sensitive_features=mapper(D.joint_groups(i, ref_idx=tr)),
                                  random_state=seed).astype(float)
    return ScoreModel(lab, kind='label')


def fit_fairgbm(D, tr, va, seed, grid=(0.001, 0.005, 0.01, 0.05)):
    """FairGBM (Cruz et al. 2023) with FNR (= sensitivity) parity over the joint groups.
    FairGBM does not implement sample weights for its constrained objective ("not implemented yet"), so survey
    weights are applied by weighted resampling (same as for the fairlearn methods). Its Lagrange-multiplier
    learning rate is unstable on rare outcomes, so we pick it from a small grid by the best VALIDATION
    worst-group sensitivity at 70% specificity (this gives FairGBM its best shot on our main fairness metric)."""
    from fairgbm import FairGBMClassifier
    rs = weighted_resample(D, tr, seed)
    codes = pd.factorize(D.joint_groups(rs, ref_idx=tr))[0]
    Xr = pd.DataFrame(D.Xf(rs)); Xv = pd.DataFrame(D.Xf(va)); yv, wv = D.y(va), D.w(va); GI = GroupIndex(D, va)
    best = None
    for mlr in grid:
        m = FairGBMClassifier(constraint_type='FNR', n_estimators=N_TREES, learning_rate=0.05, num_leaves=31,
                              multiplier_learning_rate=mlr, random_state=seed, verbose=-1)
        # DataFrame input avoids FairGBM's old scikit-learn input check (breaks with scikit-learn >= 1.8)
        m.fit(Xr, D.y(rs), constraint_group=codes)
        p = m.predict_proba(Xv)[:, 1]
        crit = metrics(yv, p >= thr_at_spec(yv, p, wv, 0.7), wv, GI, inter=False)['worst_group_sens']
        crit = -1 if np.isnan(crit) else crit
        if best is None or crit > best[0]: best = (crit, m, mlr)
    m = best[1]; m.best_mlr_ = best[2]
    return ScoreModel(lambda D, i, m=m: m.predict_proba(pd.DataFrame(D.Xf(i)))[:, 1]), m


# ---------------- SAFS (ours) ----------------
class SAFS:
    """Survey-Aware Fair Stacking.
    level 0 : survey-weighted global XGB + LR (averaged) and one LR per view, cross-fitted on SURVEY CLUSTERS
    level 1 : strongly regularized logistic meta-model + age-band terms, survey-weighted, with iterative
              fairness reweighting of depressed people in groups whose sensitivity is below average
    explain : exact additive explanations (TreeSHAP + linear terms pushed through the linear meta-model)
    Flags allow every component to be switched off for the ablation study."""

    def __init__(self, seed, weighted=True, crossfit=True, use_views=True, use_band=True,
                 fair_groups=('g_age', 'g_race', 'g_pov'), iters=5, cap=3.0):
        self.seed, self.weighted, self.crossfit = seed, weighted, crossfit
        self.use_views, self.use_band, self.fair_groups = use_views, use_band, list(fair_groups)
        self.iters, self.cap = iters, cap

    def _w(self, D, idx):
        w = D.w(idx) if self.weighted else np.ones(len(idx))
        wm = getattr(self, 'wmult_', None)               # optional per-row multipliers (e.g. Rao-Wu bootstrap)
        if wm is not None: w = w * wm[idx]
        return wnorm(w)

    def _fit_one(self, D, idx):
        X, y, w = D.Xf(idx), D.y(idx), self._w(D, idx)
        return {'g_xgb': xgb_model(y.mean(), self.seed).fit(X, y, sample_weight=w),
                'g_lr': lr_model().fit(X, y, sample_weight=w), 'mu': X.mean(0),
                'views': {k: lr_model().fit(X[:, c], y, sample_weight=w) for k, c in D.VIEW_COLS.items()}
                if self.use_views else {}}

    def _scores_one(self, D, fm, X):
        S = {'g_xgb': fm['g_xgb'].predict(X, output_margin=True), 'g_lr': fm['g_lr'].decision_function(X)}
        for k, c in D.VIEW_COLS.items():
            if k in fm['views']: S['view_' + k] = fm['views'][k].decision_function(X[:, c])
        return S

    def fit_base(self, D, idx):
        self.train_idx = idx
        if not self.crossfit:                       # ablation: in-sample level-0 scores (leaky stacking)
            fm = self._fit_one(D, idx); self.folds_models = [fm]; self.oof = self._scores_one(D, fm, D.Xf(idx))
            return self
        folds = D.cluster_folds(idx, K_FOLDS, self.seed + 11)
        self.folds_models, self.oof = [], None
        for k in range(K_FOLDS):
            fm = self._fit_one(D, idx[folds != k]); self.folds_models.append(fm)
            S = self._scores_one(D, fm, D.Xf(idx[folds == k]))
            if self.oof is None: self.oof = {n: np.zeros(len(idx)) for n in S}
            for n in S: self.oof[n][folds == k] = S[n]
        return self

    def base_scores(self, D, idx):
        X = D.Xf(idx); allS = [self._scores_one(D, fm, X) for fm in self.folds_models]
        return {n: np.mean([S[n] for S in allS], 0) for n in allS[0]}

    def design(self, D, idx, S=None):
        S = dict(S if S is not None else self.base_scores(D, idx))
        S['global'] = 0.5 * (S['g_xgb'] + S['g_lr'])
        names = ['global'] + ([n for n in S if n.startswith('view_')] if self.use_views else [])
        Z = np.column_stack([S[n] for n in names])
        if self.use_band:
            band = D.meta['band'].values[idx]
            Z = np.column_stack([Z] + [(band == b).astype(float) for b in D.BANDS[1:]])
            names = names + [f'band_{b}' for b in D.BANDS[1:]]
        self.names = names
        return Z

    def fit_meta(self, D, idx):
        Z, y, w = self.design(D, idx, self.oof), D.y(idx), self._w(D, idx)
        gdf = D.meta.iloc[idx][self.fair_groups] if self.fair_groups else pd.DataFrame(index=range(len(idx)))
        f = np.ones(len(y)); self.trace = []
        for it in range(self.iters if self.fair_groups else 0):
            m = LogisticRegression(max_iter=3000, C=META_C, class_weight='balanced').fit(Z, y, sample_weight=w * f)
            p = m.predict_proba(Z)[:, 1]; t = youden(y, p, w); se_all = wsens(y, p, t, w)
            for g in gdf:
                col = gdf[g].values
                for lev in pd.unique(col):
                    if lev in D.SKIP: continue
                    gm = col == lev
                    if (y[gm] == 1).sum() < 30: continue
                    se = wsens(y[gm], p[gm], t, w[gm])
                    if se < se_all: f[gm & (y == 1)] *= se_all / max(se, 0.05)
            f = np.minimum(f, self.cap); self.trace.append(float(f.max()))
        self.meta_ = LogisticRegression(max_iter=3000, C=META_C, class_weight='balanced').fit(Z, y, sample_weight=w * f)
        self.fair_w = f
        return self

    def fit(self, D, idx, wmult=None):
        """Fit on rows idx. wmult (optional, same length as idx): non-negative per-row weight multipliers, used as
        training weights together with the survey weights (e.g. fractional Rao-Wu bootstrap multipliers; they must
        not be rounded). Rows with multiplier 0 should be left out of idx."""
        if wmult is None: self.wmult_ = None
        else:
            wmult = np.asarray(wmult, float); assert len(wmult) == len(idx) and (wmult > 0).all()
            self.wmult_ = np.zeros(len(D.meta)); self.wmult_[idx] = wmult
        return self.fit_base(D, idx).fit_meta(D, idx)

    def variant(self, D, **kw):
        """Re-use this model's level-0 (already cross-fitted) and refit only the meta-model with other settings.
        Valid for ablations that change only level 1 (fairness reweighting, age term, views used, fair groups)."""
        new = copy.copy(self)
        for k, v in kw.items(): setattr(new, k, list(v) if k == 'fair_groups' else v)
        return new.fit_meta(D, self.train_idx)
    def score(self, D, idx): return self.meta_.decision_function(self.design(D, idx))

    def explain(self, D, idx):
        X, band = D.Xf(idx), D.meta['band'].values[idx]
        a = dict(zip(self.names, self.meta_.coef_[0])); ax = al = 0.5 * a['global']
        phi = np.zeros((len(idx), len(D.VAR_LIST)))
        for fm in self.folds_models:
            cx = fm['g_xgb'].get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
            phi += ax * (cx[:, :-1] @ D.M) + al * (((X - fm['mu']) * fm['g_lr'].coef_[0]) @ D.M)
            for k, c in D.VIEW_COLS.items():
                if self.use_views and k in fm['views']:
                    phi += a['view_' + k] * (((X[:, c] - fm['mu'][c]) * fm['views'][k].coef_[0]) @ D.M[c])
        phi /= len(self.folds_models)
        if self.use_band:
            bterm = sum(a[f'band_{b}'] * (band == b) for b in D.BANDS[1:])
            phi[:, D.AGE_J] += bterm - bterm.mean()
        return phi


SAFS_LEVEL1_ONLY = {'fair_groups', 'use_band', 'use_views'}   # ablations that can share the level-0 models
SAFS_VARIANTS = {   # name -> kwargs  (first one = full method)
    'SAFS (ours)': {},
    'SAFS - survey weights': {'weighted': False},
    'SAFS - cross-fitting': {'crossfit': False},
    'SAFS - fairness reweighting': {'fair_groups': ()},
    'SAFS - views': {'use_views': False},
    'SAFS - age term': {'use_band': False},
    'SAFS fair=age only': {'fair_groups': ('g_age',)},
}


def tree_shap(model, D, idx):
    """Exact TreeSHAP for xgboost / lightgbm models, summed from one-hot columns to variables."""
    X = D.Xf(idx)
    if hasattr(model, 'get_booster'):
        c = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    else:
        c = model.booster_.predict(pd.DataFrame(X) if 'fairgbm' in type(model).__module__ else X, pred_contrib=True)
    return c[:, :-1] @ D.M


# =====================================================================================
# 4. METRICS (fast, survey-weighted, bootstrap-friendly)
# =====================================================================================
def fast_auc(score, y, w, order=None):
    o = np.argsort(score, kind='mergesort') if order is None else order
    s, yy, ww = score[o], y[o], w[o]
    starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    wp = np.add.reduceat(ww * (yy == 1), starts); wn = np.add.reduceat(ww * (yy == 0), starts)
    below = np.cumsum(wn) - wn
    Wp, Wn = wp.sum(), wn.sum()
    return float((wp * (below + 0.5 * wn)).sum() / (Wp * Wn)) if Wp > 0 and Wn > 0 else np.nan


def fast_ap(score, y, w, order=None):
    o = np.argsort(-score, kind='mergesort') if order is None else order[::-1]
    s, yy, ww = score[o], y[o], w[o]
    starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    tp = np.cumsum(np.add.reduceat(ww * (yy == 1), starts)); fp = np.cumsum(np.add.reduceat(ww * (yy == 0), starts))
    dtp = np.diff(np.r_[0, tp]); return float((dtp * tp / np.maximum(tp + fp, 1e-12)).sum() / max(tp[-1], 1e-12))


class GroupIndex:
    """Pre-coded groups for one test set (makes per-group metrics a few bincounts)."""
    def __init__(self, D, idx):
        self.codes, self.levels, self.valid = {}, {}, {}
        for g in D.FAIR_GROUPS + D.INTER_GROUPS + ['g_alone']:
            c, lev = pd.factorize(D.meta[g].values[idx]); self.codes[g], self.levels[g] = c, list(lev)
            self.valid[g] = np.array([not any(s in D.SKIP for s in str(l).split('|')) for l in lev])
        self.age65 = (D.meta['g_age'].values[idx] == '65+')
        self.with_others = (D.meta['g_alone'].values[idx] == 'Lives with others')


def metrics(y, pred, w, GI, cnt=None, score=None, order=None, fair_groups=None, inter=True):
    """pred: boolean decisions. w: survey weights (times bootstrap counts). cnt: bootstrap counts (for min-size rules)."""
    cnt = np.ones(len(y)) if cnt is None else cnt
    pos, neg = y == 1, y == 0
    out = {}
    if score is not None:
        out['AUROC'] = fast_auc(score, y, w, order); out['AUPRC'] = fast_ap(score, y, w, order)
    Wp, Wn = w[pos].sum(), w[neg].sum()
    tp, fp = w[pos & pred].sum(), w[neg & pred].sum()
    out['sens'], out['spec'] = tp / Wp, 1 - fp / Wn
    out['PPV'] = tp / max(tp + fp, 1e-12)
    worst, fprmax = [], []
    groups = (fair_groups or ['g_age', 'g_race', 'g_sex', 'g_pov']) + (['g_agexsex', 'g_racexsex'] if inter else [])
    for g in groups:
        c, L = GI.codes[g], len(GI.levels[g])
        P = np.bincount(c, w * pos, L); TP = np.bincount(c, w * (pos & pred), L)
        N = np.bincount(c, w * neg, L); FP = np.bincount(c, w * (neg & pred), L)
        nP = np.bincount(c, cnt * pos, L); nN = np.bincount(c, cnt * neg, L)
        ok_t = GI.valid[g] & (nP >= MIN_POS); ok_f = GI.valid[g] & (nN >= MIN_NEG)
        tpr = np.where(ok_t, TP / np.maximum(P, 1e-12), np.nan); fpr = np.where(ok_f, FP / np.maximum(N, 1e-12), np.nan)
        for j, lev in enumerate(GI.levels[g]):
            if GI.valid[g][j] and g in ('g_age', 'g_race', 'g_sex', 'g_pov'):
                out[f'{g}_sens:{lev}'] = tpr[j]; out[f'{g}_fpr:{lev}'] = fpr[j]
        if np.sum(~np.isnan(tpr)) > 1:
            out[f'{g}_gap'] = np.nanmax(tpr) - np.nanmin(tpr); out[f'{g}_worst'] = np.nanmin(tpr)
        else:
            out[f'{g}_gap'] = out[f'{g}_worst'] = np.nan
        out[f'{g}_fprgap'] = np.nanmax(fpr) - np.nanmin(fpr) if np.sum(~np.isnan(fpr)) > 1 else np.nan
        out[f'{g}_eodds'] = np.nanmax([out[f'{g}_gap'], out[f'{g}_fprgap']])
        if g in ('g_age', 'g_race', 'g_sex', 'g_pov'):
            worst.append(out[f'{g}_worst']); fprmax.append(out[f'{g}_fprgap'])
    out['worst_group_sens'] = np.nanmin(worst)
    out['max_tpr_gap'] = np.nanmax([out[f'{g}_gap'] for g in ('g_age', 'g_race', 'g_sex', 'g_pov')])
    out['max_fpr_gap'] = np.nanmax(fprmax)
    m = GI.age65 & GI.with_others & pos
    out['sens_65+_with_others'] = w[m & pred].sum() / w[m].sum() if cnt[m].sum() >= MIN_POS else np.nan
    return out


# ---------- thresholds ----------
def wquantile(x, w, q):
    o = np.argsort(x); cw = np.cumsum(w[o]) / w.sum(); return float(x[o][min(np.searchsorted(cw, q), len(o) - 1)])


def thr_at_spec(y, p, w, spec):
    neg = y == 0; return wquantile(p[neg], w[neg], spec)


def group_thr_matched(p, y, w, g, spec, min_pos=20):
    """Hardt-style equal-opportunity thresholds: the SAME sensitivity in every group, chosen so that the overall
    specificity equals `spec` (so no method buys sensitivity with extra false alarms)."""
    levels = [l for l in pd.unique(g) if ((g == l) & (y == 1)).sum() >= min_pos]
    best = None
    for target in np.linspace(0.20, 0.995, 160):
        th = {}
        for l in levels:
            m = (g == l) & (y == 1); ps, ws_ = p[m], w[m]; o = np.argsort(-ps); cw = np.cumsum(ws_[o]) / ws_.sum()
            th[l] = float(ps[o][min(np.searchsorted(cw, target), len(o) - 1)])
        fb = float(np.median(list(th.values()))) if th else 0.5
        t_arr = np.array([th.get(x, fb) for x in g]); neg = y == 0
        sp = w[neg & (p < t_arr)].sum() / w[neg].sum()
        if best is None or abs(sp - spec) < best[0]: best = (abs(sp - spec), th, fb)
    return best[1], best[2]


def apply_thr(t, g=None):
    if isinstance(t, tuple):
        th, fb = t; return np.array([th.get(x, fb) for x in g])
    return t


# =====================================================================================
# 5. DESIGN-BASED PAIRED BOOTSTRAP + HOLM
# =====================================================================================
def collapse_strata(stratum, cluster):
    """Merge strata so that every stratum has at least 2 PSUs in this sample (collapsed strata).
    Strata are sorted by their code; a stratum with a single sample PSU is joined with the next one,
    and a last single PSU joins the previous group. Needed because the splits are random over PSUs:
    in NSDUH (2 PSUs per stratum) most strata keep only one PSU in a given part, and a single-PSU
    stratum adds no variance to a within-stratum bootstrap or a linearised variance."""
    stratum = np.asarray(stratum).astype(str); cluster = np.asarray(cluster).astype(str)
    npsu = pd.DataFrame({'s': stratum, 'c': cluster}).drop_duplicates().groupby('s').c.nunique().sort_index()
    group, cur, cnt, gid = {}, [], 0, 0
    for s_, n in npsu.items():
        cur.append(s_); cnt += n
        if cnt >= 2:
            for x in cur: group[x] = gid
            gid += 1; cur, cnt = [], 0
    if cur:
        g = gid - 1 if gid > 0 else 0
        for x in cur: group[x] = g
    m = {s_: f'C{group[s_]}' for s_ in npsu.index}
    return np.array([m[s_] for s_ in stratum])


def lin_var_ratio(num_w, den_w, stratum, cluster):
    """Taylor-linearised, with-replacement PSU-within-stratum variance of sum(num_w)/sum(den_w).
    Domain estimation: pass full-sample arrays with zeros for non-members. Pass collapsed strata."""
    R = num_w.sum() / den_w.sum(); z = (num_w - R * den_w) / den_w.sum()
    cid, uc = pd.factorize(np.asarray(cluster).astype(str)); zc = np.bincount(cid, weights=z, minlength=len(uc))
    cs = pd.Series(np.asarray(stratum).astype(str)).groupby(cid).first().values
    sf, _ = pd.factorize(cs); nh = np.bincount(sf); zb = np.bincount(sf, weights=zc) / nh; ok = nh[sf] > 1
    return float((nh[sf][ok] / (nh[sf][ok] - 1) * (zc[ok] - zb[sf][ok]) ** 2).sum())


class ClusterBootstrap:
    """Survey bootstrap of PSUs within strata. counts() returns per-row weight multipliers.

    method='raowu' (default, used for all bootstrap results in the paper, nb27-nb28): strata with a single
    sample PSU are first merged (collapse_strata); then in each stratum n_h - 1 PSUs are drawn with
    replacement and their weights multiplied by n_h / (n_h - 1) (Rao-Wu rescaling bootstrap).
    method='naive': the original version (draw n_h PSUs with replacement within the original strata).
    It leaves single-PSU strata unchanged and understates the variance; it is kept only so that the
    saved outputs of nb7-nb23 can be reproduced exactly. Set SAFS_BOOT=naive to make it the default."""
    def __init__(self, D, idx, seed=0, method=None, collapse=True):
        method = method or os.environ.get('SAFS_BOOT', 'raowu')
        cl = np.asarray(D.meta['cluster'].values[idx]).astype(str); st = np.asarray(D.meta['stratum'].values[idx]).astype(str)
        if method == 'raowu' and collapse: st = collapse_strata(st, cl)
        self.cid, uc = pd.factorize(cl)
        cl_str = pd.Series(st).groupby(self.cid).first().values
        order = np.argsort(cl_str, kind='mergesort'); self.sorted_cl = order
        s_sorted = cl_str[order]; starts = np.r_[0, np.flatnonzero(s_sorted[1:] != s_sorted[:-1]) + 1]
        sizes = np.diff(np.r_[starts, len(s_sorted)])
        self.start_of = np.repeat(starts, sizes); self.size_of = np.repeat(sizes, sizes)
        self.C = len(uc); self.r = np.random.default_rng(seed); self.method = method
        if method == 'raowu':
            n = self.size_of.astype(float); self.wts = np.where(n > 1, n / np.maximum(n - 1, 1), 1.0)
            self.wts[(np.arange(self.C) == self.start_of) & (self.size_of > 1)] = 0.0   # n_h - 1 draws per stratum
        elif method == 'naive':
            self.wts = np.ones(self.C)
        else:
            raise ValueError(method)

    def counts(self):
        pick = self.start_of + np.floor(self.r.random(self.C) * self.size_of).astype(int)
        cc = np.bincount(self.sorted_cl[pick], weights=self.wts, minlength=self.C)
        return cc[self.cid].astype(float)


def holm(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); adj = np.empty(n); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (n - k) * p[i])); adj[i] = run
    return adj


# =====================================================================================
# 6. EXPLANATION STABILITY
# =====================================================================================
def esi(phis):
    """Explanation Stability Index: per person, the mean pairwise Spearman correlation of the variable attributions
    across training seeds. phis: list of (n, n_vars) arrays (same people, different seeds)."""
    R = [np.apply_along_axis(rankdata, 1, P) for P in phis]; sc = []
    for a, b in combinations(range(len(R)), 2):
        x = R[a] - R[a].mean(1, keepdims=True); z = R[b] - R[b].mean(1, keepdims=True)
        sc.append((x * z).sum(1) / np.sqrt((x ** 2).sum(1) * (z ** 2).sum(1) + 1e-12))
    return np.mean(sc, 0)


def topk_agreement(phis, k=5):
    """Share of the top-k variables (by |attribution|) shared between two seeds, averaged over pairs and people."""
    T = [np.argsort(-np.abs(P), 1)[:, :k] for P in phis]; sc = []
    for a, b in combinations(range(len(T)), 2):
        sc.append(np.array([len(set(x) & set(z)) / k for x, z in zip(T[a], T[b])]))
    return np.mean(sc, 0)


def balanced_sample(D, idx, per_age, seed):
    m = D.meta.iloc[idx]; picked = []
    for a, g in m.groupby('g_age'):
        if a in D.SKIP: continue
        picked.append(np.asarray(idx)[np.flatnonzero(m['g_age'].values == a)][
            np.random.default_rng(seed).permutation((m['g_age'].values == a).sum())[:per_age]])
    S = np.sort(np.concatenate(picked))
    # survey weights re-scaled so each age group keeps its population share
    pop = m.groupby('g_age').W.sum(); sam = D.meta.iloc[S].groupby('g_age').W.sum()
    ws = D.meta['W'].values[S] * D.meta['g_age'].iloc[S].map(pop / sam).astype(float).values
    return S, ws
