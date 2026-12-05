####################################################################################################
# Cell 11 – Model-size check: ResNet-18 and ResNet-101 (run after Cells 1–5; safe to re-run)
####################################################################################################
# Repeats the key configurations with a smaller and a larger model. Everything else is identical to
# the paper (112 px, SGD momentum 0.9, weight decay 1e-5, batch 32, LR 0.03, 2 local epochs,
# 100 rounds, 8 sites, bf16). Each model's results go to their OWN folder, so the paper's ResNet-50
# results are never skipped, overwritten or mixed in:
#     <results folder>/backbone_resnet101/      <results folder>/backbone_resnet18/
# Runs per model (12): FedAvg on S3, S4, S0 and FedLC on S3, seeds 1-3. The S3/S4/FedLC runs come
# first because the pass/fail rules need them; S0 comes last.
# About 25-35 min per ResNet-101 run and 4-6 min per ResNet-18 run on an A100 (7-8 hours in all).
# Two tabs: put ['resnet101'] in one and ['resnet18'] in the other - they write to different folders.
BACKBONES_TO_RUN = ['resnet101', 'resnet18']
CHECK_SEEDS = [1, 2, 3]
CHECK_CONFIGS = [('fedavg', 'S3'), ('fedavg', 'S4'), ('fedlc', 'S3'), ('fedavg', 'S0')]

RESULTS_MAIN = globals().get('RESULTS_MAIN', RESULTS)     # the paper's folder (kept even if re-run)
MODEL_MAIN = globals().get('MODEL_MAIN', MODEL_NAME)      # 'resnet50'

# Every supported backbone and its ImageNet weights. An unknown name now stops with an error
# (the old Cell 5 silently built ResNet-18 for any name other than 'resnet50').
BACKBONES = {'resnet18':  ('resnet18',  'ResNet18_Weights',  'IMAGENET1K_V1', 11.18e6),   # no V2 weights exist
             'resnet50':  ('resnet50',  'ResNet50_Weights',  'IMAGENET1K_V2', 23.53e6),
             'resnet101': ('resnet101', 'ResNet101_Weights', 'IMAGENET1K_V2', 42.52e6)}   # params with a 10-class layer

def build_model(seed):
    # Same as Cell 5 for ResNet-50 (same seed, same weights, same new 10-class layer); adds ResNet-101.
    if MODEL_NAME not in BACKBONES:
        raise ValueError(f'Unknown MODEL_NAME {MODEL_NAME!r}; use one of {list(BACKBONES)}')
    torch.manual_seed(seed)                       # every method starts from the same weights
    fn, wcls, wname, _ = BACKBONES[MODEL_NAME]
    w = getattr(getattr(torchvision.models, wcls), wname) if PRETRAINED else None
    m = getattr(torchvision.models, fn)(weights=w)
    m.fc = nn.Linear(m.fc.in_features, 10)
    return m.to(DEVICE).to(memory_format=torch.channels_last)

def bb_folder(bb):
    return RESULTS_MAIN if bb == MODEL_MAIN else f'{RESULTS_MAIN}/backbone_{bb}'

# The paper's settings must be in use (Cell 5 loads them from tuning.json in the main results folder).
assert MODEL_NAME == MODEL_MAIN and RESULTS == RESULTS_MAIN, 'Run Cells 1-5 first, in this session'
assert (LR, MOMENTUM, HP['fedlc_tau'], ROUNDS, LOCAL_EPOCHS) == (0.03, 0.9, 1.0, 100, 2), \
    f'Settings differ from the paper: LR {LR}, momentum {MOMENTUM}, tau {HP["fedlc_tau"]}, rounds {ROUNDS}, local epochs {LOCAL_EPOCHS}'
print(f'Settings: LR = {LR}, momentum = {MOMENTUM}, FedLC tau = {HP["fedlc_tau"]}, rounds = {ROUNDS}, '
      f'local epochs = {LOCAL_EPOCHS}, batch = {BATCH_SIZE}, image = {IMG_SIZE}px, bf16 = {USE_BF16}')
t_all, n_done = time.time(), 0
try:
    for bb in BACKBONES_TO_RUN:
        MODEL_NAME, RESULTS = bb, bb_folder(bb)
        os.makedirs(RESULTS, exist_ok=True)
        # make sure the right network is built before spending GPU time on it
        n_par = sum(p.numel() for p in build_model(1).parameters())
        expected = BACKBONES[bb][3]
        assert abs(n_par - expected) / expected < 0.02, f'{bb}: {n_par:,} parameters, expected about {expected:,.0f}'
        print(f'\n##### {bb}: {n_par / 1e6:.1f} M parameters, weights {BACKBONES[bb][2] if PRETRAINED else "none"} '
              f'-> {RESULTS}')
        todo = [(m, s, sd) for m, s in CHECK_CONFIGS for sd in CHECK_SEEDS
                if not os.path.exists(f'{RESULTS}/{m}_{s}_seed{sd}.json')]
        print(f'{len(todo)} runs still to do for {bb}')
        for i, (m, s, sd) in enumerate(todo, 1):
            print(f'\n=== {bb} [{i}/{len(todo)}] {m} {s} seed {sd} ===')
            t0 = time.time()
            run_fl(m, s, sd, f'{m}_{s}_seed{sd}')
            n_done += 1
            mins = (time.time() - t0) / 60
            print(f'  {mins:.0f} min for this run; about {mins * (len(todo) - i) / 60:.1f} h left for {bb}')
finally:                                          # always put the paper's settings back
    MODEL_NAME, RESULTS = MODEL_MAIN, RESULTS_MAIN
print(f'\nMODEL-SIZE CHECK DONE ({n_done} runs this session, {(time.time() - t_all) / 3600:.1f} h). '
      f'Settings back to {MODEL_NAME}, results folder {RESULTS}')


####################################################################################################
# Cell 11b – Model-size check: results and the three pass/fail rules (reads only saved files)
####################################################################################################
import pandas as pd
from sklearn.metrics import recall_score

HEALTHY, JBOX = CLASS_NAMES.index('healthy panel'), CLASS_NAMES.index('junction box heat')

def load_runs(folder, m, s):
    out = []
    for sd in CHECK_SEEDS:
        p = f'{folder}/{m}_{s}_seed{sd}.json'
        if os.path.exists(p): out.append(json.load(open(p)))
    return out

def l10(L, k): return float(np.mean([e[k] for e in L['evals'] if e['round'] > L['rounds'] - 10]))
def rec(L): return np.mean([recall_score(L['y_true'], p, labels=list(range(10)), average=None, zero_division=0)
                            for p in L['last_preds']], 0)
def ms(v): return f'{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}' if len(v) > 1 else (f'{v[0]:.3f}' if v else '–')

rows, checks = {}, {}
for bb in ['resnet18', 'resnet50', 'resnet101']:
    folder = bb_folder(bb)
    R = {(m, s): load_runs(folder, m, s) for m, s in CHECK_CONFIGS}
    if not any(R.values()): continue
    acc = {k: [l10(L, 'acc') for L in v] for k, v in R.items()}
    f1 = {k: [l10(L, 'macro_f1') for L in v] for k, v in R.items()}
    rc = {k: (np.mean([rec(L) for L in v], 0) if v else None) for k, v in R.items()}
    n = {k: len(v) for k, v in R.items()}
    rows[bb] = {'FedAvg S0 acc': ms(acc['fedavg', 'S0']), 'FedAvg S4 acc': ms(acc['fedavg', 'S4']),
                'FedAvg S3 acc': ms(acc['fedavg', 'S3']), 'FedLC S3 acc': ms(acc['fedlc', 'S3']),
                'FedAvg S0 F1': ms(f1['fedavg', 'S0']), 'FedAvg S4 F1': ms(f1['fedavg', 'S4']),
                'FedAvg S3 F1': ms(f1['fedavg', 'S3']), 'FedLC S3 F1': ms(f1['fedlc', 'S3'])}
    for name, k in [('FedAvg', ('fedavg', 'S3')), ('FedLC', ('fedlc', 'S3'))]:
        rows[bb][f'{name} S3 healthy recall'] = f'{rc[k][HEALTHY]:.3f}' if rc[k] is not None else '–'
        rows[bb][f'{name} S3 junction box recall'] = f'{rc[k][JBOX]:.3f}' if rc[k] is not None else '–'
    complete = n[('fedavg', 'S3')] == n[('fedavg', 'S4')] == n[('fedlc', 'S3')] == len(CHECK_SEEDS)
    rows[bb]['runs found'] = ', '.join(f'{m} {s}: {n[(m, s)]}' for m, s in CHECK_CONFIGS)
    if not complete:
        checks[bb] = None
        continue
    gap = np.mean(acc['fedavg', 'S4']) - np.mean(acc['fedavg', 'S3'])
    favg_f1, flc_f1 = np.mean(f1['fedavg', 'S3']), np.mean(f1['fedlc', 'S3'])
    checks[bb] = {
        f'1. Missing-class gap (FedAvg S4 - S3 accuracy) > 0.15: {gap:+.3f}': gap > 0.15,
        f'2a. FedLC S3 healthy-panel recall > 0.9: {rc["fedlc", "S3"][HEALTHY]:.3f}': rc['fedlc', 'S3'][HEALTHY] > 0.9,
        f'2b. FedLC S3 junction-box recall < 0.2: {rc["fedlc", "S3"][JBOX]:.3f}': rc['fedlc', 'S3'][JBOX] < 0.2,
        f'2c. FedLC S3 macro-F1 < FedAvg S3 macro-F1: {flc_f1:.3f} vs {favg_f1:.3f}': flc_f1 < favg_f1,
        f'3. FedAvg best or tied-best (within 0.01) of the methods run, S3 macro-F1: {favg_f1:.3f} vs FedLC {flc_f1:.3f}':
            favg_f1 >= flc_f1 - 0.01,
    }

df = pd.DataFrame(rows)
print('=== Model-size check: last 10 rounds, mean ± s.d. over seeds (ResNet-50 = the paper\'s runs) ===')
print(df.to_string())
os.makedirs(f'{RESULTS_MAIN}/summary', exist_ok=True)
df.to_csv(f'{RESULTS_MAIN}/summary/table_backbone_check.csv')

print('\n=== Pass/fail rules (decided before the runs) ===')
verdict = {}
for bb in ['resnet18', 'resnet101']:
    if bb not in checks: print(f'{bb}: no runs found yet'); continue
    if checks[bb] is None: print(f'{bb}: not all 3 seeds of FedAvg S3, FedAvg S4 and FedLC S3 are done yet'); continue
    print(f'{bb}:')
    for rule, ok in checks[bb].items():
        print(f'   {"PASS" if ok else "FAIL"}  {rule}')
    verdict[bb] = all(checks[bb].values())
print('Note: only FedAvg and FedLC were run on these models, so rule 3 compares FedAvg with FedLC only.')
if len(verdict) == 2:
    if all(verdict.values()):
        print('\nALL RULES HOLD for both models: the pattern is unchanged, so add the one paragraph with these numbers.')
    else:
        print('\nAT LEAST ONE RULE FAILS: do not put this in the paper; report it as it is.')
