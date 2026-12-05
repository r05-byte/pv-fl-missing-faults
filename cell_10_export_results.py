####################################################################################################
# Cell 10 – Put EVERYTHING into one Excel file (run after Cells 1–5; reads only the saved files)
####################################################################################################
# Makes  <results folder>/PV_FL_all_results.xlsx  and downloads it. Sheets:
#   README · Settings · Tuning · Tests · Classes · Site_class_counts · Site_assignment · Runs ·
#   References · Curves · Recall_per_class · Test_predictions · one sheet per table in summary/
import pandas as pd
from sklearn.metrics import recall_score

OUT_XLSX = f'{RESULTS}/PV_FL_all_results.xlsx'
PAPER_NAME = {'bottom dirt': 'Dust band', 'break': 'Broken panel', 'debris cover': 'Debris covering',
              'healthy panel': 'Healthy panel', 'hot cell': 'Overheated cell', 'junction box heat': 'Junction box overheating',
              'shadow': 'Shadowed panel', 'short circuit panel': 'Panel short circuit',
              'string short circuit': 'Substring short circuit', 'substring open circuit': 'Substring open circuit'}
NAMES = [PAPER_NAME[c] for c in CLASS_NAMES]
NOTES = {'sgd': 'plain SGD (momentum 0)', 'lr001': 'learning rate 0.01', 'nomask': 'FedLC: unseen classes kept in softmax',
         'tau05': 'FedLC tau 0.5'}
sheets = {}

def rjson(name):
    p = f'{RESULTS}/{name}'
    return json.load(open(p)) if os.path.exists(p) else None

# ---- load every saved result file ----
fl_runs, central_runs, local_runs = {}, {}, {}
for p in sorted(glob.glob(f'{RESULTS}/*.json')):
    tag = os.path.basename(p)[:-5]
    if tag in ('tuning', 'partitions', 'verification_report') or tag.startswith('duplicate'): continue
    L = json.load(open(p))
    if 'evals' in L and 'method' in L: fl_runs[tag] = L
    elif 'clients' in L: local_runs[tag] = L
    elif 'epochs' in L and 'pred' in L: central_runs[tag] = L
print(f'Found {len(fl_runs)} federated runs, {len(central_runs)} centralised, {len(local_runs)} each-site-alone')

def run_kind(tag):
    m = re.match(r'(\w+?)_(S\d)_seed(\d+)$', tag)
    return 'main' if m and m.group(1) in METHOD_LABEL else 'extra check'
def run_note(tag):
    return '; '.join(v for k, v in NOTES.items() if f'_{k}_' in f'_{tag}_')

# ---- 1. Settings ----
rows = [(k, globals()[k]) for k in ['MODEL_NAME', 'PRETRAINED', 'IMG_SIZE', 'NORMALIZE', 'N_CLIENTS', 'ROUNDS',
        'LOCAL_EPOCHS', 'BATCH_SIZE', 'LR', 'MOMENTUM', 'WEIGHT_DECAY', 'SEEDS', 'PARTITION_SEED', 'VAL_FRACTION',
        'CKPT_EVERY', 'USE_AMP', 'CENTRAL_EPOCHS', 'LOCAL_ONLY_EPOCHS'] if k in globals()]
rows += [(f'HP {k}', v) for k, v in HP.items()]
rows += [('GPU (this session)', GPU_NAME if ON_GPU else 'cpu'), ('PyTorch', torch.__version__),
         ('Results folder', RESULTS), ('Exported', time.strftime('%Y-%m-%d %H:%M'))]
sheets['Settings'] = pd.DataFrame(rows, columns=['setting', 'value']).astype(str)

# ---- 2. Tuning ----
T = rjson('tuning.json') or {}
rows = [(k, v, s, str(T.get('chosen', {}).get(k)) == v or float(T.get('chosen', {}).get(k, -1)) == float(v))
        for k, d in T.items() if k != 'chosen' for v, s in d.items()]
sheets['Tuning'] = pd.DataFrame(rows, columns=['setting', 'value tried', 'validation macro-F1 (last 5 of 30 rounds)', 'chosen'])

# ---- 3. Tests ----
V = rjson('verification_report.json') or {'tests': {}}
sheets['Tests'] = pd.DataFrame([(k, v.get('passed'), v.get('detail', '')) for k, v in V['tests'].items()],
                               columns=['test', 'passed', 'detail'])

# ---- 4. Classes ----
y_va = y_all[VAL_IDX.cpu().numpy()]; y_pool = y_all[FIT_IDX.cpu().numpy()]
sheets['Classes'] = pd.DataFrame({'class index': range(10), 'folder name': CLASS_NAMES, 'paper name': NAMES,
    'training': np.bincount(y_all, minlength=10), 'validation': np.bincount(y_va, minlength=10),
    'training pool': np.bincount(y_pool, minlength=10), 'test': np.bincount(Y_TE, minlength=10)})

# ---- 5. Site class counts and skew ----
glob_p = np.bincount(y_pool, minlength=10) / len(y_pool)
rows = []
for s in SPLITS:
    for k in range(N_CLIENTS):
        c = COUNTS[s][k]
        rows.append({'split': s, 'split description': SPLIT_INFO[s], 'site': k, 'images': int(c.sum()),
                     'classes held': int((c > 0).sum()), 'site skew (TV distance)': round(0.5 * np.abs(c / c.sum() - glob_p).sum(), 4),
                     **{NAMES[j]: int(c[j]) for j in range(10)}})
sheets['Site_class_counts'] = pd.DataFrame(rows)

# ---- 6. Which site each training image went to ----
site_of = {s: np.full(len(y_all), -1) for s in SPLITS}
for s in SPLITS:
    for k, idx in enumerate(CLIENTS[s]):
        site_of[s][idx.cpu().numpy()] = k
va_set = set(VAL_IDX.cpu().numpy().tolist())
sheets['Site_assignment'] = pd.DataFrame({'training image': [os.path.basename(f) for f in train_files],
    'class': [NAMES[c] for c in y_all], 'use': ['validation' if i in va_set else 'training pool' for i in range(len(y_all))],
    **{f'{s} site': site_of[s] for s in SPLITS}})

# ---- 7. One row per federated run ----
def l10(L, k): return float(np.mean([e[k] for e in L['evals'] if e['round'] > L['rounds'] - 10]))
rows = []
for tag, L in sorted(fl_runs.items()):
    hp, st = L.get('hp', {}), L.get('settings', {})
    best = max(L['evals'], key=lambda e: e['acc'])
    rows.append({'run': tag, 'type': run_kind(tag), 'note': run_note(tag), 'method': METHOD_LABEL.get(L['method'], L['method']),
                 'split': L['split'], 'seed': L['seed'], 'rounds': L['rounds'],
                 'learning rate': hp.get('lr'), 'momentum': hp.get('momentum'), 'weight decay': hp.get('weight_decay'),
                 'method settings': ', '.join(f'{k}={v}' for k, v in hp.items() if k not in ('lr', 'momentum', 'weight_decay')),
                 'model': st.get('model'), 'image size': st.get('img'), 'local epochs': st.get('local_epochs'),
                 'batch': st.get('batch'), 'sites': st.get('clients'), 'bfloat16': st.get('bf16'), 'GPU': L.get('gpu'),
                 'accuracy (last 10 rounds)': round(l10(L, 'acc'), 4), 'macro-F1 (last 10 rounds)': round(l10(L, 'macro_f1'), 4),
                 'accuracy (round 100)': round(L['evals'][-1]['acc'], 4), 'macro-F1 (round 100)': round(L['evals'][-1]['macro_f1'], 4),
                 'best accuracy': round(best['acc'], 4), 'best round': best['round'],
                 'median s per round': round(float(np.median(L['secs'])), 2), 'minutes': round(sum(L['secs']) / 60, 1)})
sheets['Runs'] = pd.DataFrame(rows)

# ---- 8. References: centralised and each site alone ----
rows = []
for tag, C in sorted(central_runs.items()):
    rows.append({'run': tag, 'type': 'centralised', 'seed': C.get('seed'), 'epochs': C.get('epochs'), 'learning rate': C.get('lr'),
                 'split': 'all images', 'site': '', 'images': len(FIT_IDX), 'accuracy': round(C['acc'], 4),
                 'macro-F1': round(C['macro_f1'], 4), 'minutes': round(C.get('minutes', float('nan')), 1)})
for tag, Lo in sorted(local_runs.items()):
    for c in Lo['clients']:
        rows.append({'run': tag, 'type': 'site alone', 'seed': Lo.get('seed'), 'epochs': Lo.get('epochs'), 'learning rate': Lo.get('lr'),
                     'split': Lo['split'], 'site': c['client'], 'images': int(COUNTS[Lo['split']][c['client']].sum()),
                     'accuracy': round(c['acc'], 4), 'macro-F1': round(c['macro_f1'], 4), 'minutes': ''})
sheets['References'] = pd.DataFrame(rows)

# ---- 9. Score after every round (and every 20 epochs for the long centralised runs) ----
rows = [{'run': tag, 'round or epoch': e['round'], 'accuracy': round(e['acc'], 4), 'macro-F1': round(e['macro_f1'], 4),
         'seconds': round(s, 2)} for tag, L in sorted(fl_runs.items()) for e, s in zip(L['evals'], L['secs'])]
rows += [{'run': tag, 'round or epoch': e['epoch'], 'accuracy': round(e['acc'], 4), 'macro-F1': round(e['macro_f1'], 4),
          'seconds': ''} for tag, C in sorted(central_runs.items()) for e in C.get('curve', [])]
sheets['Curves'] = pd.DataFrame(rows)

# ---- 10. Recall per class for every run ----
def rec(preds, y): return np.mean([recall_score(y, p, labels=list(range(10)), average=None, zero_division=0) for p in preds], 0)
rows = [{'run': tag, 'type': run_kind(tag), 'measured on': 'last 10 rounds', **dict(zip(NAMES, np.round(rec(L['last_preds'], L['y_true']), 4)))}
        for tag, L in sorted(fl_runs.items())]
rows += [{'run': tag, 'type': 'centralised', 'measured on': 'final model', **dict(zip(NAMES, np.round(rec([C['pred']], C['y_true']), 4)))}
         for tag, C in sorted(central_runs.items())]
rows += [{'run': f"{tag} site {c['client']}", 'type': 'site alone', 'measured on': 'final model',
          **dict(zip(NAMES, np.round(rec([c['pred']], Lo['y_true']), 4)))} for tag, Lo in sorted(local_runs.items()) for c in Lo['clients']]
sheets['Recall_per_class'] = pd.DataFrame(rows)

# ---- 11. Every test image: true class and each run's final prediction ----
P = {'test image': [os.path.basename(f) for f in test_files], 'true class': [NAMES[c] for c in Y_TE]}
P.update({tag: [NAMES[c] for c in L['last_preds'][-1]] for tag, L in sorted(fl_runs.items())})
P.update({tag: [NAMES[c] for c in C['pred']] for tag, C in sorted(central_runs.items())})
sheets['Test_predictions'] = pd.DataFrame(P)

# ---- 12. The summary tables made by Cells 9, 9b, 9c ----
for p in sorted(glob.glob(f'{RESULTS}/summary/*.csv')):
    name = os.path.basename(p)[:-4].replace('table_', 'T_').replace('confusion_', 'CM_')[:31]
    sheets[name] = pd.read_csv(p)

# ---- README first ----
readme = [('PV federated learning benchmark – all results in one file', ''),
          ('Exported', time.strftime('%Y-%m-%d %H:%M')),
          ('Results folder', RESULTS),
          ('Federated runs', f"{len(fl_runs)} ({sum(run_kind(t) == 'main' for t in fl_runs)} main, "
                             f"{sum(run_kind(t) != 'main' for t in fl_runs)} extra checks)"),
          ('Centralised runs', len(central_runs)), ('Each-site-alone runs', len(local_runs)),
          ('How scores are measured', 'Test set (554 images) after every round; reported score = mean of the last 10 rounds'), ('', ''),
          ('Sheet', 'What it holds'),
          ('Settings', 'Every training setting used, and the tuned method settings'),
          ('Tuning', 'Every tuning value tried and its validation score (validation set, never the test set)'),
          ('Tests', 'The automated correctness tests (Cell 5b) and their results'),
          ('Classes', 'Image counts per class: training, validation, training pool, test'),
          ('Site_class_counts', 'For every split and site: images per class, classes held, skew'),
          ('Site_assignment', 'Every training image: class, validation or pool, and its site in S0–S4'),
          ('Runs', 'One row per federated run: all its settings and scores'),
          ('References', 'Centralised runs, and every site of the each-site-alone runs'),
          ('Curves', 'Accuracy and macro-F1 after every round of every run'),
          ('Recall_per_class', 'Recall of every fault type for every run'),
          ('Test_predictions', 'Every test image: true class and the final prediction of every run'),
          ('T_… and CM_… sheets', 'The summary tables and confusion matrices from Cells 9, 9b and 9c')]
sheets = {'README': pd.DataFrame(readme, columns=['item', 'value']), **sheets}

with pd.ExcelWriter(OUT_XLSX, engine='openpyxl') as xw:
    for name, df in sheets.items():
        df.to_excel(xw, sheet_name=name[:31], index=False)
        ws = xw.sheets[name[:31]]
        for col in ws.columns:                                   # readable column widths
            width = max(len(str(c.value)) if c.value is not None else 0 for c in list(col)[:200])
            ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 60)
        ws.freeze_panes = 'A2'
print(f'Saved {OUT_XLSX}  ({os.path.getsize(OUT_XLSX) / 1e6:.1f} MB, {len(sheets)} sheets)')
for name, df in sheets.items():
    print(f'  {name:28s} {len(df):6d} rows')
try:
    from google.colab import files
    files.download(OUT_XLSX)
except Exception:
    print('Download it from the results folder in Google Drive.')
