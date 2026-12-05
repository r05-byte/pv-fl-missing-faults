####################################################################################################
# Cell 18 – Self-check: are the new cells doing what they should? (no training; run after Cells 1–5)
####################################################################################################
# Every check compares against something you already trust: the numbers in your paper / spreadsheet,
# or a property that must hold by design. Prints PASS or FAIL for each, then a summary.
import glob, json, numpy as np
from sklearn.metrics import f1_score

ok_all, report = True, []
def check(name, cond, detail=''):
    global ok_all
    ok_all &= bool(cond); report.append(('PASS' if cond else 'FAIL', name, detail))

def load(tag):
    p = f'{RESULTS}/{tag}.json'; return json.load(open(p)) if os.path.exists(p) else None
def l10(L, k): return float(np.mean([e[k] for e in L['evals'] if e['round'] > L['rounds'] - 10]))
def mean3(tags, k='acc'):
    Ls = [load(t) for t in tags]; return None if None in Ls else float(np.mean([l10(L, k) for L in Ls]))

# ---- 1. The results code reads the OLD runs exactly as in the paper (spreadsheet T_accuracy, T_scaffold_lr) ----
PAPER = {  # (method, split): paper accuracy, mean of seeds 1-3, last 10 rounds
    ('fedavg', 'S0'): 0.949, ('fedavg', 'S2'): 0.872, ('fedavg', 'S3'): 0.708, ('fedavg', 'S4'): 0.941,
    ('scaffold', 'S2'): 0.241, ('scaffold', 'S3'): 0.585}
for (m, s), v in PAPER.items():
    got = mean3([f'{m}_{s}_seed{sd}' for sd in [1, 2, 3]])
    check(f'paper number {m} {s} = {v}', got is not None and abs(got - v) < 0.0006, f'got {got}')
for s, v in [('S2', 0.725), ('S3', 0.593)]:      # SCAFFOLD LR 0.01, seed 1 (old check run, same file name as Cell 13)
    L = load(f'scaffold_lr001_{s}_seed1')
    check(f'old SCAFFOLD LR 0.01 {s} seed 1 = {v}', L is not None and abs(l10(L, 'acc') - v) < 0.0006,
          f"got {l10(L, 'acc') if L else None}")

# ---- 2. Recomputing scores from saved predictions (Cell 15's method) gives the SAME numbers as the paper's method ----
worst = 0.0
for p in glob.glob(f'{RESULTS}/*_S[0-4]_seed[123].json'):
    L = json.load(open(p))
    if 'last_preds' not in L or 'evals' not in L: continue
    y = np.array(L['y_true'])
    a = np.mean([(np.array(q) == y).mean() for q in L['last_preds']])
    f = np.mean([f1_score(y, q, average='macro', labels=list(range(10)), zero_division=0) for q in L['last_preds']])
    worst = max(worst, abs(a - l10(L, 'acc')), abs(f - l10(L, 'macro_f1')))
check('scores from saved predictions = paper scores (all main runs)', worst < 1e-6, f'largest difference {worst:.2e}')

# ---- 3. Cell 12: random S3 assignments are built as intended ----
for r in [1, 2, 3]:
    Ls = [load(f'fedavg_S3r{r}_seed{sd}') for sd in [1, 2, 3]]
    if Ls[0] is None: check(f'S3r{r} runs exist', False, 'not run yet'); continue
    C = np.array(Ls[0]['client_counts'])
    check(f'S3r{r}: 8 sites, each holds exactly 5 classes', C.shape == (8, 10) and all((C > 0).sum(1) == 5), str((C > 0).sum(1)))
    check(f'S3r{r}: every class held by at least 1 site', all((C > 0).sum(0) >= 1), str((C > 0).sum(0)))
    check(f'S3r{r}: all {len(FIT_IDX)} pool images used once', C.sum() == len(FIT_IDX), str(C.sum()))
    check(f'S3r{r}: class totals = pool class totals',
          (C.sum(0) == np.bincount(Y_tr.cpu().numpy()[FIT_IDX.cpu().numpy()], minlength=10)).all())
    check(f'S3r{r}: differs from the paper S3', not np.array_equal(C > 0, np.array(load('fedavg_S3_seed1')['client_counts']) > 0))
    done = [L for L in Ls if L]
    check(f'S3r{r}: {len(done)}/3 seeds done, LR 0.03, 100 rounds',
          len(done) == 3 and all(abs(L['hp']['lr'] - 0.03) < 1e-12 and L['rounds'] == ROUNDS for L in done))
    check(f'S3r{r}: same partition in every seed', all(np.array_equal(np.array(L['client_counts']), C) for L in done))

# ---- 4. Cell 13: the fair comparison really used LR 0.01 for BOTH methods, same partitions as the paper ----
for m in ['scaffold', 'fedavg']:
    for s in ['S2', 'S3']:
        for sd in [1, 2, 3]:
            L = load(f'{m}_lr001_{s}_seed{sd}')
            if L is None: check(f'{m} LR 0.01 {s} seed {sd} exists', False, 'not run yet'); continue
            ref = load(f'fedavg_{s}_seed1')
            check(f'{m} LR 0.01 {s} seed {sd}: lr = 0.01, 100 rounds, same sites as paper',
                  abs(L['hp']['lr'] - 0.01) < 1e-12 and L['rounds'] == ROUNDS and L['client_counts'] == ref['client_counts'],
                  f"lr {L['hp']['lr']}")
check('learning rate is back to 0.03 in this tab', abs(LR - 0.03) < 1e-12, f'LR {LR}')

# ---- 5. Cell 14: centralised per-epoch runs ----
for sd in [1, 2, 3]:
    L = load(f'central{ROUNDS * LOCAL_EPOCHS}_perepoch_seed{sd}')
    if L is None: check(f'centralised seed {sd} exists', False, 'not run yet'); continue
    CE = ROUNDS * LOCAL_EPOCHS
    check(f'centralised seed {sd}: {CE} epochs, tested after each, last 10 predictions saved',
          [e['epoch'] for e in L['curve']] == list(range(1, CE + 1)) and len(L['last_preds']) == min(10, CE))
    check(f'centralised seed {sd}: last-10 mean = mean of the last 10 epochs',
          abs(L['acc_last10'] - np.mean([e['acc'] for e in L['curve'][-10:]])) < 1e-12)
    check(f'centralised seed {sd}: final epoch in the range of the old 200-epoch runs (0.92-0.95)',
          0.92 <= L['acc_final'] <= 0.95, f"final {L['acc_final']:.4f}, last-10 mean {L['acc_last10']:.4f}")

# ---- 6. Cell 17: training counts in the figure match the dataset ----
n_train = np.bincount(Y_tr.cpu().numpy(), minlength=10)
EXPECT = {'bottom dirt': 340, 'break': 118, 'debris cover': 369, 'healthy panel': 1368, 'hot cell': 852,
          'junction box heat': 720, 'shadow': 273, 'short circuit panel': 385, 'string short circuit': 64,
          'substring open circuit': 536}
check('figure counts = PVF-10 training counts (total 5,025)',
      all(n_train[list(CLASS_NAMES).index(c)] == v for c, v in EXPECT.items()) and n_train.sum() == 5025, str(n_train.tolist()))

# ---- 7. Cell 15: duplicates ----
import hashlib
h_train = {hashlib.md5(x.tobytes()).hexdigest() for x in X_tr.cpu().numpy()}
dup = [i for i, x in enumerate(X_te.cpu().numpy()) if hashlib.md5(x.tobytes()).hexdigest() in h_train]
check('2 test images are exact copies of training images (as reported)', len(dup) == 2, f'found {len(dup)}')

for st, name, detail in report:
    print(f'{st}  {name}' + (f'   [{detail}]' if detail and st == 'FAIL' else ''))
print(f"\n{sum(r[0] == 'PASS' for r in report)} passed, {sum(r[0] == 'FAIL' for r in report)} failed")
print('ALL CHECKS PASSED' if ok_all else 'SOME CHECKS FAILED: send me the FAIL lines (a "not run yet" line just means that cell has not finished)')
