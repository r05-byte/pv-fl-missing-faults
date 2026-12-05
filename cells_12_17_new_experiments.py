####################################################################################################
# Cell 12 – Extra S3 experiment: random class-to-site assignments, FedAvg (run after Cells 1–5)
####################################################################################################
# Check 5. S3 in the paper is ONE hand-designed assignment. Here every site again holds
# 5 of the 10 classes, but WHICH classes each site holds is drawn at random (a different draw per
# assignment). Images of a class are dealt like cards to the sites that hold it, exactly as in S3.
# Same settings as the paper (LR 0.03, momentum 0.9, 100 rounds, 2 local epochs, 8 sites).
# 3 assignments x 3 seeds = 9 runs, about 14 min each on an L4 (about 2 h). Safe to re-run: finished
# runs are skipped, and an interrupted run continues from its last checkpoint.
import itertools, hashlib
N_RANDOM_S3 = 3                    # number of new random assignments
SEEDS_RS3 = [1, 2, 3]
RS3_BASE_SEED = 1000               # assignment r uses RandomState(1000 + r): fixed, so it is reproducible

assert globals().get('MODEL_NAME', 'resnet50') == 'resnet50', 'Use a fresh tab (Cell 11 changed the model)'
assert (LR, MOMENTUM, ROUNDS, LOCAL_EPOCHS) == (0.03, 0.9, 100, 2), \
    f'Run Cells 1-5 first. Settings now: LR {LR}, momentum {MOMENTUM}, rounds {ROUNDS}, local epochs {LOCAL_EPOCHS}'
_fit = np.asarray(globals().get('fit_np', FIT_IDX.cpu().numpy()))
_y = np.asarray(globals().get('y_all', Y_tr.cpu().numpy()))

def random_s3_classes(rng):
    # each site gets 5 different classes at random; redraw until every class is held by at least one site
    while True:
        held = [sorted(rng.choice(10, 5, replace=False).tolist()) for _ in range(N_CLIENTS)]
        if len(set(itertools.chain(*held))) == 10:
            return held

def split_by_classes(held, rng):
    parts = [[] for _ in range(N_CLIENTS)]
    for c in range(10):
        holders = [k for k in range(N_CLIENTS) if c in held[k]]
        idx = _fit[_y[_fit] == c].copy(); rng.shuffle(idx)
        for j, i in enumerate(idx):
            parts[holders[j % len(holders)]].append(int(i))
    return [sorted(p) for p in parts]

def tv_skew(counts):
    pool = np.bincount(_y[_fit], minlength=10) / len(_fit)
    p = counts / counts.sum(1, keepdims=True)
    return float(np.mean(0.5 * np.abs(p - pool).sum(1)))

RS3 = []                                   # names of the new splits: 'S3r1', 'S3r2', ...
seen_designs = {tuple(map(tuple, [sorted(np.nonzero(COUNTS['S3'][k])[0].tolist()) for k in range(N_CLIENTS)]))}
info = {}
for r in range(1, N_RANDOM_S3 + 1):
    rng = np.random.RandomState(RS3_BASE_SEED + r)
    while True:
        held = random_s3_classes(rng)
        if tuple(map(tuple, held)) not in seen_designs: break
    seen_designs.add(tuple(map(tuple, held)))
    parts = split_by_classes(held, rng)
    s = f'S3r{r}'
    CLIENTS[s] = [torch.tensor(p, device=DEVICE) for p in parts]
    COUNTS[s] = np.array([np.bincount(_y[p], minlength=10) for p in parts])
    if 'COUNTS_T' in globals(): COUNTS_T[s] = [torch.tensor(c, device=DEVICE) for c in COUNTS[s]]
    assert sorted(np.concatenate(parts).tolist()) == sorted(_fit.tolist()), 'every pool image must be used once'
    assert COUNTS[s].sum(1).min() >= 10, 'a site has fewer than 10 images'
    RS3.append(s)
    info[s] = {'classes_per_site': [[CLASS_NAMES[c] for c in h] for h in held],
               'site_sizes': COUNTS[s].sum(1).tolist(),
               'sites_per_class': {CLASS_NAMES[c]: int((COUNTS[s][:, c] > 0).sum()) for c in range(10)},
               'skew': tv_skew(COUNTS[s])}
    print(f"\n{s}: skew {info[s]['skew']:.2f}, site sizes {info[s]['site_sizes']}")
    print('  sites holding each class:', info[s]['sites_per_class'])
info['S3 (paper)'] = {'sites_per_class': {CLASS_NAMES[c]: int((COUNTS['S3'][:, c] > 0).sum()) for c in range(10)},
                      'site_sizes': COUNTS['S3'].sum(1).tolist(), 'skew': tv_skew(COUNTS['S3'])}
json.dump(info, open(f'{RESULTS}/random_S3_assignments.json', 'w'), indent=1)
if 'train_files' in globals():
    json.dump({s: [[os.path.basename(train_files[i]) for i in p.tolist()] for p in CLIENTS[s]] for s in RS3},
              open(f'{RESULTS}/partitions_random_S3.json', 'w'))

todo = [(s, sd) for s in RS3 for sd in SEEDS_RS3 if not os.path.exists(f'{RESULTS}/fedavg_{s}_seed{sd}.json')]
print(f'\n{len(todo)} runs to do: {todo}')
t_all = time.time()
for i, (s, sd) in enumerate(todo, 1):
    print(f'\n=== [{i}/{len(todo)}] FedAvg {s} seed {sd} ===')
    run_fl('fedavg', s, sd, f'fedavg_{s}_seed{sd}')
    print(f'  ({(time.time() - t_all) / 60:.0f} min since start)')
print('\nRANDOM S3 RUNS DONE')


####################################################################################################
# Cell 13 – Fair SCAFFOLD check: SCAFFOLD AND FedAvg at learning rate 0.01 on S2 and S3, seeds 1–3
####################################################################################################
# Check 6. Both methods use the same smaller learning rate, so the comparison is fair.
# SCAFFOLD seed 1 at LR 0.01 already exists from Cell 8b (same file names) and is skipped.
# 4 SCAFFOLD + 6 FedAvg runs, about 14-16 min each on an L4 (about 2.5 h). Safe to re-run.
LR_CHECK = 0.01
SPLITS_LR = ['S2', 'S3']
SEEDS_LR = [1, 2, 3]

def lr_tag(method, split, seed): return f"{method}_lr{str(LR_CHECK).replace('.', '')}_{split}_seed{seed}"

assert LR == 0.03 and globals().get('MODEL_NAME', 'resnet50') == 'resnet50', f'Run Cells 1-5 first in a fresh tab (LR is {LR})'
todo = [(m, s, sd) for sd in SEEDS_LR for s in SPLITS_LR for m in ['scaffold', 'fedavg']
        if not os.path.exists(f'{RESULTS}/{lr_tag(m, s, sd)}.json')]
print(f'{len(todo)} runs to do: {[lr_tag(*t) for t in todo]}')
t_all, LR_MAIN = time.time(), LR
try:
    set_hp('lr', LR_CHECK)
    for i, (m, s, sd) in enumerate(todo, 1):
        print(f'\n=== [{i}/{len(todo)}] {m} {s} seed {sd}, LR {LR} ===')
        run_fl(m, s, sd, lr_tag(m, s, sd))
        print(f'  ({(time.time() - t_all) / 60:.0f} min since start)')
finally:
    set_hp('lr', LR_MAIN)                       # always put the paper's learning rate back
print(f'\nFAIR SCAFFOLD RUNS DONE. LR back to {LR}')


####################################################################################################
# Cell 14 – Centralised model, 200 epochs, evaluated after EVERY epoch (seeds 1–3)
####################################################################################################
# Check 7. The federated scores average the last 10 rounds; this gives the centralised
# model the same treatment (average of the last 10 epochs). One optimizer for the whole run, so
# momentum is never reset. About 15 min per seed on an L4. Safe to re-run; resumes after a disconnect.
CENTRAL_E = ROUNDS * LOCAL_EPOCHS               # 100 x 2 = 200, the same passes over the data as FL
SAVE_EVERY = 10

def central_tag(seed): return f'central{CENTRAL_E}_perepoch_seed{seed}'

def run_central_per_epoch(seed):
    tag = central_tag(seed)
    path, ckpt = f'{RESULTS}/{tag}.json', f'{RESULTS}/ckpt_{tag}.pt'
    if os.path.exists(path):
        print(tag, 'already done'); return json.load(open(path))
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    model, gen = build_model(seed), torch.Generator().manual_seed(seed * 1000)
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    done, curve, last_preds, minutes = 0, [], [], 0.0
    if os.path.exists(ckpt):
        c = torch.load(ckpt, map_location=DEVICE, weights_only=False)
        model.load_state_dict(c['state']); opt.load_state_dict(c['opt'])
        gen.set_state(c['gen'].cpu()); torch.set_rng_state(c['torch_rng'].cpu())
        done, curve, last_preds, minutes = c['done'], c['curve'], c['last_preds'], c['minutes']
        print(f'  resuming {tag} from epoch {done + 1}')
    idx, n = FIT_IDX, len(FIT_IDX)
    while done < CENTRAL_E:
        t0 = time.time()
        model.train()                                   # same steps as local_train(..., 'fedavg', ...)
        order = idx[torch.randperm(n, generator=gen).to(idx.device)]
        for s0 in range(0, n, BATCH_SIZE):
            b = order[s0:s0 + BATCH_SIZE]
            if len(b) < 2: continue
            x, y = to_input(X_tr[b]), Y_tr[b]
            with autocast():
                loss = F.cross_entropy(model(x).float(), y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if ON_GPU: torch.cuda.synchronize()
        done += 1; minutes += (time.time() - t0) / 60
        pred = predict(model, X_te); sc = scores(pred, Y_TE)
        curve.append({'epoch': done, **sc})
        if done > CENTRAL_E - 10: last_preds.append(pred.tolist())
        if done % 20 == 0 or done == CENTRAL_E:
            print(f'  {tag} epoch {done:3d}/{CENTRAL_E}: acc {sc["acc"]:.4f}  macro-F1 {sc["macro_f1"]:.4f}  ({minutes:.0f} min)')
        if done % SAVE_EVERY == 0 and done < CENTRAL_E:
            torch.save({'state': model.state_dict(), 'opt': opt.state_dict(), 'gen': gen.get_state(),
                        'torch_rng': torch.get_rng_state(), 'done': done, 'curve': curve,
                        'last_preds': last_preds, 'minutes': minutes}, ckpt)
    last = curve[-10:]
    log = {'tag': tag, 'seed': seed, 'epochs': CENTRAL_E, 'lr': LR, 'curve': curve, 'last_preds': last_preds,
           'y_true': Y_TE.tolist(), 'minutes': minutes,
           'acc_last10': float(np.mean([e['acc'] for e in last])), 'macro_f1_last10': float(np.mean([e['macro_f1'] for e in last])),
           'acc_final': curve[-1]['acc'], 'macro_f1_final': curve[-1]['macro_f1']}
    json.dump(log, open(path, 'w'))
    if os.path.exists(ckpt): os.remove(ckpt)
    print(f"{tag}: last-10-epoch mean acc {log['acc_last10']:.4f}, macro-F1 {log['macro_f1_last10']:.4f} "
          f"(final epoch {log['acc_final']:.4f} / {log['macro_f1_final']:.4f})")
    return log

assert LR == 0.03 and MOMENTUM == 0.9 and globals().get('MODEL_NAME', 'resnet50') == 'resnet50', \
    f'Run Cells 1-5 first in a fresh tab (LR {LR}, momentum {MOMENTUM})'
for sd in SEEDS:
    print(f'\n=== centralised, {CENTRAL_E} epochs, seed {sd} ===')
    run_central_per_epoch(sd)
print('\nCENTRALISED PER-EPOCH RUNS DONE')


####################################################################################################
# Cell 15 – Results without the two duplicated test images (no training; reads saved files)
####################################################################################################
# Check 9. Finds test images that are pixel-identical to a training image, then recomputes
# accuracy and macro-F1 for every saved run with and without them (last 10 rounds, as in the paper).
import glob, re, hashlib, pandas as pd
from sklearn.metrics import f1_score
OUT = f'{RESULTS}/summary'; os.makedirs(OUT, exist_ok=True)

h_train = {hashlib.md5(x.tobytes()).hexdigest() for x in X_tr.cpu().numpy()}
dup = [i for i, x in enumerate(X_te.cpu().numpy()) if hashlib.md5(x.tobytes()).hexdigest() in h_train]
keep = np.ones(len(Y_TE), bool); keep[dup] = False
names = globals().get('test_files')
print(f'{len(dup)} test images are pixel-identical to a training image:',
      [os.path.basename(names[i]) for i in dup] if names is not None else dup)

def acc_f1(preds, y, mask):
    a = [float((np.array(p)[mask] == y[mask]).mean()) for p in preds]
    f = [float(f1_score(y[mask], np.array(p)[mask], average='macro', labels=list(range(10)), zero_division=0)) for p in preds]
    return np.mean(a), np.mean(f)

rows = []
for p in sorted(glob.glob(f'{RESULTS}/*.json')):
    L = json.load(open(p))
    if not isinstance(L, dict) or 'y_true' not in L: continue
    preds = L.get('last_preds') or ([L['pred']] if 'pred' in L else None)
    if not preds or len(L['y_true']) != len(Y_TE): continue
    y = np.array(L['y_true'])
    a_all, f_all = acc_f1(preds, y, np.ones(len(y), bool))
    a_k, f_k = acc_f1(preds, y, keep)
    rows.append({'run': L.get('tag', os.path.basename(p)[:-5]), 'acc all 554': a_all, f'acc without {len(dup)}': a_k,
                 'macro-F1 all 554': f_all, f'macro-F1 without {len(dup)}': f_k})
dfd = pd.DataFrame(rows).set_index('run') if rows else pd.DataFrame()
if len(dfd):
    dfd['acc change'] = dfd[f'acc without {len(dup)}'] - dfd['acc all 554']
    dfd['macro-F1 change'] = dfd[f'macro-F1 without {len(dup)}'] - dfd['macro-F1 all 554']
    dfd.round(4).to_csv(f'{OUT}/table_without_duplicates.csv')
    print(f'{len(dfd)} runs recomputed. Largest change: accuracy {dfd["acc change"].abs().max():.4f}, '
          f'macro-F1 {dfd["macro-F1 change"].abs().max():.4f}')
    main = dfd[dfd.index.str.fullmatch(r'(fedavg|fedprox|scaffold|fednova|fedlc)_S[0-4]_seed\d')]
    if len(main):
        g = main.assign(key=main.index.str.replace(r'_seed\d', '', regex=True)).groupby('key')
        print('\nMain runs, mean over seeds (all 554 test images -> without duplicates):')
        print(pd.DataFrame({'accuracy': g['acc all 554'].mean().map('{:.3f}'.format) + ' -> ' + g[f'acc without {len(dup)}'].mean().map('{:.3f}'.format),
                            'macro-F1': g['macro-F1 all 554'].mean().map('{:.3f}'.format) + ' -> ' + g[f'macro-F1 without {len(dup)}'].mean().map('{:.3f}'.format)}).to_string())
    print(f'\nSaved {OUT}/table_without_duplicates.csv')


####################################################################################################
# Cell 16 – Results of the new experiments (no training; reads saved files)
####################################################################################################
import glob, re, pandas as pd
from sklearn.metrics import recall_score
OUT = f'{RESULTS}/summary'; os.makedirs(OUT, exist_ok=True)
LR_CHECK, SPLITS_LR, CENTRAL_E = 0.01, ['S2', 'S3'], ROUNDS * LOCAL_EPOCHS        # same as Cells 13 and 14
def lr_tag(method, split, seed): return f"{method}_lr{str(LR_CHECK).replace('.', '')}_{split}_seed{seed}"
def central_tag(seed): return f'central{CENTRAL_E}_perepoch_seed{seed}'
def tv_skew(counts):
    pool = np.bincount(Y_tr.cpu().numpy()[FIT_IDX.cpu().numpy()], minlength=10) / len(FIT_IDX)
    p = counts / counts.sum(1, keepdims=True)
    return float(np.mean(0.5 * np.abs(p - pool).sum(1)))
def _l10(L, k): return float(np.mean([e[k] for e in L['evals'] if e['round'] > L['rounds'] - 10]))
def _ms(v): return f'{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}' if len(v) > 1 else (f'{v[0]:.3f}' if v else '–')
def _load(tag):
    p = f'{RESULTS}/{tag}.json'; return json.load(open(p)) if os.path.exists(p) else None
def _rec(L): return np.mean([recall_score(L['y_true'], q, labels=list(range(10)), average=None, zero_division=0)
                             for q in L['last_preds']], 0)
SHORT = {'bottom dirt': 'Dust band', 'break': 'Broken panel', 'debris cover': 'Debris covering', 'healthy panel': 'Healthy panel',
         'hot cell': 'Overheated cell', 'junction box heat': 'Junction box overheating', 'shadow': 'Shadowed panel',
         'short circuit panel': 'Panel short circuit', 'string short circuit': 'Substring short circuit',
         'substring open circuit': 'Substring open circuit'}
PN = [SHORT.get(c, c) for c in CLASS_NAMES]

# ---- A. Random S3 assignments ----
splits_A = ['S0', 'S4', 'S3'] + sorted({re.search(r'_(S3r\d+)_', p).group(1) for p in glob.glob(f'{RESULTS}/fedavg_S3r*_seed*.json')})
T, by_sites = {}, {}
for s in splits_A:
    Ls = [L for L in (_load(f'fedavg_{s}_seed{sd}') for sd in [1, 2, 3]) if L]
    if not Ls: continue
    C = np.array(Ls[0]['client_counts']); held = (C > 0).sum(0)
    rec = np.mean([_rec(L) for L in Ls], 0)
    single = [PN[c] for c in range(10) if held[c] == 1]
    T[s] = {'seeds': len(Ls), 'skew': f'{tv_skew(C):.2f}',
            'accuracy': _ms([_l10(L, 'acc') for L in Ls]), 'macro-F1': _ms([_l10(L, 'macro_f1') for L in Ls]),
            'classes held by 1 site': ', '.join(single) or 'none',
            'mean recall, 1-site classes': f'{rec[held == 1].mean():.3f}' if (held == 1).any() else '–',
            'mean recall, 3+-site classes': f'{rec[held >= 3].mean():.3f}' if (held >= 3).any() else '–'}
    if s.startswith('S3'):
        for c in range(10): by_sites.setdefault(int(held[c]), []).append(rec[c])
if T:
    dfA = pd.DataFrame(T).T
    print('=== A. FedAvg on S0, S4, the paper\'s S3 and the random S3 assignments (last 10 rounds) ===')
    print(dfA.to_string()); dfA.to_csv(f'{OUT}/table_random_S3.csv')
    print('\nRecall of a class vs. the number of sites holding it (all S3 assignments pooled, mean over seeds):')
    for k in sorted(by_sites):
        print(f'  held by {k} site(s): mean recall {np.mean(by_sites[k]):.3f}  ({len(by_sites[k])} class-assignment pairs)')

# ---- B. Fair SCAFFOLD vs FedAvg ----
T, P = {}, {}
for lr_name, tagf in [('0.03 (main)', lambda m, s, sd: f'{m}_{s}_seed{sd}'), (f'{LR_CHECK}', lr_tag)]:
    for m in ['fedavg', 'scaffold']:
        for s in SPLITS_LR:
            Ls = {sd: _load(tagf(m, s, sd)) for sd in [1, 2, 3]}
            Ls = {sd: L for sd, L in Ls.items() if L}
            if not Ls: continue
            key = f'{m.upper() if m == "fedavg" else "SCAFFOLD"}, LR {lr_name}'.replace('FEDAVG', 'FedAvg')
            T.setdefault(key, {})[f'{s} accuracy'] = _ms([_l10(L, 'acc') for L in Ls.values()]) + f' (n={len(Ls)})'
            T[key][f'{s} macro-F1'] = _ms([_l10(L, 'macro_f1') for L in Ls.values()])
            P[(m, lr_name, s)] = {sd: _l10(L, 'acc') for sd, L in Ls.items()}
if T:
    dfB = pd.DataFrame(T).T.fillna('')
    print('\n=== B. SCAFFOLD vs FedAvg at the same learning rate (last 10 rounds) ==='); print(dfB.to_string())
    dfB.to_csv(f'{OUT}/table_scaffold_fair.csv')
    for lr_name in ['0.03 (main)', f'{LR_CHECK}']:
        for s in SPLITS_LR:
            a, b = P.get(('scaffold', lr_name, s), {}), P.get(('fedavg', lr_name, s), {})
            common = sorted(set(a) & set(b))
            if common:
                d = [a[sd] - b[sd] for sd in common]
                print(f'  LR {lr_name}, {s}: SCAFFOLD minus FedAvg accuracy per seed {[f"{x:+.3f}" for x in d]} '
                      f'-> SCAFFOLD lower in {sum(x < 0 for x in d)}/{len(d)} seeds')

# ---- C. Centralised: last-10-epoch average ----
Cs = [L for L in (_load(central_tag(sd)) for sd in [1, 2, 3]) if L]
if Cs:
    dfC = pd.DataFrame({'accuracy': [_ms([c['acc_last10'] for c in Cs]), _ms([c['acc_final'] for c in Cs])],
                        'macro-F1': [_ms([c['macro_f1_last10'] for c in Cs]), _ms([c['macro_f1_final'] for c in Cs])]},
                       index=[f'Centralised, mean of last 10 epochs (n={len(Cs)})', f'Centralised, final epoch (n={len(Cs)})'])
    print('\n=== C. Centralised model, 200 epochs ==='); print(dfC.to_string()); dfC.to_csv(f'{OUT}/table_central_last10.csv')
print(f'\nTables saved in {OUT}')


####################################################################################################
# Cell 17 – Figure: one real PVF-10 image per class (2 x 5 grid, with training counts)
####################################################################################################
# Figure. Uses the dataset images already loaded in Cell 2 (no external or generated
# images). Step 1 shows 8 candidates per class so you can choose typical ones; step 2 draws the figure.
import matplotlib.pyplot as plt
OUT = f'{RESULTS}/summary'; os.makedirs(OUT, exist_ok=True)
SHORT = {'bottom dirt': 'Dust band', 'break': 'Broken panel', 'debris cover': 'Debris covering', 'healthy panel': 'Healthy panel',
         'hot cell': 'Overheated cell', 'junction box heat': 'Junction box overheating', 'shadow': 'Shadowed panel',
         'short circuit panel': 'Panel short circuit', 'string short circuit': 'Substring short circuit',
         'substring open circuit': 'Substring open circuit'}
PN = [SHORT.get(c, c) for c in CLASS_NAMES]
y_tr_np = Y_tr.cpu().numpy()
n_train = np.bincount(y_tr_np, minlength=10)          # official training split (5,025 images)
ORDER_FIG = list(range(10))

# Step 1: candidates (row = class, column = candidate number 0-7)
rng = np.random.RandomState(0)
CAND = {c: rng.choice(np.where(y_tr_np == c)[0], 8, replace=False) for c in range(10)}
fig, ax = plt.subplots(10, 8, figsize=(9, 12))
for c in range(10):
    for j, i in enumerate(CAND[c]):
        ax[c, j].imshow(X_tr[i].permute(1, 2, 0).cpu().numpy()); ax[c, j].set_xticks([]); ax[c, j].set_yticks([])
        if c == 0: ax[c, j].set_title(str(j), fontsize=9)
    ax[c, 0].set_ylabel(PN[c], fontsize=7, rotation=0, ha='right', va='center')
plt.tight_layout(); plt.savefig(f'{OUT}/fig_class_candidates.png', dpi=120); plt.show()

# Step 2: pick one candidate per class (0-7). Change the numbers after looking at the candidates.
PICK = {c: 0 for c in range(10)}

fig, ax = plt.subplots(2, 5, figsize=(7.2, 3.6))
for k, c in enumerate(ORDER_FIG):
    a = ax[k // 5, k % 5]
    a.imshow(X_tr[CAND[c][PICK[c]]].permute(1, 2, 0).cpu().numpy())
    a.set_xticks([]); a.set_yticks([])
    a.set_title(f'{PN[c]}\n(n = {n_train[c]:,})', fontsize=7.5)
plt.tight_layout(pad=0.4)
plt.savefig(f'{OUT}/fig_pvf10_classes.pdf', bbox_inches='tight'); plt.savefig(f'{OUT}/fig_pvf10_classes.png', dpi=300, bbox_inches='tight')
plt.show()
print('Training images per class:', {PN[c]: int(n_train[c]) for c in range(10)})
print(f'Saved {OUT}/fig_pvf10_classes.pdf and .png (upload one of them to Overleaf)')
