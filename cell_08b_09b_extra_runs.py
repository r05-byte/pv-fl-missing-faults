####################################################################################################
# Cell 8b – Two extra checks for the paper (run after Cells 1–5; safe to re-run, finished parts are skipped)
####################################################################################################
# 1. 'central200' – centralised training for 200 epochs, the same 200 passes over the data as
#    federated training (100 rounds x 2 local epochs). This is the fair upper limit. Seeds 1, 2, 3.
#    About 13–15 min per seed on an A100.
# 2. 'scaffold_lr' – SCAFFOLD with a smaller learning rate (0.01 instead of 0.03) on S2 and S3,
#    seed 1. Checks that SCAFFOLD's poor results are not only caused by the learning rate tuned
#    for FedAvg. About 15 min per run on an A100.
# One tab:  EXTRA_TO_RUN = ['central200', 'scaffold_lr']   (about 75 min)
# Two tabs: EXTRA_TO_RUN = ['central200'] in one tab, ['scaffold_lr'] in the other (about 45 min)
EXTRA_TO_RUN = ['central200', 'scaffold_lr']

CENTRAL_LONG_EPOCHS = ROUNDS * LOCAL_EPOCHS      # 100 x 2 = 200
CHUNK = 20                                       # print progress and save a bookmark every 20 epochs
SCAFFOLD_CHECK_LR = 0.01
SCAFFOLD_CHECK_SPLITS = ['S2', 'S3']

def central_long_tag(seed): return f'central{CENTRAL_LONG_EPOCHS}_seed{seed}'
def scaffold_lr_tag(split, seed=1): return f"scaffold_lr{str(SCAFFOLD_CHECK_LR).replace('.', '')}_{split}_seed{seed}"

def run_central_long(seed):
    # All training images in one place, trained for the same number of passes as federated training.
    tag = central_long_tag(seed)
    path, ckpt = f'{RESULTS}/{tag}.json', f'{RESULTS}/ckpt_{tag}.pt'
    if os.path.exists(path):
        print(tag, 'already done'); return json.load(open(path))
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    model, gen = build_model(seed), torch.Generator().manual_seed(seed * 1000)
    done, curve, minutes = 0, [], 0.0
    if os.path.exists(ckpt):                                     # continue after a disconnect
        c = torch.load(ckpt, map_location=DEVICE, weights_only=False)
        model.load_state_dict(c['state']); gen.set_state(c['gen'].cpu()); torch.set_rng_state(c['torch_rng'].cpu())
        done, curve, minutes = c['epochs_done'], c['curve'], c['minutes']
        print(f'  resuming {tag} from epoch {done + 1}')
    while done < CENTRAL_LONG_EPOCHS:
        t0 = time.time()
        e = min(CHUNK, CENTRAL_LONG_EPOCHS - done)
        local_train(model, FIT_IDX, 'fedavg', gen, {}, epochs=e)
        if ON_GPU: torch.cuda.synchronize()
        done += e; minutes += (time.time() - t0) / 60
        sc = scores(predict(model, X_te), Y_TE)                  # progress only; the final model is what is reported
        curve.append({'epoch': done, **sc})
        print(f'  {tag} epoch {done:3d}/{CENTRAL_LONG_EPOCHS}: acc {sc["acc"]:.4f}  macro-F1 {sc["macro_f1"]:.4f}  ({minutes:.0f} min so far)')
        if done < CENTRAL_LONG_EPOCHS:
            torch.save({'state': model.state_dict(), 'gen': gen.get_state(), 'torch_rng': torch.get_rng_state(),
                        'epochs_done': done, 'curve': curve, 'minutes': minutes}, ckpt)
    pred = predict(model, X_te); sc = scores(pred, Y_TE)
    log = {'tag': tag, 'seed': seed, 'epochs': CENTRAL_LONG_EPOCHS, 'lr': LR, **sc, 'pred': pred.tolist(),
           'y_true': Y_TE.tolist(), 'minutes': minutes, 'curve': curve}
    json.dump(log, open(path, 'w'))
    if os.path.exists(ckpt): os.remove(ckpt)
    print(f'{tag}: acc {sc["acc"]:.4f}  macro-F1 {sc["macro_f1"]:.4f}')
    return log

def run_scaffold_lr(split, seed=1):
    # SCAFFOLD with a different learning rate; everything else identical to the main runs.
    tag = scaffold_lr_tag(split, seed)
    if os.path.exists(f'{RESULTS}/{tag}.json'):
        print(tag, 'already done'); return json.load(open(f'{RESULTS}/{tag}.json'))
    old = LR
    set_hp('lr', SCAFFOLD_CHECK_LR)
    try:
        return run_fl('scaffold', split, seed, tag)
    finally:
        set_hp('lr', old)                                        # always put the tuned learning rate back

todo = []
if 'central200' in EXTRA_TO_RUN:
    todo += [('central200', None, sd) for sd in SEEDS if not os.path.exists(f'{RESULTS}/{central_long_tag(sd)}.json')]
if 'scaffold_lr' in EXTRA_TO_RUN:
    todo += [('scaffold_lr', s, 1) for s in SCAFFOLD_CHECK_SPLITS if not os.path.exists(f'{RESULTS}/{scaffold_lr_tag(s)}.json')]
print(f'{len(todo)} extra runs to do: {todo}')
t_all = time.time()
for i, (kind, split, seed) in enumerate(todo, 1):
    print(f'\n=== [{i}/{len(todo)}] {kind} {split or ""} seed {seed} ===')
    if kind == 'central200': run_central_long(seed)
    else: run_scaffold_lr(split, seed)
    print(f'  ({(time.time() - t_all) / 60:.0f} min since start)')
print(f'\nEXTRA CHECKS DONE. Settings back to LR = {LR}')


####################################################################################################
# Cell 9b – Results of the extra checks (run after Cell 9; reads only saved files)
####################################################################################################
cen25 = [json.load(open(p)) for p in sorted(glob.glob(f'{RESULTS}/central_seed*.json'))]
cen200 = [json.load(open(p)) for p in sorted(glob.glob(f'{RESULTS}/central{CENTRAL_LONG_EPOCHS}_seed*.json'))]

# ---- A. Fair upper limit ----
rows = {}
if cen25:  rows[f'Centralised, {cen25[0]["epochs"]} epochs'] = ([c['acc'] for c in cen25], [c['macro_f1'] for c in cen25])
if cen200: rows[f'Centralised, {CENTRAL_LONG_EPOCHS} epochs (same passes as FL)'] = ([c['acc'] for c in cen200], [c['macro_f1'] for c in cen200])
for s in ['S0', 'S1']:
    a = fl_vals('fedavg', s, 'acc')
    if a: rows[f'FedAvg {s} (last 10 rounds)'] = (a, fl_vals('fedavg', s, 'macro_f1'))
df = pd.DataFrame({'accuracy': [mstd(a) for a, _ in rows.values()], 'macro-F1': [mstd(f) for _, f in rows.values()],
                   'n': [len(a) for a, _ in rows.values()]}, index=list(rows))
print('=== A. Centralised upper limit: 25 vs 200 epochs ==='); print(df.to_string())
df.to_csv(f'{OUT}/table_central_200.csv')
if cen200:
    print('\nCentralised 200 epochs, accuracy during training (mean over seeds):')
    ep = [e['epoch'] for e in cen200[0]['curve']]
    print('  ' + '  '.join(f'ep{e}: {np.mean([c["curve"][i]["acc"] for c in cen200]):.3f}' for i, e in enumerate(ep)))

# ---- B. SCAFFOLD with a smaller learning rate (seed 1) ----
T = {}
for s in SCAFFOLD_CHECK_SPLITS:
    p = f'{RESULTS}/{scaffold_lr_tag(s)}.json'
    cand = {f'FedAvg, LR {LR}': runs.get(('fedavg', s, 1)),
            f'SCAFFOLD, LR {LR}': runs.get(('scaffold', s, 1)),
            f'SCAFFOLD, LR {SCAFFOLD_CHECK_LR}': json.load(open(p)) if os.path.exists(p) else None}
    for name, L in cand.items():
        if L is None: continue
        acc = np.mean([e['acc'] for e in last10(L)]); f1 = np.mean([e['macro_f1'] for e in last10(L)])
        best = max(e['acc'] for e in L['evals'])
        T.setdefault(name, {})[f'{s} acc'] = f'{acc:.3f}'
        T[name][f'{s} macro-F1'] = f'{f1:.3f}'
        T[name][f'{s} best round acc'] = f'{best:.3f}'
if T:
    df = pd.DataFrame(T).T.fillna('')
    print('\n=== B. SCAFFOLD with a smaller learning rate (seed 1, last 10 rounds) ==='); print(df.to_string())
    df.to_csv(f'{OUT}/table_scaffold_lr.csv')

# ---- C. Where FedLC's mistakes go on S3 (no new training) ----
def where_preds_go(m, s, true_c):
    P = [np.array(p) for (mm, ss, _), L in runs.items() if mm == m and ss == s for p in L['last_preds']]
    if not P: return None
    got = np.concatenate([p[Y_TE == true_c] for p in P])
    share = np.bincount(got, minlength=10) / len(got)
    return ', '.join(f'{NAMES[j]} {100 * share[j]:.0f}%' for j in np.argsort(-share)[:3] if share[j] >= 0.03)
if ('fedlc', 'S3') in REC and ('fedavg', 'S3') in REC:
    drop = REC[('fedavg', 'S3')] - REC[('fedlc', 'S3')]
    print('\n=== C. S3: fault types FedLC recognises much worse than FedAvg, and what FedLC calls them instead ===')
    for c in np.argsort(-drop):
        if drop[c] < 0.2: break
        print(f'  {NAMES[c]} (held by {(COUNTS["S3"][:, c] > 0).sum()} sites): recall FedAvg {REC[("fedavg", "S3")][c]:.2f} '
              f'-> FedLC {REC[("fedlc", "S3")][c]:.2f}.  FedLC predicts: {where_preds_go("fedlc", "S3", c)}')
    print('  Sites holding each class in S3:', {NAMES[c]: int((COUNTS['S3'][:, c] > 0).sum()) for c in range(10)})
