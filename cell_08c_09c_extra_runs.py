####################################################################################################
# Cell 8c – Reviewer checks (run after Cells 1–5; safe to re-run, finished runs are skipped)
####################################################################################################
# 'scaffold_sgd' – Does SCAFFOLD still collapse on S2 WITHOUT momentum? With momentum 0 our SCAFFOLD
#    is exactly the original algorithm, so this tests whether the collapse comes from our momentum
#    adjustment. FedAvg is run with the same plain-SGD settings as its partner. S2, seed 1, 2 runs.
#    Plain SGD uses LR 0.3: with momentum 0.9 each step moves about 1/(1-0.9) = 10x the LR, so 0.3
#    without momentum matches the step size of 0.03 with momentum.
# 'fedlc_nomask' – Is FedLC's failure on S3 caused by leaving unseen classes out of each site's
#    softmax? Same FedLC (tau 1.0), but unseen classes stay in the softmax with no shift. S3, seeds 1–3.
# 'fedlc_tau05' – Is it caused by the strength tau = 1.0? Same FedLC with tau = 0.5. S3, seeds 1–3.
# Each run takes about 15 min on an A100. Put the most important first; drop items if short of time.
CHECKS_TO_RUN = ['scaffold_sgd', 'fedlc_nomask', 'fedlc_tau05']

SGD_LR = 0.3
FEDLC_MASK_UNSEEN = True                                    # True = the FedLC used in all main runs

def fedlc_loss(logits, y, counts, tau):
    # Same as Cell 5. Only when FEDLC_MASK_UNSEEN is False do unseen classes stay in the softmax.
    seen = counts > 0
    shift = torch.full((10,), float('inf') if FEDLC_MASK_UNSEEN else 0.0, device=logits.device)
    shift[seen] = tau * counts[seen].float().pow(-0.25)
    return F.cross_entropy(logits.float() - shift, y)

CHECK_RUNS = {   # tag: (method, split, seed, settings changed for this run only)
    'scaffold_sgd_S2_seed1': ('scaffold', 'S2', 1, {'MOMENTUM': 0.0, 'LR': SGD_LR}),
    'fedavg_sgd_S2_seed1':   ('fedavg',   'S2', 1, {'MOMENTUM': 0.0, 'LR': SGD_LR}),
    **{f'fedlc_nomask_S3_seed{sd}': ('fedlc', 'S3', sd, {'FEDLC_MASK_UNSEEN': False}) for sd in SEEDS},
    **{f'fedlc_tau05_S3_seed{sd}':  ('fedlc', 'S3', sd, {'HP.fedlc_tau': 0.5}) for sd in SEEDS},
}
GROUP = {'scaffold_sgd': ['scaffold_sgd_S2_seed1', 'fedavg_sgd_S2_seed1'],
         'fedlc_nomask': [f'fedlc_nomask_S3_seed{sd}' for sd in SEEDS],
         'fedlc_tau05':  [f'fedlc_tau05_S3_seed{sd}' for sd in SEEDS]}

def run_check(tag):
    if os.path.exists(f'{RESULTS}/{tag}.json'):
        print(tag, 'already done'); return json.load(open(f'{RESULTS}/{tag}.json'))
    method, split, seed, change = CHECK_RUNS[tag]
    g = globals()
    old = {k: (HP['fedlc_tau'] if k == 'HP.fedlc_tau' else g[k]) for k in change}
    try:
        for k, v in change.items():
            if k == 'HP.fedlc_tau': HP['fedlc_tau'] = v
            else: g[k] = v
        log = run_fl(method, split, seed, tag)
    finally:                                                # always put the main settings back
        for k, v in old.items():
            if k == 'HP.fedlc_tau': HP['fedlc_tau'] = v
            else: g[k] = v
    return log

todo = [t for c in CHECKS_TO_RUN for t in GROUP[c] if not os.path.exists(f'{RESULTS}/{t}.json')]
print(f'{len(todo)} check runs to do: {todo}')
t_all = time.time()
for i, tag in enumerate(todo, 1):
    print(f'\n=== [{i}/{len(todo)}] {tag} ===')
    run_check(tag)
    print(f'  ({(time.time() - t_all) / 60:.0f} min since start)')
print(f'\nCHECKS DONE. Settings back to LR = {LR}, momentum = {MOMENTUM}, FedLC tau = {HP["fedlc_tau"]}, '
      f'mask unseen = {FEDLC_MASK_UNSEEN}')


####################################################################################################
# Cell 9c – Results of the reviewer checks (run after Cell 9; reads only saved files)
####################################################################################################
def load_tag(tag):
    p = f'{RESULTS}/{tag}.json'
    return json.load(open(p)) if os.path.exists(p) else None
def l10(L, k): return np.mean([e[k] for e in last10(L)])

# ---- A. SCAFFOLD without momentum (S2, seed 1) ----
rows = {'FedAvg, momentum 0.9, LR 0.03 (main run)': runs.get(('fedavg', 'S2', 1)),
        'SCAFFOLD, momentum 0.9, LR 0.03 (main run)': runs.get(('scaffold', 'S2', 1)),
        f'FedAvg, plain SGD, LR {SGD_LR}': load_tag('fedavg_sgd_S2_seed1'),
        f'SCAFFOLD, plain SGD, LR {SGD_LR} (= original SCAFFOLD)': load_tag('scaffold_sgd_S2_seed1')}
T = {k: {'accuracy': f"{l10(L, 'acc'):.3f}", 'macro-F1': f"{l10(L, 'macro_f1'):.3f}",
         'best round acc': f"{max(e['acc'] for e in L['evals']):.3f}"} for k, L in rows.items() if L}
if T:
    df = pd.DataFrame(T).T
    print('=== A. SCAFFOLD with and without momentum, S2, seed 1 (last 10 rounds) ==='); print(df.to_string())
    df.to_csv(f'{OUT}/table_check_scaffold_sgd.csv')

# ---- B. FedLC variants on S3 (mean over seeds) ----
SHOW = ['junction box heat', 'shadow', 'debris cover', 'healthy panel', 'hot cell', 'string short circuit']
variants = {'FedAvg': [runs[k] for k in runs if k[0] == 'fedavg' and k[1] == 'S3'],
            'FedLC tau 1.0, unseen left out (main)': [runs[k] for k in runs if k[0] == 'fedlc' and k[1] == 'S3'],
            'FedLC tau 1.0, unseen kept in': [L for L in (load_tag(f'fedlc_nomask_S3_seed{sd}') for sd in SEEDS) if L],
            'FedLC tau 0.5, unseen left out': [L for L in (load_tag(f'fedlc_tau05_S3_seed{sd}') for sd in SEEDS) if L]}
T = {}
for name, Ls in variants.items():
    if not Ls: continue
    rec = np.mean([recall_vec(L['last_preds'], L['y_true']) for L in Ls], 0)
    row = {'n': len(Ls), 'accuracy': mstd([l10(L, 'acc') for L in Ls]), 'macro-F1': mstd([l10(L, 'macro_f1') for L in Ls])}
    row.update({f'recall {PAPER_NAME[c]}': f'{rec[CLASS_NAMES.index(c)]:.3f}' for c in SHOW})
    T[name] = row
if T:
    df = pd.DataFrame(T).T
    print('\n=== B. FedLC variants on S3 (last 10 rounds, mean over seeds) ==='); print(df.to_string())
    df.to_csv(f'{OUT}/table_check_fedlc_variants.csv')
    jb = CLASS_NAMES.index('junction box heat')
    for name, Ls in variants.items():
        if not Ls or name == 'FedAvg': continue
        got = np.concatenate([np.array(p)[Y_TE == jb] for L in Ls for p in L['last_preds']])
        share = np.bincount(got, minlength=10) / len(got)
        top = ', '.join(f'{NAMES[j]} {100 * share[j]:.0f}%' for j in np.argsort(-share)[:3] if share[j] >= 0.03)
        print(f'  {name}: junction box images predicted as {top}')
