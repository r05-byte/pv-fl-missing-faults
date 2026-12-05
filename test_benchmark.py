"""CPU end-to-end test of PV_FL_Benchmark.ipynb on a synthetic PVF-10-like dataset (not a result)."""
import os, sys, json, shutil, glob, numpy as np, nbformat
import matplotlib; matplotlib.use("Agg")
from PIL import Image

SCR = sys.argv[1]
root = os.path.join(SCR, "fake_bench")
shutil.rmtree(root, ignore_errors=True)
classes = ['bottom dirt', 'break', 'debris cover', 'healthy panel', 'hot cell', 'junction box heat',
           'shadow', 'short circuit panel', 'string short circuit', 'substring open circuit']
rng = np.random.RandomState(0)
for split, offset in [("train", 0), ("test", 5)]:
    for i, c in enumerate(classes):
        d = os.path.join(root, "PVF-10", "PVF_10_112x112", split, f"{(i + offset) % 10 + 1:02d}{c}")
        os.makedirs(d)
        n = 40 + 5 * i if split == "train" else 6
        for k in range(n):
            size = (32, 32) if k else (30, 20)
            arr = (rng.rand(size[1], size[0], 3) * 60 + i * 18).astype(np.uint8)
            Image.fromarray(arr).save(os.path.join(d, f"DJI_{split}_{i}_{k}_T.png"))

nb = nbformat.read("/home/claude/pvfl/PV_FL_Benchmark.ipynb", 4)
cells = [c.source for c in nb.cells if c.cell_type == "code"]
assert len(cells) == 10
RES = os.path.join(SCR, "results_bench")
shutil.rmtree(RES, ignore_errors=True); shutil.rmtree(os.path.join(SCR, "pvf10_local"), ignore_errors=True)

def rep(src, pairs):
    for o, n in pairs:
        assert o in src, o
        src = src.replace(o, n)
    return src

cfg = rep(cells[1], [("from google.colab import drive\ndrive.mount('/content/drive')", ""),
                     ("DATA_PATH = ''", f"DATA_PATH = {root!r}"),
                     ("DRIVE     = '/content/drive/MyDrive'", f"DRIVE = {SCR!r}"),
                     ("RESULTS   = DRIVE + '/pv_fl_project/results_benchmark'", f"RESULTS = {RES!r}"),
                     ("DEVICE    = 'cuda'", "DEVICE = 'cpu'"),
                     ("MODEL_NAME     = 'resnet50'", "MODEL_NAME = 'resnet18'"),
                     ("PRETRAINED     = True", "PRETRAINED = False"),
                     ("IMG_SIZE       = 112", "IMG_SIZE = 32"),
                     ("ROUNDS         = 100", "ROUNDS = 4"),
                     ("LOCAL_EPOCHS   = 2", "LOCAL_EPOCHS = 1"),
                     ("BATCH_SIZE     = 32", "BATCH_SIZE = 16"),
                     ("SEEDS          = [1, 2, 3]", "SEEDS = [1, 2]"),
                     ("CKPT_EVERY     = 10", "CKPT_EVERY = 2"),
                     ("CENTRAL_EPOCHS    = 25", "CENTRAL_EPOCHS = 2"),
                     ("LOCAL_ONLY_EPOCHS = 30", "LOCAL_ONLY_EPOCHS = 2")])
data = rep(cells[2], [("LOCAL = '/content/pvf10_local'", f"LOCAL = {os.path.join(SCR, 'pvf10_local')!r}")])

ns = {}
exec("import torch\nGPU_NAME='cpu'\ntorch.set_num_threads(4)", ns)
for src in [cfg, data, cells[3], cells[4]]:
    exec(src, ns)

# ---- Cell 5b: all tests pass except the real-data total (fake data is smaller) ----
exec(cells[5], ns)
fails = [k for k, v in ns["report"].items() if not v["passed"]]
print("FAILED TESTS:", fails)
assert fails == ["Train/test totals are 5025 / 554"], fails
n_tests = len(ns["report"])

# ---- Planted bugs: each must make at least one test fail ----
BUGS = {
    "FedAvg ignores site size": ("shares = [len(i) / total for i in clients]", "shares = [1 / len(clients) for i in clients]"),
    "SCAFFOLD correction sign flipped": ("p.grad.add_(c - ci)", "p.grad.add_(ci - c)"),
    "SCAFFOLD c_i forgets steps": ("/ (steps * LR)", "/ LR"),
    "FedNova forgets to rescale": ("gstate[n].float() - nova_coeff * nova_d[n]", "gstate[n].float() - nova_d[n]"),
    "FedNova ignores momentum": ("if rho == 0: return float(tau)", "return float(tau)"),
    "FedProx pulls the wrong way": ("p.grad.add_(p - g, alpha=HP['fedprox_mu'])", "p.grad.add_(g - p, alpha=HP['fedprox_mu'])"),
    "FedLC shift reversed": ("shift[seen] = tau * counts[seen].float().pow(-0.25)", "shift[seen] = -tau * counts[seen].float().pow(-0.25)"),
    "FedAdam step sign flipped": ("(gstate[n].float() + HP['fedadam_lr']", "(gstate[n].float() - HP['fedadam_lr']"),
    "MOON pairs swapped": ("torch.stack([pos, neg], 1)", "torch.stack([neg, pos], 1)"),
}
caught = {}
for name, (o, n) in BUGS.items():
    exec(rep(cells[4], [(o, n)]), ns)
    exec(cells[5], ns)
    caught[name] = [k for k, v in ns["report"].items() if not v["passed"] and not k.startswith("Train/test totals")]
    print(f"BUG '{name}': caught by {caught[name]}")
assert all(caught.values()), {k: v for k, v in caught.items() if not v}
exec(cells[4], ns)                                    # restore the correct code

# ---- Cell 6 speed, Cell 7 tuning ----
exec(cells[6], ns)
tune = rep(cells[7], [("TUNE_ROUNDS = 30", "TUNE_ROUNDS = 6"),
                      ("TUNE_KEYS = ['lr', 'fedprox_mu', 'fedlc_tau']", "TUNE_KEYS = ['lr', 'fedprox_mu', 'fedlc_tau', 'fedadam_lr', 'moon_mu']")])
exec(tune, ns)
T = json.load(open(os.path.join(RES, "tuning.json")))
assert set(T["chosen"]) == {"lr", "fedprox_mu", "fedlc_tau", "fedadam_lr", "moon_mu"}
assert ns["LR"] == T["chosen"]["lr"]
exec(tune, ns)                                        # second call: everything already done, nothing re-run

# ---- Interrupt SCAFFOLD and MOON mid-run, resume, and compare with an uninterrupted run ----
def crash_after(n_calls):
    real = ns["local_train"]; count = {"n": 0}
    def f(*a, **k):
        count["n"] += 1
        if count["n"] > n_calls: raise KeyboardInterrupt("simulated Colab disconnect")
        return real(*a, **k)
    return real, f
for meth in ["scaffold", "moon"]:
    ref = ns["run_fl"](meth, "S1", 1, f"ref_{meth}", save=False)
    real, f = crash_after(8 * 2 + 3)                  # dies in round 3, after the round-2 checkpoint
    ns["local_train"] = f
    try:
        ns["run_fl"](meth, "S1", 1, f"{meth}_S1_seed1")
    except KeyboardInterrupt as e:
        print(meth, "interrupted:", e)
    ns["local_train"] = real
    assert os.path.exists(os.path.join(RES, f"ckpt_{meth}_S1_seed1.pt"))
    res = ns["run_fl"](meth, "S1", 1, f"{meth}_S1_seed1")
    a = [round(e["acc"], 6) for e in ref["evals"]]; b = [round(e["acc"], 6) for e in res["evals"]]
    print(meth, "uninterrupted:", a, "resumed:", b)
    assert a == b, (a, b)

# ---- Cell 8: all four stages (stage 2/4 skip the runs already finished above) ----
for stage in [1, 2, 3, 4]:
    exec(rep(cells[8], [("STAGE = 1 ", f"STAGE = {stage} ")]), ns)
    exec(rep(cells[8], [("STAGE = 1 ", f"STAGE = {stage} ")]), ns)   # re-run: everything skipped
files = sorted(os.listdir(RES))
assert not any(f.startswith("ckpt") for f in files), files
n_fl = len([f for f in files if "_seed" in f and f.split("_")[0] in ns["METHOD_LABEL"] or f.startswith("fedavg_cw")])
print("result files:", len(files))

# ---- Cell 9: summary ----
exec(cells[9], ns)
out = sorted(os.listdir(os.path.join(RES, "summary")))
print("summary files:", out)
for need in ["table_accuracy.csv", "table_macroF1.csv", "table_vs_fedavg.csv", "table_per_class_S3.csv",
             "table_per_class_S2.csv", "table_per_site.csv", "table_cost.csv", "convergence.png"]:
    assert need in out, need
import pandas as pd
acc = pd.read_csv(os.path.join(RES, "summary", "table_accuracy.csv"), index_col=0)
assert len(acc) == 10, acc.index.tolist()            # local + 8 methods + centralised
assert acc.loc["FedAvg"].str.contains("n=2").all()
print(f"\n{n_tests} tests in Cell 5b; {len(BUGS)} planted bugs all caught")
print("ALL CHECKS PASSED")
