# Datasets (EMNIST / MNIST) — how to obtain them

The raw EMNIST/MNIST data used by the experiments is **not stored in this
repository**. Each raw image file exceeds GitHub's 100 MB per-file limit, and
the full set is ~2.2 GB of *public* data that is regenerable with a single
command — so it is kept locally and git-ignored (`analysis/data/` in
[.gitignore](../.gitignore)), not versioned.

## How to get the data

The code downloads it automatically via `torchvision` the first time you run
it. For example, `analysis/emnist.py` does:

```python
from torchvision.datasets import EMNIST
EMNIST(root="./data", split="digits", train=True, download=True)
```

To fetch everything up front:

```bash
# from the repo root, with the project venv active
python - <<'PY'
from torchvision.datasets import EMNIST, MNIST
root = "analysis/data"
for split in ["digits", "balanced", "letters", "byclass", "bymerge", "mnist"]:
    EMNIST(root=root, split=split, train=True,  download=True)
    EMNIST(root=root, split=split, train=False, download=True)
MNIST(root=root, train=True,  download=True)
MNIST(root=root, train=False, download=True)
print("done")
PY
```

This recreates `analysis/data/EMNIST/raw/*.ubyte` (and MNIST) locally. The
experiments in `experiments/` expect the data under the `root` each script
passes to torchvision (see each `config.yaml` / script header).

## Note

Only the **raw datasets** are ignored. All experiment *outputs*
(`results_summary.csv`, `meta.json`, figures, reports, etc.) are versioned
normally and are already in the repo.
