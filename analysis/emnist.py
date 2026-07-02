from torchvision.datasets import EMNIST
from torchvision import transforms
import matplotlib.pyplot as plt

# ============================================================
# LOAD EMNIST
# ============================================================

dataset = EMNIST(
    root="./data",
    split="digits",
    train=True,
    download=True,
    transform=transforms.ToTensor()
)

# ============================================================
# SELECT EXAMPLES
# ============================================================

# You can change these indices if desired
indices = [0, 1, 2]

# ============================================================
# CREATE FIGURE
# ============================================================

fig, axes = plt.subplots(
    nrows=3,
    ncols=3,
    figsize=(6.5, 7.5),
    gridspec_kw={
        "width_ratios": [1, 0.12, 1]
    }
)

# ============================================================
# PLOT EXAMPLES
# ============================================================

for row, idx in enumerate(indices):

    image, label = dataset[idx]

    # --------------------------------------------------------
    # BINARIZATION
    # --------------------------------------------------------

    binary = (image > 0.5).float()

    # --------------------------------------------------------
    # ORIGINAL IMAGE
    # --------------------------------------------------------

    axes[row, 0].imshow(
        image.squeeze(),
        cmap="gray"
    )

    axes[row, 0].axis("off")

    # --------------------------------------------------------
    # ARROW
    # --------------------------------------------------------

    axes[row, 1].axis("off")

    axes[row, 1].text(
        0.5,
        0.5,
        r"$\rightarrow$",
        fontsize=34,
        ha="center",
        va="center"
    )

    # --------------------------------------------------------
    # BINARY IMAGE
    # --------------------------------------------------------

    axes[row, 2].imshow(
        binary.squeeze(),
        cmap="gray"
    )

    axes[row, 2].axis("off")

# ============================================================
# COLUMN TITLES
# ============================================================

axes[0, 0].set_title(
    "Grayscale EMNIST",
    fontsize=13,
    pad=12
)

axes[0, 2].set_title(
    "Binary input",
    fontsize=13,
    pad=12
)

# ============================================================
# LAYOUT ADJUSTMENTS
# ============================================================

fig.subplots_adjust(
    wspace=0.02,
    hspace=0.08
)

# ============================================================
# SAVE FIGURE
# ============================================================

plt.savefig(
    "fig_emnist_binary_clean.png",
    dpi=400,
    bbox_inches="tight",
    facecolor="white"
)

# ============================================================
# SHOW
# ============================================================

plt.show()
