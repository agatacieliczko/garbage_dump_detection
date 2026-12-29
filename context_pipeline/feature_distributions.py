
import pandas as pd
import matplotlib.pyplot as plt


#code for the boxplot
df = pd.read_csv("test_labeled.csv")

features = ["score", "green_fraction", "edge_density", ]

class_names = {
    0: "Domestic",
    1: "Construction",
    2: "Covered",
    3: "Agriculture"
}

# Color palette
dark_green = "#3f432c"
brown = "#301900"
pink = "#efbdbd"
dark_blue = "#1c375f"
# background = "#e3dfd7"
background = "white"

fig, axes = plt.subplots(3, 4, figsize=(16, 10))
fig.patch.set_facecolor(background)

for row, feature in enumerate(features):

    for col, (class_id, class_name) in enumerate(class_names.items()):

        ax = axes[row, col]
        ax.set_facecolor(background)

        df_class = df[df["class_id"] == class_id]

        false_detections = df_class[df_class["label"] == 0][feature]
        real_detections = df_class[df_class["label"] == 1][feature]

        bp = ax.boxplot(
            [false_detections, real_detections],
            labels=["False", "Real"],
            showfliers=False,
            patch_artist=True,
            widths=0.55
        )

        # Different colors for false and real detections
        colors = [dark_green, pink]

        for box, color in zip(bp["boxes"], colors):
            box.set_facecolor(color)
            box.set_edgecolor(dark_blue)
            box.set_linewidth(1.2)

        for median in bp["medians"]:
            median.set_color(brown)
            median.set_linewidth(2)

        for whisker in bp["whiskers"]:
            whisker.set_color(dark_blue)
            whisker.set_linewidth(1)

        for cap in bp["caps"]:
            cap.set_color(dark_blue)
            cap.set_linewidth(1)

        # Titles and labels
        ax.set_title(class_name if row == 0 else "", color=dark_blue)
        ax.set_ylabel(
            feature.replace("_", " ").title() if col == 0 else "",
            color=dark_blue
        )

        ax.tick_params(colors=dark_blue)

        # Subtle grid
        ax.grid(
            axis="y",
            color=dark_blue,
            alpha=0.12,
            linestyle="--",
            linewidth=0.6
        )
        ax.set_axisbelow(True)

        # Surrounding box line
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(dark_blue)
            spine.set_linewidth(1.2)

fig.suptitle(
    "Feature Distributions: Real vs False Detections",
    fontsize=16,
    color=dark_blue
)

plt.tight_layout()
plt.savefig(
    "Feature_distributions_all.png",
    dpi=300,
    facecolor=background
)
plt.show()
