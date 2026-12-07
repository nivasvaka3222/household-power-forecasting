"""Shared plot style and display helpers used by every notebook."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Markdown, display


BLUE, ORANGE, GREY, RED, GREEN, PURPLE = "#175775", "#b95219", "#65727b", "#a23b3b", "#42794b", "#784d85"


def apply_plot_style():
    """Sets one consistent matplotlib style for all figures."""
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "legend.frameon": False,
    })


def save_figure(fig, folder, name):
    """Saves a figure as a PNG in the given folder and displays it."""
    fig.savefig(folder / f"{name}.png")
    plt.show()
    plt.close(fig)


def format_dates(ax, minticks=4, maxticks=9):
    """Applies concise date labels to the x-axis."""
    locator = mdates.AutoDateLocator(minticks=minticks, maxticks=maxticks)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def mark_origins(ax, origins):
    """Draws a dotted vertical line at each forecast origin after the first."""
    for origin in pd.unique(pd.Series(origins))[1:]:
        ax.axvline(origin, color="0.5", linestyle=":", linewidth=1)


def show_table(table, caption, precision=2):
    """Displays a table under a bold caption with its numeric columns rounded."""
    numeric_columns = table.select_dtypes("number").columns
    display(Markdown(f"**{caption}**"))
    display(table.round({column: precision for column in numeric_columns}))
