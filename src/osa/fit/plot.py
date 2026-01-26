import numpy as np
import matplotlib.pyplot as plt


def plot_fit(X, Y, plottype='line', annotate=False, MZI=None, idx_MZI_peaks=None, result=None, plot_initial_fit=False):
    """Plot fit with data.
    """
    fig, ax = plt.subplots(figsize=(12,4))
    fig.tight_layout()

    if plottype=='scatter':
        ax.scatter(X, Y, c='black', s=50)
        if annotate:
            counter=0
            for i in X:
                ax.annotate(str(i), xy=(i, Y[counter]), size=10, c='blue')
                counter += 1
                
    elif plottype=='line':
        ax.plot(X, Y, c='black', linewidth=3)

    ax.set_xlim(X[0], X[-1])
    ax.set_xlabel("X", size=15)
    ax.set_ylabel("Y", size=15)
    ax.tick_params(direction='out', length=6, width=2, labelsize=15)
    ax.grid(True)
    if MZI is not None:
        ax.plot(X, MZI, c="blue", linewidth=2, alpha=0.5)
        if idx_MZI_peaks is not None:
            ax.scatter(X[idx_MZI_peaks], MZI[idx_MZI_peaks], c="blue")
    if result is not None:
        if plot_initial_fit:
            ax.plot(X, result.init_fit, c='green', linewidth=2, linestyle='dashed', label='initial fit')
        ax.plot(X, result.best_fit, c='red', linewidth=2, linestyle='dashed', label='best fit')
        ax.legend()
        # return result.params
    plt.show()