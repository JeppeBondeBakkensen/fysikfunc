import matplotlib.pyplot as plt

# These are functions that are able to call from the file before and actually
# make them analyzable through a plot


def plot_data_and_fits(x, y, yerr, y_fit_G, y_fit_GBG, y_fit_C):
    plt.figure(figsize=(7, 5))

    plt.errorbar(
        x,
        y,
        yerr=yerr,
        fmt="o",
        capsize=1,
        color="cornflowerblue",
        label="Error",
    )

    plt.plot(x, y_fit_G, label="Gaussian", color="mediumslateblue")
    plt.plot(x, y_fit_GBG, label="Gaussian + background", color="lightcoral")
    plt.plot(x, y_fit_C, label="Cauchy/Lorentz + background", color="mediumorchid")

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("The three different plots")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# This def. is used for the plot for the residuals
def plot_residuals(x, res_G, res_GBG, res_C):
    plt.figure(figsize=(6, 4))

    # Baseline for "no error"
    plt.axhline(0, color="k", linewidth=0.8)

    plt.plot(x, res_G, label="Res Gaussian", color="limegreen")
    plt.plot(x, res_GBG, label="Res Gaussian + background", color="darkgreen")
    plt.plot(x, res_C, label="Res Cauchy + background", color="springgreen")

    plt.xlabel("x")
    plt.ylabel("Residuals")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
