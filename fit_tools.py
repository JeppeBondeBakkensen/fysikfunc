import numpy as np
from scipy.optimize import curve_fit

# The model functions


def Gaussian(x, A, mu, sigma):
    return A * np.exp(-((x - mu) ** 2) / (2 * sigma**2))


def Gaussian_background(x, A, mu, sigma, C):
    return Gaussian(x, A, mu, sigma) + C


def Cauchy(x, A, x0, gamma, C):
    return A * (gamma**2 / ((x - x0) ** 2 + gamma**2)) + C


# Now i will make a generic helper with for functions so that i can use it in the future


def _fit_model(x, y, yerr, model, p0):
    popt, pcov = curve_fit(
        model,
        x,
        y,
        p0=p0,
        sigma=yerr,
        absolute_sigma=True,
    )

    # parameter uncertainties
    perr = np.sqrt(np.diag(pcov))

    # fitted curve
    y_fit = model(x, *popt)

    # data - model
    residuals = y - y_fit

    return popt, perr, y_fit, residuals


# Here is the so called fit_helper for the specifik functins that
# we have used in this assignment


def fit_Gaussian(x, y, yerr):
    A0 = np.max(y)
    mu0 = x[np.argmax(y)]
    sigma0 = (np.max(x) - np.min(x)) / 10

    p0 = [A0, mu0, sigma0]
    return _fit_model(x, y, yerr, Gaussian, p0)


def fit_Gaussian_background(x, y, yerr):
    A0 = np.max(y)
    mu0 = x[np.argmax(y)]
    sigma0 = (np.max(x) - np.min(x)) / 10
    C0 = np.min(y)

    p0 = [A0, mu0, sigma0, C0]
    return _fit_model(x, y, yerr, Gaussian_background, p0)


def fit_Cauchy(x, y, yerr):
    A0 = np.max(y)
    x0 = x[np.argmax(y)]
    gamma0 = (np.max(x) - np.min(x)) / 10
    C0 = np.min(y)

    p0 = [A0, x0, gamma0, C0]
    return _fit_model(x, y, yerr, Cauchy, p0)
