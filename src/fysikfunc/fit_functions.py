import numpy as np


def Gaussian(x: float, A: float, mu: float, sigma: float) -> float:
    return A * np.exp(-((x - mu) ** 2) / (2 * sigma**2))


def Gaussian_background(x, A, mu, sigma, C):
    return Gaussian(x, A, mu, sigma) + C


def Cauchy(x, A, x0, gamma, C):
    return A * (gamma**2 / ((x - x0) ** 2 + gamma**2)) + C
