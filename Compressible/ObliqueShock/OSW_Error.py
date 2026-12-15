# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq, minimize_scalar
from pathlib import Path

# %%

GA = 1.4

TH = np.linspace(0.0001,90,2000)*(np.pi / 180)

MA = np.linspace(2,4,2)


HERE = Path(__file__).resolve().parent

data = np.genfromtxt(HERE / 'Output.csv', delimiter=',')[:,1:]

def solveOSW(theta, ma):
    """Return (weak, strong) shock ratios, each as (pr, rhor, Tr).
    Both are NaN if theta exceeds the maximum deflection (detached shock)."""

    def theta_of_beta(beta):
        # theta-beta-M relation
        return np.arctan(2*(1/np.tan(beta)) * ((np.sin(beta)**2)*(ma**2) - 1) / ((ma**2)*(GA+np.cos(2*beta)) + 2))

    mu = np.arcsin(1/ma)  # Mach angle: theta = 0 (weak limit)

    # Maximum deflection angle splits the weak and strong branches
    res = minimize_scalar(lambda b: -theta_of_beta(b), bounds=(mu, np.pi/2), method="bounded")
    beta_max, theta_max = res.x, -res.fun

    if theta >= theta_max:
        nan = (np.nan, np.nan, np.nan)
        return nan, nan

    def fun(beta):
        return theta_of_beta(beta) - theta

    # Weak root lies in [mu, beta_max]; strong root in [beta_max, 90 deg]
    beta_weak = brentq(fun, mu, beta_max)
    beta_strong = brentq(fun, beta_max, np.pi/2)

    return shock_ratios(beta_weak, ma), shock_ratios(beta_strong, ma)


def shock_ratios(beta, ma):

    MNs = (ma**2)*np.sin(beta)**2

    pr = 1 + (2*GA)*( MNs - 1)/(GA+1)

    rhor = (GA+1)*MNs/((GA-1)*MNs + 2)

    Tr = pr/rhor

    return pr, rhor, Tr

if __name__ == "__main__":     # only plot when run directly, not when imported

    TH_deg = np.degrees(TH)

    # (title, y-label) for pressure, density and temperature ratios
    plots = [("Pressure ratio", "P/Pinf"),
             ("Density ratio", "Rho/Rhoinf"),
             ("Temperature ratio", "T/Tinf")]

    axes = []
    for title, ylabel in plots:
        fig, ax = plt.subplots()
        ax.set(title=title, xlabel="θ (deg)", ylabel=ylabel)
        axes.append(ax)

    for ma in MA:
        # Shape (len(TH), 2, 3): [theta, weak/strong, pr/rhor/Tr]
        sol = np.array([solveOSW(th, ma) for th in TH])

        mask = np.isclose(data[:, 0], ma)   # rows for this Mach number only
        data_M = data[mask]

        weak, strong = sol[:, 0, :].T, sol[:, 1, :].T
        for ax, w, s, col in zip(axes, weak, strong, (2, 3, 4)):   # col: Pr, Rhor, Tr
            line, = ax.plot(TH_deg, w, label=f"M = {ma:g}")
            ax.plot(TH_deg, s, "--", color=line.get_color())
            if data_M.size:
                ax.plot(data_M[:, 12], data_M[:, col], "x", color=line.get_color())
   

    for ax in axes:
        ax.legend(title="solid: weak, dashed: strong")

    plt.show()



#print(pr, rhor, Tr)
