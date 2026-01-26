"""Tools for fitting transmission resonance spectra.

There are four options to fit the signal of an optical cavity transmission 
resonance:
    - a simple Lorentzian;
    - a Lorentzian with background oscillations due to a Fabry-Perot cavity 
formed at the facets of the chip's waveguide;
    - a Lorentzian with frequency splitting (usually arises for high-Q optical
modes);
    - a Lorentzian with frequency splitting and background oscillations.

The mathematical expression is available in the supplemental material of [1].

References
----------
[1] Rodrigues, Caique C., et al. "Cross-polarized stimulated Brillouin 
scattering in lithium niobate waveguides." Physical review letters 134.11 
(2025): 113601.
"""
import numpy as np
import lmfit


def fit_optical_mode(xdata, ydata, fun_model, params: dict = None, param_hints: dict = None):
    model = lmfit.Model(fun_model)
    if param_hints is not None:
        for key, val in param_hints.items():
            model.set_param_hint(key, expr=val)
    params = model.make_params(**params)
    result = model.fit(ydata, params, Δ=xdata, method='leastsq')
    return result

def optical_mode(Δ, Δ0, κ, κe, V0):
    num = 2j*κe
    den = 2*(Δ-Δ0) + 1j*κ
    transmission = abs(1 - num/den)**2
    return V0*transmission

def splitted_optical_mode(Δ, Δ0, κ, κe, V0, J):
    num = 4*J**2 - (2*(Δ-Δ0) + 1j*κ)*(2*(Δ-Δ0) + 1j*(κ-2*κe))
    den = 4*J**2 - (2*(Δ-Δ0) + 1j*κ)**2
    transmission = abs(num/den)**2
    return V0*transmission

def optical_mode_with_fabry_perot(Δ, Δ0, κ, κe, V0, R1, R2, δ, δΔ):
    num = np.sqrt((1-R1)*(1-R2))*(2*(Δ-Δ0) + 1j*κ)*(2*(Δ-Δ0) + 1j*(κ-2*κe))
    den = np.exp(1j*δ*((Δ-Δ0) - δΔ))*np.sqrt(R1*R2)*(2*(Δ-Δ0) + 1j*(κ-2*κe))**2 - (2*(Δ-Δ0) + 1j*κ)**2
    transmission = abs(num/den)**2
    return V0*transmission

def splitted_optical_mode_with_fabry_perot(Δ, Δ0, κ, κe, V0, J, R1, R2, δin, δΔin, δout, δΔout):
    δ1 = δin*((Δ-Δ0) - δΔin)
    δ2 = δout*((Δ-Δ0) - δΔout)
    num = np.sqrt((1-R1)*(1-R2))*((2*(Δ-Δ0) + 1j*κ)*(2*(Δ-Δ0) + 1j*(κ-2*κe)) - 4*J**2)
    den = np.exp(2j*(δ1+δ2))*np.sqrt(R1*R2)*(4*J**2 - (2*(Δ-Δ0) + 1j*(κ-2*κe))**2) + 4j*J*κe*(np.sqrt(R1)*np.exp(2j*δ1) + np.sqrt(R2)*np.exp(2j*δ2)) - 4*J**2 + (2*(Δ-Δ0) + 1j*κ)**2
    transmission = abs(num/den)**2
    return V0*transmission