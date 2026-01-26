"""Tools for spectrum calibration using Mach-Zehnder Interferometer (MZI), 
reference wavelengths (e.g., HCN), etc.
"""
import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import find_peaks
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.constants import lambda2nu, nu2lambda
import warnings

from typing import Tuple

from .wlref import hcn


def baseline_als(y, lam, p, niter=10):
    """This function finds the background of an array. See 
    https://stackoverflow.com/questions/29156532/python-baseline-correction-library
    """
    L = len(y)
    D = sparse.diags([1,-2,1],[0,-1,-2], shape=(L,L-2))
    w = np.ones(L)
    for _ in range(niter):
        W = sparse.spdiags(w, 0, L, L)
        Z = W + lam * D.dot(D.transpose())
        z = spsolve(Z, w*y)
        w = p * (y > z) + (1-p) * (y < z)
    return z

def background_flattening(y, lam=10**5, baseline_up=False, baseline_down=False):
    """This function finds the background of an array and provides a new array 
    normalized by this background.
    You can choose whether the background is at the top or bottom, depending 
    on your data type.
    """
    if baseline_up==True:
        y_baseline_up = baseline_als(y, lam=lam, p=1, niter=10)
    else:
        y_baseline_up = np.max(y)

    if baseline_down==True:
        y_baseline_down = baseline_als(y, lam=lam, p=0, niter=10)
    else:
        y_baseline_down = np.min(y)

    y_normalized = (y-y_baseline_down)/(y_baseline_up-y_baseline_down)
    return [y_normalized, y_baseline_up, y_baseline_down]

def calibrate_mzi(mzi, idx_ref_1, idx_ref_2, wl1, wl2, height=.75, distance=10, 
    uncertainty_wl1=0.0, uncertainty_wl2=0.0):
    r"""Calculate the free spectral range (FSR) of the Mach–Zehnder 
    interferometer (MZI) given two reference wavelengths, typically peaks from 
    the HCN absorptium spectrum.

    The FSR is given by

    .. math::
        FSR = \dfrac{|f_2 - f_1|}{m/2},

    where: 
        - f1 and f2 are the reference frequencies at known positions in the MZI
    signal; 
        - m is the number of extreme points (peaks and valleys) in the MZI
     signal.
    Therefore, the FSR uncertainty is given by:

    .. math::
        \Delta FSR = \sqrt{\left( \dfrac{\partial FSR}{\partial m} \right)^2 (\Delta m)^2 + \left( \dfrac{\partial FSR}{\partial f_1} \right)^2 (\Delta f_1)^2 + \left( \frac{\partial FSR}{\partial f_2} \right)^2 (\Delta f_2)^2 }

    .. math::
        \implies \Delta FSR = \Delta FSR = \sqrt{ \left( \dfrac{f_2 - f_1}{m^2/2} \right)^2 \Delta m^2 + \left( \dfrac{2}{m} \right)^2 \Delta f_1^2 + \left( \dfrac{2}{m} \right)^2 \Delta f_2^2 }
        
    In this function we count only peaks and valleys (we could also count 
    intermediate values to get better uncertanty on m) so the uncertainty
    for m is 1. Therefore, if the uncertainty for f1 and f2 are onsidered 
    to be zero, we have:

    .. math::
        \Delta FSR = \dfrac{FSR}{m}.


    Parameters
    ----------
    mzi : array
        MZI signal. Must be normalized between zero and one.
    idx_ref_1 : int
        Index of the position of the first reference wavelength on the MZI 
        data.
    idx_ref_2 : int
        Index of the position of the second reference wavelength on the MZI 
        data.
    wl1 : float 
        Wavelength of the first reference, given in meters.
    wl2 : float
        Wavelength of the second reference, given in meters.
    height : float
        Minimum height required for a local maximum to be considered a peak.
        Should be between .5 and 1.0 if the signal mzi is normalized between 
        zero and one.
    distance : int
        Minimum number of points between two peaks. If two consecutive local 
        maximum points don't satisfy this criteria, the second point will be 
        discarded as a peak.
    uncertainty_wl1 : float
        Wavelength reference 1 uncertainty, gicen in meters.
    uncertainty_wl2 : float
        Wavelength reference 2 uncertainty, gicen in meters.

    Returns
    -------
    [fsr, fsr_uncertainty] : Tuple[float]
        MZI's FSR and FSR's uncertainty for the frequency span between the 
        given references.
    """
    def _check_parameters() -> Tuple[bool, str]:
        ok = True
        err_msg = ""
        if (len(mzi) < idx_ref_1) or (len(mzi) < idx_ref_2):
            err_msg += "The params 'idx_ref' must be in the range of the mzi param.\n"
            ok = False
        if idx_ref_1 == idx_ref_2:
            err_msg += "The params 'idx_ref' must be different.\n"
            ok = False
        if not isinstance(idx_ref_1, (int, np.int64, np.int32)):
            err_msg += "The parameter 'idx_ref_1' must be integer.\n"
            ok = False
        if not isinstance(idx_ref_2, (int, np.int64, np.int32)):
            err_msg += "The parameter 'idx_ref_2' must be integer.\n"
            ok = False
        if not isinstance(distance, (int, np.int64, np.int32)):
            err_msg += "The parameter 'distance' must be integer.\n"
            ok = False
        if height <= .5:
            warnings.warn("The 'height' param should be in the ]0.5; 1.0] interval.\n")
        return ok, err_msg

    ok, err_msg = _check_parameters()
    if not ok:
        raise ValueError(err_msg)
    if idx_ref_1 < idx_ref_2:
        cropped_mzi = mzi[idx_ref_1:idx_ref_2].copy()
    else: # idx_ref_1 > idx_ref_2; the == case is handled by _check_parameters function.
        cropped_mzi = mzi[idx_ref_2:idx_ref_1].copy()
    idx_max_MZI = find_peaks(cropped_mzi, height=height, distance=distance)[0]
    idx_min_MZI = find_peaks(1-cropped_mzi, height=height, distance=distance)[0]
    diff_num_extreme_points = len(idx_max_MZI) - len(idx_min_MZI)
    if 1 < abs(diff_num_extreme_points):
        warning_msg = f"Number of MZI local max and min, respc.: {idx_max_MZI}, {idx_min_MZI}. "
        warning_msg += f"Defective MZI calibration: difference between local maxima and minima"
        warning_msg += f" ({abs(diff_num_extreme_points)}) is higher than 1."
        warnings.warn(warning_msg)
    # print(len(idx_max_MZI), len(idx_min_MZI))
    num_extreme_points = len(idx_max_MZI) + len(idx_min_MZI)
    f1, f2 = lambda2nu(wl1), lambda2nu(wl2)
    df1, df2 = abs(lambda2nu(wl1+uncertainty_wl1) - lambda2nu(wl1+uncertainty_wl1)), abs(lambda2nu(wl2+uncertainty_wl2) - lambda2nu(wl2+uncertainty_wl2))
    freq_span = np.abs(f1 - f2)
    fsr = freq_span / (num_extreme_points/2.0)
    fsr_uncertainty = np.sqrt( (freq_span/(.5*num_extreme_points**2))**2 + (2*df1/num_extreme_points)**2 + (2*df2/num_extreme_points)**2 )  # reduces to (fsr/2)/num_extreme_points if uncertainty for reference peaks are zero.
    return [fsr, fsr_uncertainty]

def calculate_mzi_dispersion(mzi, idx_peaks, peaks_wavelengths):
    """Calculate the free spectral range (FSR) of a Mach-Zehnder 
    Interferometer between each consecutive pair of peaks given as input.

    Parameters
    ----------
    mzi : array
        MZI signal. Must be normalized between zero and one. 
    idx_peaks : List[int]
        List of ORDERED indices of the reference peaks' position in the spectrum.
    peaks_wavelengths : array
        Wavelength of each reference peak, given in meters.

    Returns
    -------
    Tuple[List[float], List[float], List[float]]
        The first array has the FSRs calculated from each pair of consecutive 
        peaks; the second array has corresponding uncertainty for each FSR; 
        the third array has the corresponding absolute frequencies for each 
        FSR.
    """
    def _check_parameters() -> Tuple[bool, str]:
        ok = True
        err_msg = ""
        if len(idx_peaks) < 2:
            err_msg += "The 'idx_peaks' parameter must have at least two peaks.\n"
            ok = False
        return ok, err_msg

    ok, err_msg = _check_parameters()
    if not ok:
        raise ValueError(err_msg)

    fsrs = []
    fsrs_uncertainties = []
    freqs = []
    for idx in range(len(idx_peaks)-1):
        temp_fsr, temp_fsr_uncertainty = calibrate_mzi(
            mzi, 
            idx_peaks[idx], idx_peaks[idx+1], 
            peaks_wavelengths[idx], peaks_wavelengths[idx+1])
        temp_freq = np.mean([
            lambda2nu(peaks_wavelengths[idx]), 
            lambda2nu(peaks_wavelengths[idx+1]) ])
        fsrs.append(temp_fsr)
        fsrs_uncertainties.append(temp_fsr_uncertainty)
        freqs.append(temp_freq)

    return np.array(fsrs), np.array(fsrs_uncertainties), np.array(freqs)

def calculate_mzi_dispersion_from_hcn(mzi, idx_peaks, idx_R0_peak, x_axis="w"):
    """Calculate the free spectral range (FSR) of a Mach-Zehnder Interferometer 
    between each consecutive pair of peaks from the HCN absorption spectrum.

    Important: there must be no missing peak, i.e., all peaks must be 
    consecutive. For instance, passing the indices of peaks R2, R0, P1, P3, P5 
    will return wrong results. It should be R2, R1, R0, P1, P2, P3, P4, P5.

    Parameters
    ----------
    mzi : array
        MZI signal. Must be normalized between zero and one. 
    idx_peaks : List[int]
        List of ORDERED indices of the peaks' position in the HCN spectrum.
    idx_R0_peak : int, optional
        Index of the R0 peak on the MZI range of indices.
    x_axis : str, optional
        Indicate if the x axis for the HCN peaks is increasing in wavelength 
        ("w") or frequency ("f"). Default is "w".

    Returns
    -------
    Tuple[List[float], List[float], List[float]]
        The first array has the FSRs calculated from each pair of consecutive 
        peaks; the second array has corresponding uncertainty for each FSR; 
        the third array has the corresponding absolute frequencies for each 
        FSR.
    """
    def _check_parameters() -> Tuple[bool, str]:
        ok = True
        err_msg = ""
        if len(idx_peaks) < 2:
            err_msg += "The 'idx_peaks' parameters must have at least two peaks.\n"
            ok = False
        if (x_axis != "w") and (x_axis != "f"):
            err_msg += "Invalid value for 'x_axis'. Allowed options are 'w' and 'f'.\n"
            ok = False
        return ok, err_msg

    ok, err_msg = _check_parameters()
    if not ok:
        raise ValueError(err_msg)

    # local variables:
    idx_peaks = np.copy(idx_peaks)

    if x_axis == "f":
        idx_peaks = np.flip(idx_peaks)

    idx_hcn_R0_peak = np.where(idx_peaks == idx_R0_peak)[0][0]
    idx_hcn_peaks = np.arange(len(idx_peaks)) - idx_hcn_R0_peak
    peaks_wavelengths = hcn.get_peak_wavelength(idx_hcn_peaks)
    fsrs, fsrs_uncertainties, freqs = calculate_mzi_dispersion(
        mzi, idx_peaks, peaks_wavelengths)

    return fsrs, fsrs_uncertainties, freqs

def from_MZI_to_detuning(data, MZI, FSR, distance, height=0.2, centralize=False):
    """This function constructs the frequency axis for a given dataset based 
    on a Mach-Zehnder Interferometer (MZI) of a given free-spectral range 
    (FSR).
    This function works by finding the peaks of the normalized MZI spectrum
    and linearly interpolating the points between the peaks considering that 
    the frequency distance between two consecutive peaks is equal to the FSR.

    Parameters
    ----------
    data : array_like or List[array_like]
        Data to have its number of points adjusted together with the detuning. 
        Should be the same size as 'MZI'. This array won't have its values 
        modified, but may be cropped on both ends to unsure 'data' will have 
        the same length as the returned 'detuning' array.
    MZI : array_like
        Mach–Zehnder interferometer signal while sweeping the laser. Should be 
        normalized between zero and one.
    FSR : float
        Frequency distance between two peaks of the MZI signal. Usually given 
        in Hz.
    distance : int
        Minimum number of points between two peaks. If two consecutive local 
        maximum points don't satisfy this criteria, the second point will be 
        discarded as a peak.
    height : float, optional
        To do. something like: minimum height for a peak to be considered a 
        peak.remember it's actually the complementary of the height.
    centralize : boolean, optional
        To do.

    Returns
    -------
    [detuning, new_data, new_MZI, idx_MZI_peaks] : List[array]
        Description of the returned arrays:
            - detuning: to do.
            - new_data: to do.
            - new_MZI: to do.
            - idx_MZI_peaks: to do.
        Comments: 
            - The returned arrays are slightly smaller than the inputed arrays
            since values on the edges may be discarded to force the arrays to 
            start and finish at MZI peaks.
    """
    idx_max_MZI = find_peaks(MZI, height=1-height, distance=distance)[0]
    idx_min_MZI = find_peaks(-MZI, height=-height, distance=distance)[0]
    idx_MZI_peaks = np.sort(np.concatenate((idx_max_MZI, idx_min_MZI)))
    num_MZI_peaks = len(idx_MZI_peaks)

    detuning = interp1d(idx_MZI_peaks, np.arange(0, 0.5*FSR*num_MZI_peaks, 0.5*FSR))(np.arange(idx_MZI_peaks[0], idx_MZI_peaks[-1]+1, 1))
    if centralize:
        detuning = detuning - np.max(detuning)/2
    new_data = data[idx_MZI_peaks[0]:idx_MZI_peaks[-1]+1]
    new_MZI = MZI[idx_MZI_peaks[0]:idx_MZI_peaks[-1]+1]
    idx_MZI_peaks = idx_MZI_peaks - idx_MZI_peaks[0]

    return [detuning, new_data, new_MZI, idx_MZI_peaks]