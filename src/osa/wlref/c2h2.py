"""Wavelength reference from 12C2H2 absorptium spectrum.
Source: https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication260-133e2.pdf

TO DO:
    1. Check again peak by peak if the values are correct.
    2. Create dict for uncertainties for each peak.
    3. Consider correction for temperature and pressure?
"""

import numpy as np
from typing import Tuple

__CHEM_FORMULA = "12C2H2"
__PRESSURE = 6.7
__PRESSURE_UNIT = "kPa"
__WAVELENGTH_UNIT = "m"

__P = {
    1  : 1525.7599e-9,
    2  : 1526.3140e-9,
    3  : 1526.87435e-9,
    4  : 1527.44114e-9,
    5  : 1528.01432e-9,
    6  : 1528.59390e-9,
    7  : 1529.1799e-9,
    8  : 1529.7723e-9,
    9  : 1530.3711e-9,
    10 : 1530.97627e-9,
    11 : 1531.5879e-9,
    12 : 1532.2060e-9,
    13 : 1532.83045e-9,
    14 : 1533.46136e-9,
    15 : 1534.0987e-9,
    16 : 1534.7425e-9,
    17 : 1535.3928e-9,
    18 : 1536.0495e-9,
    19 : 1536.7126e-9,
    20 : 1537.3822e-9,
    21 : 1538.0583e-9,
    22 : 1538.7409e-9,
    23 : 1539.42992e-9,
    24 : 1540.12544e-9,
    25 : 1540.82744e-9
}

__R = {
    1  : 1524.133609e-9,
    2  : 1523.6077e-9,
    3  : 1523.0855e-9,
    4  : 1522.5697e-9,
    5  : 1522.0603e-9,
    6  : 1521.5572e-9,
    7  : 1521.06040e-9,
    8  : 1520.5700e-9,
    9  : 1520.0860e-9,
    10 : 1519.6083e-9,
    11 : 1519.13686e-9,
    12 : 1518.6718e-9,
    13 : 1518.2131e-9,
    14 : 1517.7606e-9,
    15 : 1517.3145e-9,
    16 : 1516.8747e-9,
    17 : 1516.44130e-9,
    18 : 1516.0141e-9,
    19 : 1515.5932e-9,
    20 : 1515.1786e-9,
    21 : 1514.7703e-9,
    22 : 1514.3683e-9,
    23 : 1513.9726e-9,
    24 : 1513.5832e-9,
    25 : 1513.2e-9
}

def _get_peak_wavelength(peak_index: int):
    """Returns the wavelength (in meters) of HCN peaks.

    This is a private function that takes only a single integer as parameter.
    For the public function that may take a list of integers, see the 
    function 'get_peak_wavelength' below.

    Parameters
    ----------
    peak_index : int or array
        Index from -25 to 25 indexing the HCN peak. For positive values, the 
        the peaks from the P branch are returned. For zero and negative values 
        the peaks from the R branch are returned. For instance, if peak_index 
        = -2, the function returns the wavelength of the R2 peak; for 
        peak_index = 3, it returns the wavelength of the P3 peak.
    
    Returns
    -------
    float
        Wavelength (in meters) of the inquired HCN peak.
    """
    def _check_parameters() -> Tuple[bool, str]:
        ok = True
        err_msg = ""
        if abs(peak_index) > 25:
            err_msg += "The 'peak_index' parameter must be an integer in the [-25, 25] interval.\n"
            err_msg += f"\tThe value given was {peak_index}."

            ok = False
        return ok, err_msg

    ok, err_msg = _check_parameters()
    if not ok:
        raise ValueError(err_msg)

    wavelength = None
    if peak_index < 0:
        wavelength = __R[-peak_index]
    elif peak_index > 0: 
        wavelength = __P[peak_index]
    else:
        raise NotImplementedError()
    return wavelength

def get_peak_wavelength(peak_indices):
    """Returns the wavelength (in meters) of HCN peaks.

    Parameters
    ----------
    peak_indices : int or array
        Index from -25 to 25 indexing the HCN peak. For positive values, the 
        the peaks from the P branch are returned. For zero and negative values 
        the peaks from the R branch are returned. For instance, if peak_index 
        = -2, the function returns the wavelength of the R2 peak; for 
        peak_index = 3, it returns the wavelength of the P3 peak.
    
    Returns
    -------
    float or array
        Wavelength (in meters) of the inquired HCN peaks.
    """
    wavelengths = []
    return_scalar = False
    if not hasattr(peak_indices, "__len__"):
        peak_indices = [peak_indices]
        return_scalar = True
    for peak_idx in peak_indices:
        temp_wl = _get_peak_wavelength(peak_idx)
        wavelengths.append(temp_wl)
    return wavelengths[0] if return_scalar else wavelengths