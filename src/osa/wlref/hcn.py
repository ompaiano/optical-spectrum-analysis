"""Wavelength reference from HCN absorptium spectrum.
Source: https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication260-137.pdf
See also: https://www.wavelengthreferences.com/wp-content/uploads/Data-HCN.pdf

TO DO:
    1. Check again peak by peak if the values are correct.
    2. Create dict for uncertainties for each peak.
    3. Consider correction for temperature and pressure?
"""

import numpy as np
from typing import Tuple

__CHEM_FORMULA = "H13C14N"
__PRESSURE = 13.3
__PRESSURE_UNIT = "kPa"
__WAVELENGTH_UNIT = "m"

__P = {
    1  : 1543.1148e-9,
    2  : 1543.809e-9,
    3  : 1544.515e-9,
    4  : 1545.2314e-9,
    5  : 1545.9563e-9,
    6  : 1546.690e-9,
    7  : 1547.435e-9,
    8  : 1548.190e-9,
    9  : 1548.9554e-9,
    10 : 1549.7302e-9,
    11 : 1550.5149e-9,
    12 : 1551.311e-9,
    13 : 1552.116e-9,
    14 : 1552.931e-9,
    15 : 1553.756e-9,
    16 : 1554.5892e-9,
    17 : 1555.4346e-9,
    18 : 1556.292e-9,
    19 : 1557.157e-9,
    20 : 1558.033e-9,
    21 : 1558.919e-9,
    22 : 1559.814e-9,
    23 : 1560.7185e-9,
    24 : 1561.6344e-9,
    25 : 1562.563e-9
}

__R = {
    0  : 1541.753e-9,
    1  : 1541.087e-9,
    2  : 1540.431e-9,
    3  : 1539.786e-9,
    4  : 1539.149e-9,
    5  : 1538.5224e-9,
    6  : 1537.907e-9,
    7  : 1537.2997e-9,
    8  : 1536.7034e-9,
    9  : 1536.1170e-9,
    10 : 1535.5401e-9,
    11 : 1534.972e-9,
    12 : 1534.4159e-9,
    13 : 1533.867e-9,
    14 : 1533.329e-9,
    15 : 1532.8024e-9,
    16 : 1532.283e-9,
    17 : 1531.774e-9,
    18 : 1531.2764e-9,
    19 : 1530.786e-9,
    20 : 1530.306e-9,
    21 : 1529.8376e-9,
    22 : 1529.376e-9,
    23 : 1528.9271e-9,
    24 : 1528.4862e-9,
    25 : 1528.054e-9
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
    if peak_index <= 0:
        wavelength = __R[-peak_index]
    else: # peak_index > 0
        wavelength = __P[peak_index]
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