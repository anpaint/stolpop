import numpy as np


def clarky_clmax(chord, mu, v, rho, cfc=None, flap_detent=None):

    re = rho*v*chord/mu
    
    if flap_detent == 0.0: # Clean
        clmax = 1.317820e+00 + (8.962143e-08)*re + (2.107143e-14)*re**2
    else: # Flapped

        b_Intercept                  = 1.284192e+00
        b_re_2                 = 3.150716e-14
        b_cfc_2                = -2.377333e+00
        b_flap_deflection_2        = -1.424000e-04
        b_re                       = 9.128442e-08
        b_cfc                        = 1.080287e+00
        b_re_cfc                     = -3.049143e-07
        b_flap_deflection            = 1.048343e-02
        b_re_flap_deflection         = 1.036571e-09
        b_cfc_flap_deflection        = 1.884867e-02

        clmax = (
                 b_re_2*re**2 + 
                 b_cfc_2*(cfc**2) + 
                 b_flap_deflection_2*(flap_detent**2) + 
                 b_re_cfc*re*cfc + 
                 b_re_flap_deflection*re*flap_detent + 
                 b_cfc_flap_deflection*cfc*flap_detent + 
                 b_re*re + b_flap_deflection*flap_detent + 
                 b_cfc*cfc +
                 b_Intercept
                 )
        
    return clmax

print(clarky_clmax(chord=0.3, mu=1.78e-5, v=12, rho=1.15, cfc=0.25, flap_detent=25))