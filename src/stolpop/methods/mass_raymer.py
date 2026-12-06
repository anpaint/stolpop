import numpy as np
import openmdao.api as om
import jax.numpy as jnp

"""Editing Mass Function with Raymer General Aviation Weights to See if Constrains the Span More"""

class MassProperties(om.JaxExplicitComponent):
    """
    Mass properties class
    """

    def initialize(self):
       
        self.options.declare("airplane_x_cg", default = 0.0, desc = "x CG of airplane_mass, same axes as xles [m]")
        self.options.declare("wing_x_offset", types=float, default=0.0, desc="x TRANSLATE of wing surface in the .avl file [m]")
        self.options.declare("tail_x_offset", types=float, default=0.0, desc="x TRANSLATE of tail surface in the .avl file [m]")

        
        self.options.declare("N_z" ,  types=float,  default=6.0, desc="Ultimate Load Factor [G's]")
        self.options.declare("m_fw", types=float, default=73.5, desc="Fuel Mass in Wings [kg]")
        self.options.declare("m_dg", types=float, default=600.0, desc="FLight Design Gross Mass[kg]")         
        self.options.declare("m_en", types=float, default=117.5, desc="Engine Mass [kg]") 

        self.options.declare("S_f" ,  types=float,  default=17.65, desc= "Fuselage Wetted Area [m**2]") # Estimated from Kitfox
        self.options.declare("D"   ,  types = float,  default = 1.21, desc = "Fuselage Structural Depth [m]" )
        self.options.declare("L"   ,  types = float,  default = 6.0, desc = "Fuselage Structural Length [m]")
        self.options.declare("t_c", types = float, default = 0.12, desc = "Thickness to Chord Ratio of Airfoil as Percent")

        self.options.declare("rho_cruise"   ,    types = float,  default = 1.13786, desc = "Density At Cruise" )



    def setup(self):

        # Flight Condition
        self.add_input("v_cruise", desc = "Cruise Speed", units = "m/s")

        # Wing Inputs
        self.add_input("xles"     ,  shape_by_conn = True, desc = "Baseline X LE Coords", units = "m")
        self.add_input("yles"     ,  shape_by_conn = True, desc = "Baseline Y LE Coords", units = "m")
        self.add_input("chords"   ,shape_by_conn = True, desc = "Chord Distribution",   units = "m")
        self.add_input("taper_ratio", desc = "Wing Taper Ratio")
        self.add_input("c_4_sweep",   desc = "Wing C/4 Sweep",      units="deg")
        self.add_input("span",        desc = "Wing Span",      units="m")


        # Tail Inputs
        self.add_input("tail_xles"       ,  shape_by_conn = True, desc = "Tail X LE Coords", units = "m")
        self.add_input("tail_yles"       ,  shape_by_conn = True, desc = "Tail Y LE Coords", units = "m")
        self.add_input("tail_chords"     ,shape_by_conn = True, desc = "Tail Chord Distribution", units = "m")
        self.add_input("tail_taper_ratio", val = 1.0, desc = "Tail Taper Ratio")
        self.add_input("tail_c_4_sweep"  ,   val = 0.0, desc = "Tail C/4 Sweep", units = "deg")

        # Cg Offset
        self.add_input("x_cg_offset", val=0.0, units="m", desc="CG offset for SM Constraint")


        self.add_output("x_cg"  ,desc = "xposition of cg in axis of xles coords", units = "m")
        self.add_output("weight",desc = "estimated weight of airplane", units = "N")
        self.add_output("area"  ,desc ="Planform Area", units = "m**2")
        self.add_output("tail_area", desc ="Tail Planform Area", units = "m**2")
        self.add_output("tail_mass", desc ="Tail Mass", units = "kg")
        self.add_output("tail_x_cg", desc ="Tail Cg Location", units = "m")
        self.add_output("wing_mass", desc ="Wing Mass", units = "kg")
        self.add_output("wing_x_cg", desc ="Wing Cg Location", units = "m")

    def get_self_statics(self): 
            return (
            self.options["wing_x_offset"],
            self.options["tail_x_offset"],
            self.options["airplane_x_cg"],
            self.options["N_z" ],
            self.options["m_fw"],
            self.options["m_dg"],
            self.options["m_en"],
            self.options["S_f" ],
            self.options["D"   ],
            self.options["L"   ],
            self.options["t_c" ],
            self.options["rho_cruise"   ],
            )

    def _surface_area(self, xles, yles, chords):
            """
            Mass, x CG and planform area of both halves of a symmetric surface,
            assuming uniform density and straight taper between sections
            """
            # Airfoil Properties
            k = 0.680883333333  # area of a NACA 4 digit airfoil
            t = 0.12            # Thickness
            f = 0.4             # approximate centroid, x/c
            # section area is t*c*k*c
    
            x1, c1 = xles[:-1], chords[:-1]
            dy = yles[1:] - yles[:-1]
            s = (chords[1:] - c1) / dy   # change in chord per span
            m = (xles[1:] - x1) / dy     # change in xles per span
            A = m + f*s                  # centroid x slope
            B = x1 + f*c1                # centroid x at inboard section
    
            # Integral of c(y)^2 over each segment
            vol = s**2 * dy**3/3 + s*c1*dy**2 + c1**2 * dy
            # Integral of (B + A*y) * c(y)^2 over each segment
            moment = (A*(s**2 * dy**4/4 + 2*s*c1*dy**3/3 + c1**2 * dy**2/2)
                      + B*vol)
    

            x_cg = jnp.sum(moment) / jnp.sum(vol)
            area = 2.0*jnp.sum(0.5*(chords[1:] + c1)*dy)
    
            return x_cg, area
    
    def compute_primal(self,v_cruise,xles, yles, chords,taper_ratio, c_4_sweep,span,tail_xles,tail_yles ,tail_chords, tail_taper_ratio, tail_c_4_sweep, x_cg_offset ):
        # Call Self Options
        o = self.options

        N_z  = o["N_z" ]
        m_fw = o["m_fw"]
        m_dg = o["m_dg"]
        m_en = o["m_en"]

        S_f  = o["S_f" ]
        D    = o["D"   ]
        L    = o["L"   ]

        t_c = o["t_c"]

        fus_x = o["airplane_x_cg"]

        rho_cruise = o["rho_cruise"]
        q = 0.5*v_cruise**2*rho_cruise
        g = 9.81

        # Approximating t/c as the average across the planform
        
        # Get tail Length
        wing_c4 = xles[0] + 0.25*chords[0] + o["wing_x_offset"]
        tail_c4 = tail_xles[0] + 0.25*tail_chords[0] + o["tail_x_offset"]
        L_t = tail_c4 - wing_c4          # [m]

        # First Surface Call

        wing_x, S_w = self._surface_area(xles, yles, chords)
        t_x, S_ht = self._surface_area(tail_xles, tail_yles, tail_chords)

        tail_span = 2.0 * (tail_yles[-1] - tail_yles[0])
        AR_ht = tail_span**2 / S_ht

        AR = span**2 /S_w

        # Update position with any offsets
        wing_x = wing_x + self.options["wing_x_offset"]
        t_x = t_x + self.options["tail_x_offset"]

        #-- Convert Everything to Imperial Units --#
        m_to_ft = 3.280839895
        kg_to_lb = 2.2046226218
        pa_to_psf = 0.020885434

        S_w  = S_w * (m_to_ft)**2
        S_ht = S_ht * (m_to_ft)**2
        S_f  = S_f * (m_to_ft)**2

        D = D * m_to_ft
        L_t = L_t* m_to_ft
        L   = L  * m_to_ft

        W_fw = m_fw *(kg_to_lb)
        W_dg = m_dg *(kg_to_lb)
        W_en = m_en *(kg_to_lb)

        q = q*pa_to_psf

        sweep = jnp.deg2rad(c_4_sweep)
        tail_sweep = jnp.deg2rad(tail_c_4_sweep)
        # NOTE: Increasing the S_w Exponent by a little (0.758 OG)
        W_wing   = 0.036 * S_w ** 0.758 * W_fw**0.0035 * (AR / (jnp.cos(sweep)**2)) **0.6 * q**0.006 * taper_ratio**0.04 * (100*t_c / jnp.cos(sweep))**-0.3 * (N_z * W_dg)**0.49
        # Horizontal tail (Raymer eq. 15.47): the thickness and aspect-ratio
        # terms use the TAIL sweep and the TAIL aspect ratio (NACA 0012: t/c = 0.12)
        t_c_hstab = 0.12
        W_hstab  = 0.016 * (N_z* W_dg)**0.414 * q**0.168 * S_ht**0.896 * (100*t_c_hstab / jnp.cos(tail_sweep))**-0.12 * (AR_ht / (jnp.cos(tail_sweep)**2))**0.043 * tail_taper_ratio **-0.02
        
        # W_fuse   = 0.052 * S_f**1.086 * (N_z*W_dg)**0.177 * L_t**-0.051 * (L/D)**-0.072 *q**0.241
        W_fuse = 280 * kg_to_lb
        W_engine = 2.575*W_en**0.922
        
        # Convert Back to Metric
        m_wing   = W_wing  * (kg_to_lb)**-1  
        m_hstab  = W_hstab * (kg_to_lb)**-1 
        m_fuse   = W_fuse  * (kg_to_lb)**-1 
        m_engine = W_engine* (kg_to_lb)**-1 
        
        m_total = m_wing + m_hstab + m_fuse + m_engine

        S_w  = S_w * (m_to_ft)**-2
        S_ht = S_ht * (m_to_ft)**-2
        S_f  = S_f * (m_to_ft)**-2

        # (The x offsets were already added to wing_x and t_x above)

        x_cg = jnp.atleast_1d(
            (m_wing*wing_x + m_hstab*t_x + (m_fuse + m_engine)*fus_x) / m_total
            ) + x_cg_offset       
        weight = jnp.atleast_1d(m_total*g)
        area = jnp.atleast_1d(S_w)
        tail_area = jnp.atleast_1d(S_ht)
        tail_mass = jnp.atleast_1d(m_hstab)
        tail_x_cg = jnp.atleast_1d(t_x)
        wing_mass = jnp.atleast_1d(m_wing)
        wing_x_cg = jnp.atleast_1d(wing_x)

        return x_cg, weight, area, tail_area, tail_mass, tail_x_cg, wing_mass, wing_x_cg
