from typing import Optional, Literal
from copy import deepcopy
from constants import TOPO_CONST_PROPS, IDX_AIR, DB
from utils import calc_infiltration

class PARAMS:
    def __init__(
        self,
        pres_src: float = 50.0,
        temp_src: float = 700.0,
        comp1t: float = 0.005,
        rain_unit: float = 3.53, # 3.53 for first approximation
        xco2_air: float = 3.8e-4, # TODO: move to constant
        temp_rain: float = TOPO_CONST_PROPS[IDX_AIR]["TEMPC"],
        perm_vent: float = 10.0,
        inj_rate: float = 2000.0,
        cap_scale: Optional[float] = None,
        vk: bool = False,
        disperse_magmasrc: bool = False,
        permf_cap: Optional[float] = None,
        db: Optional[DB]=None,
        pfail: Optional[float] = None,
    ) -> None:
        """Parameters

        Args:
            pres_src (float): Pressure of magmatic source (MPa).
            temp_src (float): Temperature of magmatic source (℃).
            comp1t (float): CO2 mole fraction of magmatic source.
            rain_unit (float): Amount of rain sources (mm/day).
            xco2_air (float): CO2 mole fraction of rain.
            temp_rain (float): Temperature of rain sources (℃).
            perm_vent (float): Factor multiplied by the permeability of the host rock.
            inj_rate (float): Injection rate (t/day)
            permf_cap (float)
        """
        if db is not None:
            assert db in ("db","duct","brit","idb","ibrit"), db

        # Source properties
        self.PRES_SRC = pres_src
        self.SRC_TEMP = temp_src
        self.SRC_COMP1T = comp1t

        # Rain properties
        if rain_unit is None:
            rain_unit = calc_infiltration()
        self.RAIN_AMOUNT = rain_unit  # mm/day
        self.XCO2_AIR = xco2_air
        self.TEMP_RAIN = temp_rain

        # Vent properties
        self.VENT_SCALE = perm_vent
        self.TOPO_PROPS = deepcopy(TOPO_CONST_PROPS)
        self.INJ_RATE = inj_rate

        # cap properties
        self.CAP_SCALE: Optional[float] = cap_scale

        self.VK: bool = vk
        self.disperse_magmasrc: bool = disperse_magmasrc
        self.permf_cap: Optional[float] = permf_cap
        self.db: Optional[DB]=db
        self.pfail: Optional[float] = pfail
        
    # TODO: TOPO_PROPS
    def __eq__(self, other):
        return (
            isinstance(other, PARAMS)
            and self.PRES_SRC == other.PRES_SRC
            and self.SRC_TEMP == other.SRC_TEMP
            and self.SRC_COMP1T == other.SRC_COMP1T
            and self.RAIN_AMOUNT == other.RAIN_AMOUNT
            and self.XCO2_AIR == other.XCO2_AIR
            and self.TEMP_RAIN == other.TEMP_RAIN
            and self.VENT_SCALE == other.VENT_SCALE
            and self.INJ_RATE == other.INJ_RATE
            and self.CAP_SCALE == other.CAP_SCALE
            and self.VK == other.VK
            and self.disperse_magmasrc == other.disperse_magmasrc
            and self.permf_cap == other.permf_cap
            and self.db == other.db
            and self.pfail == other.pfail
        )

    # TODO: TOPO_PROPS
    def __hash__(self):
        return hash((
            self.PRES_SRC,
            self.SRC_TEMP,
            self.SRC_COMP1T,
            self.RAIN_AMOUNT,
            self.XCO2_AIR,
            self.TEMP_RAIN,
            self.VENT_SCALE,
            self.INJ_RATE,
            self.CAP_SCALE,
            self.VK,
            self.disperse_magmasrc,
            self.permf_cap,
            self.db,
            self.pfail
                        ))

class PARAMS_VTK:
    VLIM = {
        "PHST": (0.0, 1.0),
        "PRES (MPA)": (0.0, 10.0),
        "TEMPC (C)": (0.0, 500.0),
        "SAT#GAS": (0.0, 1.0),
        "SAT#LIQ": (0.0, 1.0),
        "COMP1T": (0.0, 1.0),
        "COMP2T": (0.0, 1.0),
    }
    XLIM = (2426.45, 6426.45)
    YLIM = (-6426.45, -2054.94)
    ZLIM = (-1200.0, 0.0)

TUNING_PARAMS = {(200.0, 0.0, 100.0, 10.0): 4.0 / (24.0 * 60.0 * 60),
                (200.0, 0.0, 100.0, 100.0): 4.0 / (24.0 * 60.0 * 60),
                (200.0, 0.0, 100.0, 1000.0): 4.0 / (24.0 * 60.0 * 60),
                (200.0, 0.0, 100.0, 10000.0): 4.0 / (24.0 * 60.0 * 60),
                (200.0, 0.0, 1000.0, 10.0): 4.0 / (24.0 * 60.0 * 60),
                (200.0, 0.0, 1000.0, 100.0): 4.0 / (24.0 * 60.0 * 60),
                (200.0, 0.0, 1000.0, 1000.0): 4.0 / (24.0 * 60.0 * 60),
                (200.0, 0.0, 1000.0, 10000.0): 4.0 / (24.0 * 60.0 * 60),
                (200.0, 0.0, 10000.0, 10.0): 4.0 / (24.0 * 60.0 * 60),
                (200.0, 0.0, 10000.0, 100.0): 4.0 / (24.0 * 60.0 * 60),
                (200.0, 0.0, 10000.0, 1000.0): 4.0 / (24.0 * 60.0 * 60),
                (200.0, 0.0, 10000.0, 10000.0): 4.0 / (24.0 * 60.0 * 60),
          }
