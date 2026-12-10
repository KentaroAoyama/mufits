from typing import List, Tuple, Dict, Optional, Literal, BinaryIO
import struct
from pathlib import Path
from os import PathLike, makedirs
from math import log10, log, isnan
from copy import deepcopy

import numpy as np
# from scipy.integrate import quad
import pickle
from matplotlib import pyplot as plt
from pyproj import Transformer
from shapely import Polygon, Point

from constants import (
    DXYZ,
    P_GROUND,
    P_GRAD_AIR,
    Kh,
    DXYZ,
    RAIN_AMOUNT,
    EVAP_AMOUNT,
    RIVERS,
    MIA,
    MIB,
    ORIGIN,
    IDX_VENT,
    IDX_CAP,
    IDX_CAPVENT,
    CRS_WGS84,
    CRS_RECT,
    DB
)

ENCODING = "windows-1251"

def calc_ijk(m: int, nx: int, ny: int) -> Tuple[int]:
    """Convert global index m to indecies in X-, Y-, and Z-direction (i, j, k)

    Args:
        m (int): Global index which indicates block id in 3d space.
        nx (int): Total grid number in X-axis
        ny (int): Total grid number in Y-axis

    Returns:
        Tuple[int]: Indecies in X-, Y-, and Z-direction (i, j, k)
    """
    q, i = divmod(m, nx)
    k, j = divmod(q, ny)
    return i, j, k


def calc_m(i: int, j: int, k: int, nx: int, ny: int) -> int:
    """Calculate global index m from indeciex in X-, Y-, and Z-direction (i, j, k)

    Args:
        i (int): Index in X-direction
        j (int): Index in Y-direction
        k (int): Index in Z-direction
        nx (int): Total grid number in X-axis
        ny (int): Total grid number in Y-axis

    Returns:
        int: Global index which indicates block id in 3d space.
    """
    return nx * ny * k + nx * j + i


def stack_from_0(_ls: List[float], centroid=True) -> List[float]:
    """Generate a list containing the center coordinates of the grid from
    the list containing the grid spacing. The element with index 0 is the origin.

    Args:
        _ls (List[float]): 1d list containing the grid spacing
        centroid (Optional[bool]): Returns centroid of coordinate if True
    Returns:
        List[float]: 1d list containing the center coordinates of the grid
    """
    c_ls = []
    for i, _d in enumerate(_ls):
        if len(c_ls) == 0:
            if centroid:
                c_ls.append(abs(_d) * 0.5)
            else:
                c_ls.append(0.0)
            continue
        if centroid:
            c_ls.append(c_ls[-1] + _ls[i - 1] * 0.5 + abs(_d) * 0.5)
        else:
            c_ls.append(sum(_ls[:i]))
    return c_ls


def stack_from_center(_ls: List[float], centroid=True) -> List[float]:
    """Generate a list containing the center coordinates of the grid from
    the list containing the grid spacing. The element whose index is in 
    the center is assumed to be the origin.

    Args:
        _ls (List[float]): 1d list containing the grid spacing
        centroid (Optional[bool]): Returns centroid of coordinate if True

    Returns:
        List[float]: 1d list containing the center coordinates of the grid
    """
    n = len(_ls)
    if divmod(n, 2)[1] == 0:
        sum_left = -sum(_ls[: int(n * 0.5)])
    else:
        _lhalf = int(n * 0.5) + 1
        sum_left = -sum(_ls[:_lhalf]) + 0.5 * _ls[_lhalf]
    c_ls: List = []
    for _d in _ls:
        if centroid:
            sum_left += _d * 0.5
            c_ls.append(sum_left)
            sum_left += _d * 0.5
        else:
            c_ls.append(sum_left)
            sum_left += _d
    return c_ls


def calc_k_z(z: float) -> float:
    """Permeability with depth dependence

    Reference:
        Manning and Ingebritsen (1999) https://doi.org/10.1029/1998RG900002

    Args:
        z (float): Depth from earth surface (m)

    Returns:
        float: Permeability (mD)
    """
    return 10.0 ** (MIA + MIB * log10(z / 1000.0)) / 9.869233 * 1.0e16


def _kh_i(z: float, A: float, B: float) -> float:
    return 0.5 * A * B * z**2


# def calc_kh(z0: float, z1: float) -> float:
#     """Calculate combined permeability in horizontal axis assuming the
#     depth dependence of permeability reported in Manning and Ingebritsen (1999)

#     Args:
#         z0 (float): Elevation of lower limit of the layer (m)
#         z1 (float): Elevation of upper limit of the layer (m)

#     Returns:
#         float: Combined permeability (m^2)
#     """
#     assert z1 > z0
#     # A = 10.0**MIA
#     # B = 10.0**MIB
#     # return (_kh_i(z1, A, B) - _kh_i(z0, A, B)) / (z1 - z0) / 9.869233 * 1.0e16
#     return quad(calc_k_z, z0, z1)[0] / (z1 - z0)


def _kz_inv(z: float) -> float:
    assert z > 0.0
    return 1.0 / calc_k_z(z)


def _kv_i(z: float, A: float, B: float) -> float:
    return log(z) / A * B


# def calc_kv(z0: float, z1: float) -> float:
#     """Calculate combined permeability in vertical axis assuming the
#     depth dependence of permeability reported in Manning and Ingebritsen (1999)

#     Args:
#         z0 (float): Elevation of lower limit of the layer (m)
#         z1 (float): Elevation of upper limit of the layer (m)

#     Returns:
#         float: Combined permeability (m^2)
#     """
#     assert z1 > z0
#     # A = 10.0**MIA
#     # B = 10.0**MIB
#     # bottom = (_kv_i(z1, A, B) - _kv_i(z0, A, B)) / (z1 - z0)
#     # return 1.0 / bottom /  9.869233 * 1.0e16
#     return (z1 - z0) / quad(_kz_inv, z0, z1)[0]


def condition_to_dir(
    base_dir: PathLike,
    tempe_src: float,
    comp1t: float,
    inj_rate: float,
    perm: float,
    cap_scale: float = None,
    from_latest: bool = False,
    vk: bool = False,
    disperse_magmasrc: bool = False,
    permf_cap: Optional[float] = None,
    db: Optional[DB]=None,
    pfail: Optional[float]=None
) -> PathLike:
    """Convert simulation condition to directory name

    Args:
        base_dir (PathLike): Parent directory of each condition 
            (.../{base_dir}/{condition})
        tempe_src (float): Source temperature (℃)
        comp1t (float): Molar fraction of CO2 in source
        inj_rate (float): Injected fluid rate from bottom (t/day)
        perm (float): Permeability ratio: conduit / host rock
        cap_scale (float): Permeability ratio: (cap rock top) / (default cap rock: 10^-17)
            If None, cap rock is not set.
        from_latest (bool): Controls whether to compute from latest 
            SUM file or not (True: compute from latest SUM file)
        vk (bool): Controls wheter to set high permeability only on 
            Z-axis or not (True: high permeability will only be set on Z-axis).
        disperse_magmasrc (bool): Controls wheter to inject magmatic
            fluid from multiple bottom blocks (True: inject from multiple blocks)

    Returns:
        PathLike: Directory path containing single simulation condition
    """
    base_dir = Path(base_dir)
    name = f"{tempe_src}_{comp1t}_{inj_rate}_{perm}"
    if cap_scale is not None:
        name += f"_{cap_scale}"
    if vk:
        name += "_v"
    if disperse_magmasrc:
        name += "_d"
    if permf_cap is not None:
        name += f"_dyn{permf_cap}"
    if db is not None:
        name += f"_{db}"
    if pfail is not None:
        name += f"_pf{pfail}"
    sim_dir = base_dir.joinpath(name)
    if not from_latest:
        return sim_dir
    for i in range(1, 1000):
        sim_dir_tmp = sim_dir.joinpath(f"ITER_{i}")
        if not sim_dir_tmp.exists():
            break
    return sim_dir_tmp


def unrest_dir(sim_dir: PathLike) -> Path:
    """Generate directory containing unrest results

    Args:
        sim_dir (PathLike): Directory containing steady state results

    Returns:
        Path: Directory containing unrest results
    """
    unrest_dir = Path(sim_dir).joinpath("unrest")
    makedirs(unrest_dir, exist_ok=True)
    return unrest_dir


def dir_to_condition(cond_dir: PathLike) -> Dict[str, float]:
    """Convert directory name to simulation condition
    (assumed directory name was generated by condition_to_dir)

    Args:
        cond_dir (PathLike): Directory containing simulation results

    Returns:
        Dict[str, float]: Dictionary whose keys are condition name and 
            values are parameter values.
    """
    conds_str = str(Path(cond_dir).name).split("_")
    _dct: Dict = {}
    _dct.setdefault("temp", conds_str[0])
    _dct.setdefault("comp1t", conds_str[1])
    _dct.setdefault("inj_rate", conds_str[2])
    _dct.setdefault("perm", conds_str[3])
    # cap scale
    _dct.setdefault("cap_scale", None)
    if len(conds_str) > 4:
        if isinstance(conds_str[4], float):
            _dct["cap_scale"] = conds_str[4]
    for s in conds_str:
        if "dyn" in s:
            s = s.replace("dyn", "")
            _dct.setdefault("permf_cap", float(s))
        if s=="d":
             _dct.setdefault("d", True)
        if s=="v":
            _dct.setdefault("vk", True)
        if s == "duct":
            _dct.setdefault("db", "duct")
        if s == "brit":
            _dct.setdefault("db", "brit")
        if s == "db":
            _dct.setdefault("db", "db")
        if s == "ibrit":
            _dct.setdefault("db", "ibrit")
        if s == "idb":
            _dct.setdefault("db", "idb")
        if "pf" in s:
            s = s.replace("pf", "")
            _dct.setdefault("pfail", float(s))
    _dct.setdefault("permf_cap", None)
    _dct.setdefault("vk", False)
    _dct.setdefault("d", False)
    _dct.setdefault("db", None)
    _dct.setdefault("pfail", None)
    return _dct

def load_sum(fpth: PathLike, only_time=False) -> Tuple[Dict, Dict, float]:
    fpth = Path(fpth)
    with open(fpth, "rb") as f:
        cellid_props: Dict = {}
        srcid_props: Dict = {}  # not load for now
        time: float = None
        while f.readable():
            # get the name
            b = f.read(8)
            name = b.decode(encoding=ENCODING)
            if name in "BINARY":
                f.read(8)
                continue
            if name in "HMDSPEC":
                f.read(8)
                continue
            # Record TIME
            if name == "TIME    ":
                _ = f.read(8)  # 16 (int)
                # time value
                b = f.read(8)
                time = struct.unpack("d", b)[0]
                if only_time:
                    return time
                b = f.read(8)
                continue
            # Block CELLDATA
            # contains "ARRAYS" and "DATA"
            if name == "CELLDATA":
                # ARRAYS
                no, props_ls = read_Array(f)
                # DATA
                b = f.read(8)
                # Record length
                b = f.read(8)
                read_DATA(f, no, props_ls, cellid_props)
                break
            # Block SRCDATA
            # contains "ARRAYS" and "DATA"
            if "SRCDATA" in name:
                # ARRAYS
                no, props_ls = read_Array(f)
                # DATA
                b = f.read(8)
                # Record length
                b = f.read(8)
                read_DATA(f, no, props_ls, srcid_props)
                break
            if "ENDFILE" in name:
                break
    return cellid_props, srcid_props, time


def load_snap(sumpth: PathLike, prop_names: List[str]) -> List[Tuple[float, List[float]]]:
    sumpth = Path(sumpth)
    cache_dir_base = sumpth.parent.joinpath("cache")
    exist = True
    cache_file_ls: List[Path] = []
    for prop_name in prop_names:
        cache_file = cache_dir_base.joinpath(prop_name).joinpath(sumpth.stem)
        exist *= cache_file.exists()
        cache_file_ls.append(cache_file)
    props: List[Tuple[float, List[float]]] = []
    if exist:
        for cache_file in cache_file_ls:
            props.append(load_cache(cache_file))
    else:
        cellid_props, _, time = load_sum(sumpth)
        for prop_name, cache_file in zip(prop_names, cache_file_ls):
            v_ls = get_v_ls(cellid_props, prop_name)
            prop = (time, v_ls)
            dump_cache(prop, cache_file)
            props.append(prop)
    return props

def dump_cache(prop: Tuple[float, List[float]], cache_pth: PathLike, update=False) -> None:
    cache_pth = Path(cache_pth)
    if cache_pth.exists() and not update:
        return
    makedirs(cache_pth.parent, exist_ok=True)
    with open(cache_pth, "wb") as pkf:
        pickle.dump(prop, pkf, pickle.HIGHEST_PROTOCOL)

def load_cache(cache_file: PathLike) -> Tuple[float, List[float]]:
    with open(cache_file, "rb") as pkf:
        data: Tuple[float, List[float]] = pickle.load(pkf)
    return data

def get_v_ls(props: Dict, prop_name: str) -> List[float]:
    v_ls: List[float] = list(range(len(props)))
    for i, (_, prop) in enumerate(props.items()):
        v = prop[prop_name]
        assert isinstance(v, float)
        if isnan(v):
            v = 0.0
        v_ls[i] = v
    return v_ls

def read_Array(f: BinaryIO) -> Tuple[float, List]:
    props_ls: List = []
    b = f.read(8)
    b = f.read(8)
    # Record length
    b = f.read(8)
    # Number of properties
    b = f.read(4)
    np: int = struct.unpack("i", b)[0]
    # Number of objects
    b = f.read(4)
    no: int = struct.unpack("i", b)[0]
    # Property description
    for _ in range(np):
        # Tag
        b = f.read(8)
        mnemonic: str = b.decode(encoding=ENCODING)
        b = f.read(8)
        dimension: str = b.decode(encoding=ENCODING)
        b = f.read(8)
        tag_ls = []
        while "ENDITEM" not in b.decode(encoding=ENCODING):
            tag_ls.append(b.decode(encoding=ENCODING))
            b = f.read(8)  # ENDITEM
        props_ls.append((mnemonic, dimension, tag_ls))
    return no, props_ls


def read_DATA(f: BinaryIO, no: int, props_ls: List, cellid_props: Dict) -> Dict:
    for _ in range(no):
        cellid: int = None
        for prop in props_ls:
            prop_name, _, tag_ls = prop
            v = None
            flag_int1, flag_int2, flag_int4, flag_char8 = False, False, False, False
            for _s in tag_ls:
                if "INT1" in _s:
                    flag_int1 = True
                    continue
                if "INT2" in _s:
                    flag_int2 = True
                    continue
                if "INT4" in _s:
                    flag_int4 = True
                    continue
                if "CHAR8" in _s:
                    flag_char8 = True
            if flag_int1:
                b = f.read(1)
                v = struct.unpack("b", b)[0]
            elif flag_int2:
                b = f.read(2)
                v = struct.unpack("h", b)[0]
            elif flag_int4:
                b = f.read(4)
                v = struct.unpack("i", b)[0]
            elif flag_char8:
                b = f.read(8)
                v = b.decode(encoding=ENCODING)
            else:
                b = f.read(8)
                v = struct.unpack("d", b)[0]
            if "CELLID" in prop_name:
                # set id
                cellid = v
            elif "SRCNAME" in prop_name:
                # set id
                cellid = v
            else:
                # Set cellid_props
                _props: Dict = cellid_props.setdefault(cellid, {})
                prop_name = prop_name.replace(" ", "")
                _props.setdefault(prop_name, v)
    # ENDDATA
    b = f.read(8)
    b = f.read(8)  # 0
    return cellid_props

def get_fpth_in_singledir(dirpth: PathLike,
                          ignore_first: bool=False) -> List[Path]:
    dirpth = Path(dirpth)
    fpth_ls = []
    for i in range(10000):
        if ignore_first and i == 0:
            continue
        fn = str(i).zfill(4)
        fpth = dirpth.joinpath(f"tmp.{fn}.SUM")
        if fpth.exists():
            fpth_ls.append(fpth)
        else:
            break
    return fpth_ls

def get_fpth_in_timeseries(simdir: PathLike,
                           ignore_first: bool = False) -> List[Path]:

    simdir = Path(simdir)
    fpth_ls: List = get_fpth_in_singledir(simdir, ignore_first=ignore_first)

    for i in range(1, 10000):
        _dirpth = simdir.joinpath(f"ITER_{i}")
        if _dirpth.exists():
            fpth_ls.extend(get_fpth_in_singledir(_dirpth,
                                                 ignore_first=ignore_first))
        else:
            break
    
    return fpth_ls

def get_sumpth_time(sumpth: PathLike) -> float:
    # return time in days
    sumpth = Path(sumpth)
    iterated = False
    itern = 0
    if "ITER" in sumpth.parent.name:
        itern = int(sumpth.parent.name.split("_")[1])
        iterated = True
    condition_dir = sumpth.parent
    if iterated:
        condition_dir = condition_dir.parent
    dirpth_ls: List[Path] = [condition_dir]
    for i in range(itern):
        dirpth_ls.append(condition_dir.joinpath(f"ITER_{i+1}"))
    time = 0.0
    for dirpth in dirpth_ls:
        fpth_ls = get_fpth_in_singledir(dirpth)
        time += load_sum(fpth_ls[-1], only_time=True)
    return time

def calc_press_air(elv: float) -> float:
    """Calculate air pressure in MPa

    Args:
        elv (float): Elevation (m)

    Returns:
        float: Air pressure (MPa)
    """
    return P_GROUND - P_GRAD_AIR * elv


def calc_xco2_rain(ptol: float, xco2_air: float) -> float:
    """Calculate mole fraction of CO2 dissolved in rain by Henry's law

    Args:
        ptol (float): Total pressure in Pa (at 0m a.s.l, about 1e5 Pa)
        xco2_air (float): Mole fraction of CO2 in the air

    Returns:
        float: Mole fraction of CO2 dissolved in rain
    """
    pco2 = ptol * xco2_air
    return pco2 / Kh


def calc_infiltration(
    rain_amount: float = None, evap_amount: float = None, rivers: Dict = None
) -> float:
    """Calculate infiltration (precipitation) rate

    Args:
        rain_amount (float, optional): Total rain fall (m/year). Defaults to None.
        evap_amount (float, optional): Total evaporation (m/year). Defaults to None.
        rivers (Dict, optional): River properties. Defaults to None.

    Returns:
        float: Infiltration rate (m/days)
    """
    if rain_amount is None:
        rain_amount = deepcopy(RAIN_AMOUNT)
    if evap_amount is None:
        evap_amount = EVAP_AMOUNT
    if rivers is None:
        rivers = deepcopy(RIVERS)
    # return rain_amount * 0.0 / 365.25 #! set 0
    days = 365.25
    area = sum(DXYZ[0]) * sum(DXYZ[1])
    rain_total = area * rain_amount / days
    evap_total = area * evap_amount / days

    with open("./analyse_river/river_inout_areas.pkl", "rb") as pkf:
        rivers_inout: Dict = pickle.load(pkf)

    rivers_total: float = 0.0
    for river_name, (rarea, h) in rivers.items():
        if river_name in rivers_inout:
            inout = rivers_inout[river_name]
            in_area, out_area = inout[0], inout[1]
            rivers_total += h * in_area
            # print(river_name, (rarea - (in_area + out_area)) / rarea)
    rivers_total /= days
    return (rain_total - evap_total - rivers_total) / area

def generate_simple_vent(
    topo_ls: List, xc_m: List, yc_m: List, elvc_m: List, vent_bounds: Dict
) -> List:
    topo_arr: np.ndarray = np.array(topo_ls)
    xc_m: np.ndarray = np.array(xc_m)
    yc_m: np.ndarray = np.array(yc_m)
    elvc_m: np.ndarray = np.array(elvc_m)
    zc_ls = stack_from_0(DXYZ[2])
    zc_arr = ORIGIN[2] - np.array(zc_ls)
    for elvc, bounds in vent_bounds.items():
        dz = DXYZ[2][np.argmin(np.square(zc_arr - elvc))]
        filt = (
            ((elvc - dz * 0.5) < elvc_m)
            & (elvc_m < (elvc + dz * 0.5))
            & (bounds[0] - 25.0 < xc_m)
            & (xc_m < bounds[1] + 25.0)
            & (bounds[2] - 25.0 < yc_m)
            & (yc_m < bounds[3] + 25.0)
        )
        topo_arr = np.where(filt, IDX_VENT, topo_arr)
    return topo_arr.tolist()


def generate_simple_cap(
    topo_ls: List,
    xc_m: List,
    yc_m: List,
    elv_cap: float,
    cap_bounds: Polygon,
) -> List:
    zc_ls = stack_from_0(DXYZ[2])
    zc_arr = ORIGIN[2] - np.array(zc_ls)
    k = np.argmin(np.square(zc_arr - elv_cap))
    transformer_wgs = Transformer.from_crs(CRS_WGS84, CRS_RECT, always_xy=True)
    x0, y0 = transformer_wgs.transform(ORIGIN[1], ORIGIN[0])
    nx, ny = len(DXYZ[0]), len(DXYZ[1])
    for i in range(nx):
        for j in range(ny):
            m = calc_m(i, j, k, nx, ny)
            xtmp = xc_m[m] + x0
            ytmp = yc_m[m] + y0
            if cap_bounds.contains(Point(xtmp, ytmp)):
                topo_ls[m] = IDX_CAP
                if topo_ls[calc_m(i, j, k - 1, nx, ny)] == IDX_VENT and k > 0:
                    topo_ls[m] = IDX_CAPVENT
    return topo_ls

def plt_topo(
    topo_ls: List, latc_ls: List, lngc_ls: List, nxyz: Tuple[int], savedir: PathLike
):
    """Plot topology (elevation map) for debugging.

    Args:
        topo_ls (List): 1d list whose index is global index (m) and
            value is rock type index (i.e., topology index in constants.py)
        latc_ls (List): 2d list containing lalitute of grid center 
        lngc_ls (List): 2d list containing longitude of grid center 
        nxyz (Tuple[int]): Tuple containing total grid numbers for each axis 
        savedir (PathLike): Save directory
    """
    nx, ny, nz = nxyz
    topo_3d = np.zeros(shape=(nz, ny, nx)).tolist()
    for m, idx in enumerate(topo_ls):
        i, j, k = calc_ijk(m, nx, ny)
        topo_3d[k][j][i] = idx
    basedir = Path(savedir)
    if not basedir.exists():
        makedirs(basedir)
    for k, val in enumerate(topo_3d):
        fpth = basedir.joinpath(str(k))
        fig, ax = plt.subplots()
        mappable = ax.pcolormesh(lngc_ls, latc_ls, np.array(val), cmap="jet")
        fig.colorbar(mappable=mappable)
        fig.savefig(fpth, dpi=200)
        plt.clf()
        plt.close()


def plt_any_val(
    val_ls: List,
    x_ls: List,
    y_ls: List,
    nxyz: Tuple[int],
    savedir: PathLike,
    label_name: str,
    ax="Y",
    _min: float = None,
    _max: float = None,
) -> None:
    nx, ny, nz = nxyz
    ax = ax.lower()
    dirpth = Path(savedir)
    val_3d = np.zeros(shape=(nz, ny, nx))
    for m, idx in enumerate(val_ls):
        i, j, k = calc_ijk(m, nx, ny)
        val_3d[k][j][i] = idx
    # transpose
    if ax == "x":
        val_3d = np.transpose(val_3d, (2, 0, 1))
    if ax == "y":
        val_3d = np.transpose(val_3d, (1, 0, 2))
        # val_3d = np.flip(val_3d, axis=1)

    grid_x, grid_y = np.meshgrid(
        np.array(x_ls),
        np.array(y_ls),
    )
    makedirs(dirpth, exist_ok=True)
    for i, val2d in enumerate(val_3d):
        fpth = dirpth.joinpath(f"{i}.png")
        fig, ax = plt.subplots()
        mappable = ax.pcolormesh(grid_x, grid_y, val2d, vmin=_min, vmax=_max)
        pp = fig.colorbar(
            mappable,
            ax=ax,
            orientation="vertical",
        )
        pp.set_label(label_name)
        ax.set_aspect("equal")
        fig.savefig(fpth, dpi=200, bbox_inches="tight")
        plt.clf()
        plt.close()


def plt_airbounds(
    topo_ls: List,
    m_airbounds,
    latc_ls: List,
    lngc_ls: List,
    nxyz: Tuple[int],
    savedir: PathLike,
):
    nx, ny, nz = nxyz
    topo_3d = np.zeros(shape=(nz, ny, nx)).tolist()
    for m, idx in enumerate(topo_ls):
        i, j, k = calc_ijk(m, nx, ny)
        topo_3d[k][j][i] = idx

    for m in m_airbounds:
        i, j, k = calc_ijk(m, nx, ny)
        topo_3d[k][j][i] = 100

    basedir = Path(savedir)
    if not basedir.exists():
        makedirs(basedir)
    for k, val in enumerate(topo_3d):
        fpth = basedir.joinpath(str(k))
        fig, ax = plt.subplots()
        mappable = ax.pcolormesh(lngc_ls, latc_ls, np.array(val), cmap="jet")
        fig.colorbar(mappable=mappable)
        fig.savefig(fpth, dpi=200)
        plt.clf()
        plt.close()


# def vtu_to_numpy(vtu_file_path):
#     reader = vtk.vtkXMLUnstructuredGridReader()
#     reader.SetFileName(vtu_file_path)
#     reader.Update()

#     cell2point = vtk.vtkCellDataToPointData()
#     cell2point.SetInputData(reader.GetOutput())
#     cell2point.Update()

#     data = cell2point.GetOutput()
#     points = data.GetPoints()
#     num_points = points.GetNumberOfPoints()
#     num_arrays = data.GetPointData().GetNumberOfArrays()

#     coordinates = np.array([points.GetPoint(i) for i in range(num_points)])

#     arrays = {}
#     for i in range(num_arrays):
#         array = data.GetPointData().GetArray(i)
#         array_name = array.GetName()
#         array_data = np.array([array.GetTuple(i) for i in range(num_points)])
#         arrays[array_name] = array_data
#     return coordinates, arrays


def plt_result(values, coordinates, vmin, vmax, xlim, ylim, zlim, outdir):
    x0 = 0.0
    x_ls = []
    for dx in DXYZ[0]:
        x_ls.append(x0)
        x0 += dx
    y0 = 0.0
    y_ls = []
    for dy in DXYZ[1]:
        y_ls.append(y0)
        y0 -= dy
    z0 = 0.0
    z_ls = []
    for dz in DXYZ[2]:
        z_ls.append(z0)
        z0 -= dz

    pth_outdir = Path(outdir)
    makedirs(pth_outdir, exist_ok=True)

    xc, yc, zc = coordinates.T

    # plot z
    zdir = pth_outdir.joinpath("z")
    makedirs(zdir, exist_ok=True)
    xx, yy = np.meshgrid(np.array(x_ls), np.array(y_ls))
    for z in z_ls:
        # generate value
        vv = np.zeros(shape=(len(y_ls), len(x_ls)))
        for i, x in enumerate(x_ls):
            for j, y in enumerate(y_ls):
                vv[j][i] = values[
                    np.argmin(np.square(xc - x) + np.square(yc - y) + np.square(zc - z))
                ]
        fig, ax = plt.subplots()
        mappable = ax.pcolormesh(xx, yy, vv, cmap=plt.cm.jet, vmin=vmin, vmax=vmax)
        fig.colorbar(mappable)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        fig.savefig(zdir.joinpath(f"{str(z)}.png"), dpi=200, bbox_inches="tight")
        plt.clf()
        plt.close()

    # plot x
    xdir = pth_outdir.joinpath("x")
    makedirs(xdir, exist_ok=True)
    yy, zz = np.meshgrid(np.array(y_ls), np.array(z_ls))
    for x in x_ls:
        vv = np.zeros(shape=(len(z_ls), len(y_ls)))
        for j, y in enumerate(y_ls):
            for k, z in enumerate(z_ls):
                vv[k][j] = values[
                    np.argmin(np.square(xc - x) + np.square(yc - y) + np.square(zc - z))
                ]
        fig, ax = plt.subplots()
        mappable = ax.pcolormesh(yy, zz, vv, cmap=plt.cm.jet, vmin=vmin, vmax=vmax)
        fig.colorbar(mappable)
        ax.set_xlim(*ylim)
        ax.set_ylim(*zlim)
        fig.savefig(xdir.joinpath(f"{str(x)}.png"), dpi=200, bbox_inches="tight")
        plt.clf()
        plt.close()

    # plot y
    ydir = pth_outdir.joinpath("y")
    makedirs(ydir, exist_ok=True)
    xx, zz = np.meshgrid(np.array(x_ls), np.array(z_ls))
    for y in y_ls:
        vv = np.zeros(shape=(len(z_ls), len(x_ls)))
        for i, x in enumerate(x_ls):
            for k, z in enumerate(z_ls):
                vv[k][i] = values[
                    np.argmin(np.square(xc - x) + np.square(yc - y) + np.square(zc - z))
                ]
        fig, ax = plt.subplots()
        mappable = ax.pcolormesh(xx, zz, vv, cmap=plt.cm.jet, vmin=vmin, vmax=vmax)
        fig.colorbar(mappable)
        ax.set_xlim(*xlim)
        ax.set_ylim(*zlim)
        fig.savefig(ydir.joinpath(f"{str(y)}.png"), dpi=200, bbox_inches="tight")
        plt.clf()
        plt.close()


def si2mdarcy(perm: float) -> float:
    """Convert unit of permeability in SI to darcy

    Args:
        perm (float): Permeability in SI unit

    Returns:
        float: Permeability in darcy
    """
    return perm / 9.869233 * 1.0e16


def mdarcy2si(perm: float) -> float:
    """Convert unit of permeability in darcy to SI

    Args:
        perm (float): Permeability in darcy

    Returns:
        float:  Permeability in SI unit
    """
    return perm * 9.869233 * 1.0e-16

def calc_ximax(lamda: Optional[float]) -> float:
    # ξmax(λ) in Afanasyev (2020) (pp.1657, below eq.16)
    # based on Afanasyev (2020)
    return 1.0

def calc_eta(T: float, ignore_ulim: bool=False) -> float:
    # η(T) in Afanasyev (2020) (eq.17, modified)
    # based on Weis(2015); Afanasyev (2020)
    Tb = 360.0
    Td = 500.0
    if T < Tb:
        return 0.0
    elif Tb <= T <= Td or ignore_ulim:
        return (T - Tb) / (Td - Tb)
    return 1.0

def calc_D(lamda: float, T: float) -> float:
    # -log D(λ, T) in Afanasyev (2020) (eq.17, modified)
    # based on Afanasyev (2020)
    a = 6.5
    lamda_min = 0.3
    eta = calc_eta(T, ignore_ulim=True)
    coeff = 1.0
    if lamda >= lamda_min:
        coeff = (1.0-((lamda-lamda_min)/(1.0-lamda_min))**2)
    return coeff * eta * a

def calc_F(lamda: float, reversible: bool=True) -> float:
    # F(T) in Afanasyev (2020) (eq.16) (coefficient is modified)
    coeff = 1.0
    if lamda < 1.0 and not reversible:
        coeff = 0.0
    elif lamda < 1.0:
        coeff *= -1.0
    return coeff * (lamda-1.0)**2

if __name__ == "__main__":
    pass
