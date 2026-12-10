"""Load .SUM file and monitor processes"""
from os import PathLike, access, R_OK, path, makedirs, kill, getcwd
import struct
from typing import List, Tuple, Dict, Any, Union, Optional, Literal
from pathlib import Path
from math import exp, log10
from time import sleep, time
from logging import Logger
import re
from statistics import median, mean
from subprocess import Popen

import numpy as np
import pandas as pd
from shapely import Polygon
from pyproj import Transformer
from matplotlib import pyplot as plt
import matplotlib as mpl
import cv2
import pickle
import ast
import warnings
from decimal import Decimal, InvalidOperation
from tqdm import tqdm

OBSDIR = Path(getcwd()).joinpath("obsdata")

from constants import (
    CONVERSION_CRITERIA,
    DXYZ,
    ORIGIN,
    CACHE_DIR,
    IDX_LAND,
    IDX_VENT,
    IDX_AIR,
    IDX_CAP,
    IDX_CAPVENT,
    IDX_LAKE,
    IDX_SEA,
    CONDS_PID_MAP_NAME,
    OUTDIR,
    CRS_DEM,
    CRS_RECT,
    POS_SINK,
)
from utils import (
    calc_m,
    calc_ijk,
    stack_from_center,
    stack_from_0,
    condition_to_dir,
    dir_to_condition,
    generate_simple_vent,
    generate_simple_cap,
    load_sum,
    load_snap,
    get_v_ls,
    get_fpth_in_timeseries,
    get_sumpth_time,
    generate_simple_vent
)
from generate_input import modify_file

NX, NY, NZ = len(DXYZ[0]), len(DXYZ[1]), len(DXYZ[2])
FUMAROLE_IJK: Dict[str, Tuple[int, int, int]] = {}

# mapping for matplotlib
PROP_NAME_MAP = {"TEMPC": "Temperature (℃)",
                 "PRES": "Pressure (MPa)",
                 "COMP1T": "CO$_2$ (Molar Fraction)",
                 "SAT#GAS": "Gas Saturation",
                 "DENT": "Fluid Density (kg/m$^{3}$)"
                 }

def _prepare_ticks(plt: plt, axes: List[plt.Axes], params: Tuple = (7, 5, 7, 5), labelsize=14, inner: bool = False) -> None:
    if inner:
        plt.rcParams['xtick.direction'] = 'in'
        plt.rcParams['ytick.direction'] = 'in'
        plt.rcParams['axes.axisbelow'] = True
    for ax in axes:
        ax.tick_params(axis="x", which="major", length=params[0])
        ax.tick_params(axis="x", which="minor", length=params[1])
        ax.tick_params(axis="y", which="major", length=params[2])
        ax.tick_params(axis="y", which="minor", length=params[3])
        ax.tick_params(labelsize=labelsize)

def get_fumarole_ijk():
    # set FUMAROLE_IJK
    global FUMAROLE_IJK
    # coordinates
    x = np.array(stack_from_center(DXYZ[0]))
    y = -1.0 * np.array(stack_from_center(DXYZ[1]))

    transformer = Transformer.from_crs(CRS_DEM, CRS_RECT, always_xy=True)
    x0, y0 = transformer.transform(ORIGIN[1], ORIGIN[0])
    coords_fumarole: Dict = {}
    for name, pos in POS_SINK.items():
        xtmp, ytmp = transformer.transform(pos[1], pos[0])
        coords_fumarole.setdefault(name, (xtmp - x0, ytmp - y0))

    cache_topo = CACHE_DIR.joinpath("topo_ls")
    with open(cache_topo, "rb") as pkf:
        topo_ls, _ = pickle.load(pkf)

    for name, (xf, yf) in coords_fumarole.items():
        # get closest grid
        i = np.argmin(np.square(x - xf))
        j = np.argmin(np.square(y - yf))
        for k in range(NZ):
            m = calc_m(i, j, k, NX, NY)
            if topo_ls[m] in (IDX_LAND, IDX_VENT, IDX_CAP, IDX_CAPVENT):
                FUMAROLE_IJK[name] = (i, j, k)
                break

def calc_prop_diff(props0: Dict, props1: Dict, prop_name: str) -> float:
    v1_ls, v2_ls = get_v_ls(props0, prop_name), get_v_ls(props1, prop_name)
    return np.sqrt(np.square(np.array(v1_ls) - np.array(v2_ls)).sum())


def load_props_ls(i_start: int, dirpth: PathLike) -> List[Tuple[Dict, Dict, float]]:
    props_ls: List[Tuple[Dict, Dict, float]] = []
    for i in range(i_start, 100000):
        fn = str(i).zfill(4)
        fpth = dirpth.joinpath(f"tmp.{fn}.SUM")
        if not (fpth.exists() and access(fpth, R_OK)):
            break
        if _is_writting(fpth) or not _is_enough_size(fpth):
            break
        cellprops1, srcprops1, time = load_sum(fpth)
        props_ls.append((cellprops1, srcprops1, time))
    return props_ls


def calc_change_rate(
    props_ls: List[Tuple[Dict, Dict, float]], prop_name: str
) -> Tuple[List, List]:
    time_ls, diff_ls = [], []
    time0: float = None
    cellprops0 = None
    for cellprops1, _, time in props_ls:
        if cellprops0 is None:
            time0 = time
            cellprops0 = cellprops1
            continue
        time_ls.append(time)
        diff_ls.append(
            calc_prop_diff(cellprops0, cellprops1, prop_name) / (time - time0)
        )
        cellprops0 = cellprops1
        time0 = time
    return time_ls, diff_ls


def plt_conv(time_ls, changerate_ls, fpth: PathLike):
    fig, ax = plt.subplots()
    ax.plot(time_ls, changerate_ls)
    ax.set_xscale("log")
    # ax.set_yscale("log")
    ax.set_xlabel("DAYS")
    ax.set_ylabel("Change Rate")
    fig.savefig(fpth, bbox_inches="tight", dpi=200)
    plt.clf()
    plt.close()


# TODO: fix or delete
def monitor_process(conds_dct: Dict[Tuple, Any]) -> Union[None, int]:
    # i, change_rate
    conds_status: Dict = {}
    conds_remain_ls = [i for i in conds_dct]
    # process_ls = process_ls.copy()
    while len(conds_remain_ls) > 0:
        if len(conds_dct) == 0:
            return None
        # for conds, process in zip(conds_remain_ls, process_ls):
        for conds in conds_remain_ls:
            prop = conds_dct[conds]
            SimDir: Path = prop["DirPth"]
            MonitorPth: Path = prop["MonitorPth"]
            logger: Logger = prop["Logger"]
            status: Dict = conds_status.setdefault(conds, {})
            i = status.get("i", 0)
            props_ls: List = load_props_ls(i, SimDir)
            if len(props_ls) < 2:
                continue
            i += len(props_ls)
            status["i"] = i
            _is_converged = True
            for cou, (metric, criteria) in enumerate(CONVERSION_CRITERIA.items()):
                time_ls, changerate_ls = calc_change_rate(props_ls, metric)
                # Confirm convergent or not
                if changerate_ls[-1] > criteria:
                    _is_converged = False
                # extend
                if cou == 0:
                    _extend(status, "time", time_ls)
                    logger.debug("=======================")
                    logger.debug(f"TIME: {time_ls[-1]} DAYS")
                _extend(status, metric, changerate_ls)
                logger.debug(f"{metric}: {changerate_ls[-1]}")

                # plot
                plt_conv(
                    status["time"], status[metric], MonitorPth.joinpath(f"{metric}.png")
                )

            if _is_converged:
                _str = str(condition_to_dir(OUTDIR, *conds))
                pid: int = None
                with open(
                    Path(SimDir).joinpath("tmp").joinpath(CONDS_PID_MAP_NAME), "r"
                ) as f:
                    for line in reversed(f.readlines()):
                        if _str in line:
                            line = line.replace("\n", "")
                            line = line.replace(f"{_str}, ", "")
                            pid = int(line)
                kill(pid, 15)
                conds_remain_ls.remove(conds)
                logger.debug("DONE")
                print(f"{MonitorPth} DONE")


def _extend(status: Dict, key: str, new_list: List) -> None:
    _ls: List = status.setdefault(key, [])
    _ls.extend(new_list)


def _is_writting(fpth: PathLike) -> bool:
    if time() - path.getmtime(fpth) < 180.0:
        return True
    else:
        return False


def _is_enough_size(fpth: PathLike, criteria: int = 2000000) -> bool:
    if path.getsize(fpth) > criteria:
        return True
    else:
        False


def generate_3darr(v_ls: List[float],
                   axis: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    assert len(v_ls)==NX*NY*NZ
    cache_topo = CACHE_DIR.joinpath("topo_ls")
    topo_ls: List[int] = None
    if cache_topo.exists():
        with open(cache_topo, "rb") as pkf:
            topo_ls, _ = pickle.load(pkf)
    # make array
    axis = axis.lower()
    val_3d = np.zeros(shape=(NZ, NY, NX))
    for m, v in enumerate(v_ls):
        i, j, k = calc_ijk(m, NX, NY)
        if topo_ls is None:
            val_3d[k][j][i] = v
        elif topo_ls[m] == IDX_AIR:
            val_3d[k][j][i] = np.nan
        else:
            val_3d[k][j][i] = v

    # transpose
    grid_x, grid_y = None, None
    if axis == "x":
        val_3d = np.transpose(val_3d, (2, 0, 1))
        # val_3d = np.flip(val_3d, 1)
        val_3d = np.flip(val_3d, 2)
        val_3d = np.flip(val_3d, 1)
        grid_x, grid_y = np.meshgrid(
            np.array(stack_from_center(DXYZ[1])),
            np.flip(ORIGIN[2] - np.array(stack_from_0(DXYZ[2]))),
        )
    if axis == "y":
        val_3d = np.transpose(val_3d, (1, 0, 2))
        val_3d = np.flip(val_3d, 0)
        val_3d = np.flip(val_3d, 1)
        grid_x, grid_y = np.meshgrid(
            np.array(stack_from_center(DXYZ[0])),
            np.flip(ORIGIN[2] - np.array(stack_from_0(DXYZ[2]))),
        )
    if axis == "z":
        val_3d = np.flip(val_3d, 0)
        val_3d = np.flip(val_3d, 1)
        grid_x, grid_y = np.meshgrid(
            np.array(stack_from_center(DXYZ[0])),
            np.flip(-np.array(stack_from_center(DXYZ[1])))
        )
    return grid_x, grid_y, val_3d


def generate_flux_arr(flux: Tuple[List[float],List[float],List[float]],
                      axis: str,) -> Tuple[np.ndarray, np.ndarray]:
    assert len(flux[0])==len(flux[1])==len(flux[2])==NX*NY*NZ
    topo_ls: List[int] = None
    cache_topo = CACHE_DIR.joinpath("topo_ls")
    if cache_topo.exists():
        with open(cache_topo, "rb") as pkf:
            topo_ls, _ = pickle.load(pkf)
    axis = axis.lower()
    u_ls: List[float] = None
    v_ls: List[float] = None
    if axis=="x":
        u_ls = flux[1]
        v_ls = flux[2]
        u_ls = [-u for u in u_ls]
        v_ls = [-v for v in v_ls]
    if axis=="y":
        u_ls = flux[0]
        v_ls = flux[2]
        v_ls = [-v for v in v_ls]
    if axis=="z":
        u_ls = flux[0]
        v_ls = flux[1]
        v_ls = [-v for v in v_ls]
    u_3d = np.zeros(shape=(NZ, NY, NX))
    v_3d = np.zeros(shape=(NZ, NY, NX))
    for m, (u,v) in enumerate(zip(u_ls, v_ls)):
        i, j, k = calc_ijk(m, NX, NY)
        if topo_ls is None:
            u_3d[k][j][i] = u
            v_3d[k][j][i] = v
        elif topo_ls[m] == IDX_AIR:
            u_3d[k][j][i] = np.nan
            v_3d[k][j][i] = np.nan
        else:
            u_3d[k][j][i] = u
            v_3d[k][j][i] = v
    
    # transpose
    if axis == "x":
        u_3d = np.transpose(u_3d, (2, 0, 1))
        u_3d = np.flip(u_3d, 2)
        u_3d = np.flip(u_3d, 1)
        v_3d = np.transpose(v_3d, (2, 0, 1))
        v_3d = np.flip(v_3d, 2)
        v_3d = np.flip(v_3d, 1)
    if axis == "y":
        u_3d = np.transpose(u_3d, (1, 0, 2))
        u_3d = np.flip(u_3d, 0)
        u_3d = np.flip(u_3d, 1)
        v_3d = np.transpose(v_3d, (1, 0, 2))
        v_3d = np.flip(v_3d, 0)
        v_3d = np.flip(v_3d, 1)
    if axis == "z":
        u_3d = np.flip(u_3d, 0)
        u_3d = np.flip(u_3d, 1)
        v_3d = np.flip(v_3d, 0)
        v_3d = np.flip(v_3d, 1)
    return (u_3d, v_3d)


def plt_single_cs(grid_x: np.ndarray,
                  grid_y: np.ndarray,
                  val_3d: np.ndarray,
                  idx: int,
                  prop_name: str,
                  vmin: float,
                  vmax: float,
                  fpth: PathLike,
                  flux: Optional[Tuple[np.ndarray, np.ndarray]]=None,
                  xlim: Optional[Tuple[float, float]]=None,
                  ylim: Optional[Tuple[float, float]]=None,
                  delete_spines: Optional[Tuple[Literal["right","top","bottom", "left"]]]=None,
                  conduid_bounds: Optional[List[Tuple[Tuple[float, float]]]]=None):

    # prop name to universal name (e.g., TEMPC → Temperature (℃))
    if PROP_NAME_MAP.get(prop_name, None):
        prop_name = PROP_NAME_MAP.get(prop_name)
    val2d = val_3d[idx]
    fig, ax = plt.subplots()
    mappable = ax.pcolormesh(
        grid_x,
        grid_y,
        val2d,
        vmin=vmin,
        vmax=vmax,
    )
    if flux is not None:
        # https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.streamplot.html
        # https://stackoverflow.com/questions/51843313/flow-visualisation-in-python-using-curved-path-following-vectors
        U, V = flux[0][idx], flux[1][idx]
        norm = np.sqrt(np.square(U) + np.square(V))
        ax.quiver(grid_x,
                  grid_y,
                  U/norm*0.1,
                  V/norm*0.1,
                  scale=1.5e-3,
                  # norm,
                  angles="xy",
                  scale_units="xy",
                  color="w",
                  )
    if conduid_bounds is not None:
        for (x0, y0), (x1,y1) in conduid_bounds:
            ax.plot([x0,x1],
                    [y0,y1],
                    color="gray",
                    alpha=0.8,
                    linestyle="dotted"
                    )
    ax.set_xlim(xlim),
    ax.set_ylim(ylim)
    if delete_spines is not None:
        for spine in delete_spines:
            ax.spines[spine].set_visible(False)
    pp = fig.colorbar(mappable, ax=ax, orientation="vertical")
    pp.set_label(prop_name)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=8)
    fig.savefig(fpth, dpi=500, bbox_inches="tight")
    plt.clf()
    plt.close()

def get_conduit_bounds(axis: Literal["X", "Y", "Z"], index: int) -> List[Tuple[Tuple[float, float]]]:
    with open(CACHE_DIR.joinpath("topo_ls"), "rb") as pkf:
        topo_ls, (xc_m, yc_m, zc_m, _, _, _, _) = pickle.load(pkf)
    with open("./analyze_magnetic_coords/elv_bounds_mufits.pkl", "rb") as pkf:
        elv_bounds_mufits: Dict = pickle.load(pkf)
    topo_ls = generate_simple_vent(topo_ls, xc_m, yc_m, zc_m, elv_bounds_mufits)
    axis = axis.lower()
    conduit_lines: List[Tuple[Tuple[float, float],
                              Tuple[float, float]]] = []
    if axis == "x":
        # TODO: test
        i = index
        y_ls = stack_from_center(DXYZ[1], centroid=False)
        y_ls.append(sum(DXYZ[1]))
        h_arr = -np.array(y_ls)
        z_ls = stack_from_0(DXYZ[2], centroid=False)
        z_ls.append(sum(DXYZ[2]))
        v_arr = ORIGIN[2]-np.array(z_ls)
        for j in range(NY):
            for k in range(NZ):
                if topo_ls[calc_m(i, j, k, NX, NY)]!=IDX_VENT:
                    continue
                if j > 0 and k < NZ-1:
                    if topo_ls[calc_m(i,j-1,k,NX,NY)]!=IDX_VENT:
                        conduit_lines.append(((h_arr[j-1], v_arr[k+1]),
                                              (h_arr[j-1], v_arr[k])))
                if j < NY-1 and k < NZ-1:
                    if topo_ls[calc_m(i,j+1,k,NX,NY)]!=IDX_VENT:
                        conduit_lines.append(((h_arr[j+1], v_arr[k+1]),
                                              (h_arr[j+1], v_arr[k])))
                if k > 0 and j < NY-1:
                    if topo_ls[calc_m(i,j,k-1,NX,NY)]!=IDX_VENT:
                        conduit_lines.append(((h_arr[j+1], v_arr[k-1]),
                                              (h_arr[j], v_arr[k-1])))
                if k < NZ-1 and j < NY-1:
                    if topo_ls[calc_m(i,j,k+1,NX,NY)]!=IDX_VENT:
                        conduit_lines.append(((h_arr[j+1], v_arr[k+1]),
                                              (h_arr[j], v_arr[k+1])))
    if axis == "y":
        j = index
        x_ls = stack_from_center(DXYZ[0], centroid=False)
        x_ls.append(sum(DXYZ[0]))
        h_arr = np.array(x_ls)
        z_ls = stack_from_0(DXYZ[2], centroid=False)
        z_ls.append(sum(DXYZ[2]))
        v_arr = ORIGIN[2]-np.array(z_ls)
        for i in range(NX):
            for k in range(NZ):
                if topo_ls[calc_m(i, j, k, NX, NY)]!=IDX_VENT:
                    continue
                if i > 0 and k < NZ:
                    if topo_ls[calc_m(i-1,j,k,NX,NY)]!=IDX_VENT:
                        conduit_lines.append(((h_arr[i], v_arr[k+1]),
                                              (h_arr[i], v_arr[k])))
                if i < NX-1 and k<NZ:
                    if topo_ls[calc_m(i+1,j,k,NX,NY)]!=IDX_VENT:
                        conduit_lines.append(((h_arr[i+1], v_arr[k+1]),
                                              (h_arr[i+1], v_arr[k])))
                if k > 0 and i < NX:
                    if topo_ls[calc_m(i,j,k-1,NX,NY)]!=IDX_VENT:
                        conduit_lines.append(((h_arr[i], v_arr[k]),
                                              (h_arr[i+1], v_arr[k])))
                if k < NZ-1 and i < NX:
                    if topo_ls[calc_m(i,j,k+1,NX,NY)]!=IDX_VENT:
                        conduit_lines.append(((h_arr[i], v_arr[k+1]),
                                              (h_arr[i+1], v_arr[k+1])))
    if axis == "z":
        # TODO: test
        k = index
        x_ls = stack_from_center(DXYZ[0], centroid=False)
        x_ls.append(sum(DXYZ[0]))
        h_arr = np.array(x_ls)
        y_ls = stack_from_center(DXYZ[1], centroid=False)
        y_ls.append(sum(DXYZ[1]))
        v_arr = -np.array(y_ls)
        # TODO: test
        for i in range(NX):
            for j in range(NY):
                if topo_ls[calc_m(i,j,k,NX,NY)]!=IDX_VENT:
                    continue
                if i > 0 and j < NY-1:
                    if topo_ls[calc_m(i-1,j,k,NX,NY)]!=IDX_VENT:
                        conduit_lines.append(((h_arr[i-1], v_arr[j]),
                                              (h_arr[i-1], v_arr[j+1])))
                if i < NX-1 and j < NY-1:
                    if topo_ls[calc_m(i-1,j,k,NX,NY)]!=IDX_VENT:
                        conduit_lines.append(((h_arr[i+1], v_arr[j]),
                                              (h_arr[i+1], v_arr[j+1])))
                if j > 0 and i < NX-1:
                    if topo_ls[calc_m(i,j-1,k,NX,NY)]!=IDX_VENT:
                        conduit_lines.append(((h_arr[i], v_arr[j-1]),
                                              (h_arr[i+1], v_arr[j-1])))
                if j < NY-1 and i < NX-1:
                    if topo_ls[calc_m(i,j+1,k,NX,NY)]!=IDX_VENT:
                        conduit_lines.append(((h_arr[i], v_arr[j+1]),
                                              (h_arr[i+1], v_arr[j+1])))
    return conduit_lines

def plot_values(
    v_ls: List[float],
    prop_name: str,
    savedir: PathLike,
    axis="Y",
    vmin: float = None,
    vmax: float = None,
    indexes: Tuple[int] = None,
    flux: Tuple[List[float], List[float], List[float]]=None,
    xlim: Optional[Tuple[float, float]] = None,
    ylim: Optional[Tuple[float, float]] = None,
    delete_spines: Optional[Tuple[Literal["right","top","bottom","left"]]] = None,
    show_conduit_boundary: Optional[bool] = False,
) -> None:
    v_ls = v_ls[: NX*NY*NZ]
    grid_x, grid_y, val_3d = generate_3darr(v_ls, axis)
    if flux is not None:
        flux = generate_flux_arr(flux, axis)
    if indexes is None:
        indexes = list(range(len(val_3d)))
    dirpth = Path(savedir)
    makedirs(dirpth, exist_ok=True)
    for i in range(val_3d.shape[0]):
        if indexes is not None:
            if i not in indexes:
                continue
        fpth = dirpth.joinpath(f"{i}.png")
        conduid_bounds = None
        if show_conduit_boundary:
            index = i
            if axis in ("Y", "Z"):
                index = val_3d.shape[0]-1-i
            conduid_bounds: List[Tuple[Tuple[float, float]]] = get_conduit_bounds(axis, index)
        plt_single_cs(grid_x, 
                      grid_y,
                      val_3d,
                      i,
                      prop_name,
                      vmin,
                      vmax,
                      fpth,
                      flux=flux,
                      xlim=xlim,
                      ylim=ylim,
                      delete_spines=delete_spines,
                      conduid_bounds=conduid_bounds,
                      )


def plot_results(
    fpth: PathLike,
    axis: Tuple[str] = ("X", "Y", "Z"),
    vmin: float = None,
    vmax: float = None,
    prop_ls: List[str] = list(CONVERSION_CRITERIA.keys()),
) -> None:
    fpth = Path(fpth)
    props = load_snap(fpth, prop_ls)
    for i, prop_name in enumerate(prop_ls):
        for ax in axis:
            savedir = fpth.parent.joinpath(prop_name).joinpath(ax)
            makedirs(savedir, exist_ok=True)
            plot_values(
                props[i][1],
                prop_name,
                savedir,
                axis=ax,
                xlim=(-2000.0, 2000.0),
                vmin=vmin,
                vmax=vmax,
                delete_spines=['right', 'top', 'bottom', 'left'],
                show_conduit_boundary=True
            )

def is_converged(cond_dir: Path) -> bool:
    # check if exists .vtu file
    for fpth in cond_dir.glob("**/*"):
        if ".vtu" in str(fpth):
            return True

    # check logfile in tmp dir
    logpth = cond_dir.joinpath("tmp").joinpath("log.txt")
    if not logpth.exists():
        return False
    with open(logpth, "r") as f:
        for line in reversed(f.readlines()):
            if "DONE" in line:
                return True

    day = 19.0 * 60.0 * 60.0
    time_ls: List = []
    for fpth in cond_dir.glob("**/*"):
        if ".SUM" in str(fpth):
            time_ls.append(fpth.stat().st_mtime)
    if len(time_ls) == 0:
        return False
    elif max(time_ls) - min(time_ls) > day:
        return True

    return False


# TODO: fix or delete
def optimize_tstep(sim_dir: PathLike):
    sim_dir: Path = Path(sim_dir)
    perm_dt: Dict = {}
    for conds_dir in sim_dir.iterdir():
        # if not _is_converged(conds_dir):
        #     continue
        # load logfile and get maximum time step
        logpth = conds_dir.joinpath("log.txt")
        if not logpth.exists():
            continue
        print(conds_dir)
        t, xco2, q, p = dir_to_condition(conds_dir)
        with open(logpth, "r") as f:
            lines: List[str] = f.readlines()
            dt_ls = []
            for i, line in enumerate(lines):
                if "WAR: RECALCULATION" in line:
                    dtline = lines[i + 3]
                    dt_ls.append(
                        float(
                            re.search(r"\d+.\d+ DAYS", dtline)
                            .group()
                            .replace(" DAYS", "")
                        )
                    )
            if len(dt_ls) > 0:
                _ls: List = perm_dt.setdefault(p, [[], []])
                _ls[0].append(q)
                _ls[1].append(median(dt_ls))

    # fit
    def _func(p_ls, q_ls, A: float = 0.0001, B: float = 0.2):
        v = []
        for _p, _q in zip(p_ls, q_ls):
            _max = 50.0 * (exp(-B * (log10(_p) - 1.0)))
            _max *= exp(-A * _q)
            v.append(_max)
        return v

    fig, ax = plt.subplots()
    for perm, results in perm_dt.items():
        q, ts = results[0], results[1]
        q = sorted(q)

        ax.plot(q, _func([perm for _ in range(len(q))], q))
        ax.scatter(results[0], results[1], label=perm)
    ax.legend()
    ax.set_xlabel("Mass Rate (t/day)")
    ax.set_ylabel("Maximum Time Step (day)")
    fig.savefig("tmp.png", dpi=300)
    # plt.show()
    plt.clf()
    plt.close()


def warning_tstep(dirpth: PathLike) -> List[List]:
    dirpth = Path(dirpth)
    logpth = dirpth.joinpath("log.txt")
    days, tsteps = [], []
    with open(logpth, "r") as f:
        lines = f.readlines()
        for i, line in enumerate(lines):
            if "WAR: RECALCULATION" in line:
                m = re.search(r"\d+\.\d+ DAYS", lines[i + 2])
                days.append(float(m.group().replace(" DAYS", "")))
                m = re.search(r"\d+\.\d+E.\d+ SEC", lines[i + 3])
                tsteps.append(float(m.group().replace(" SEC", "")))
    return days, tsteps


def plt_warning_tstep(dirpth: PathLike) -> None:
    dirpth = Path(dirpth)
    x, y = warning_tstep(dirpth)
    fig, ax = plt.subplots()
    ax.plot(x, y)
    ax.set_xlabel("DAYS")
    ax.set_ylabel("TIMESTEP (in SEC)")
    fig.savefig(dirpth.joinpath("warning_tstep.png"), dpi=200, bbox_inches="tight")



def plt_progress_rate(dirpth: PathLike) -> None:
    dirpth = Path(dirpth)
    logpth = dirpth.joinpath("log.txt")
    days, line_ls = [], []
    with open(logpth, "r") as f:
        lines = f.readlines()
        for i, line in enumerate(lines):
            if "TIME REPORT. STEP" in line:
                m = re.search(r"\d+\.\d+ DAYS", lines[i + 1])
                days.append(float(m.group().replace(" DAYS", "")))
                line_ls.append(i)
    fig, ax = plt.subplots()
    ax.plot(line_ls, days)
    ax.set_xlabel("LINES")
    ax.set_ylabel("DAYS")
    fig.savefig(dirpth.joinpath("progress_rate.png"), dpi=200, bbox_inches="tight")


def plt_latests(
    cond_dir: Path,
    axes: Tuple[str] = ("Y",),
    show_time: bool = True,
    vmin: float = None,
    vmax: float = None,
    prop_ls: List[str] = list(CONVERSION_CRITERIA.keys()),
) -> None:
    cond_dir = Path(cond_dir)
    fpth_ls = []
    for i in range(10000):
        fn = str(i).zfill(4)
        fpth = cond_dir.joinpath(f"tmp.{fn}.SUM")
        if fpth.exists():
            fpth_ls.append(fpth)
    if len(fpth_ls) == 0:
        return
    plot_results(
        cond_dir.joinpath(fpth_ls[-1]),
        axes,
        show_time=show_time,
        vmin=vmin,
        vmax=vmax,
        prop_ls=prop_ls,
    )


def check_convergence(dirpth: PathLike, outpth: PathLike = None):
    dirpth = Path(dirpth)
    conv_dct: Dict = {}
    if outpth is None:
        outpth = dirpth.joinpath("conv.txt")
    f = open(outpth, "w")
    for cond_pth in dirpth.iterdir():
        print(cond_pth)
        sumpth_ls: List = []
        cou = 0
        for i in reversed(list(range(10000))):
            fn = str(i).zfill(4)
            fpth = cond_pth.joinpath(f"tmp.{fn}.SUM")
            if fpth.exists():
                sumpth_ls.append(fpth)
                cou += 1
            if cou == 2:
                continue
        if len(sumpth_ls) < 2:
            print(f"skip: {cond_pth}")
            continue
        props_ls = [load_sum(sumpth_ls[1]), load_sum(sumpth_ls[0])]  # TODO: refactor
        f.write(f"{cond_pth}:\n")
        for prop_name in CONVERSION_CRITERIA:
            time_ls, diff_ls = calc_change_rate(props_ls, prop_name)
            f.write(f"   {prop_name}: {diff_ls[-1]}\n")
    f.close()


def load_results_and_plt_conv(dirpth: PathLike):
    dirpth = Path(dirpth)
    sumpth_ls: List = []
    for i in range(10000):
        fn = str(i).zfill(4)
        fpth = dirpth.joinpath(f"tmp.{fn}.SUM")
        if fpth.exists():
            sumpth_ls.append(fpth)
        else:
            break
    # load properties
    props_ls = []
    for sumpth in sumpth_ls:
        props_ls.append(load_sum(sumpth))  # TODO: refactor
    # calc chagne rate
    props_change_rate_ls: Dict = {}
    for prop_name in CONVERSION_CRITERIA:
        time_ls, diff_ls = calc_change_rate(props_ls, prop_name)
        plt_conv(time_ls, diff_ls, dirpth.joinpath("tmp").joinpath(f"{prop_name}.png"))

def get_fumarole_prop(v_ls: List[float], prop_name: str, calc_average: bool = True):

    props: Dict = {}
    for name, (i, j, k) in FUMAROLE_IJK.items():
        v = v_ls[calc_m(i, j, k, NX, NY)]
        if prop_name == "FLUXK#E":
            v *= -1
        props.setdefault(name, v)
    
    # add highest temperature point
    props.setdefault("1819", v_ls[calc_m(18, 19, 0, NX, NY)])
    if calc_average:
        with open(
            Path.cwd().joinpath("analyse_dome_coords").joinpath("m_ls"), "rb"
        ) as pkf:
            mdome_ls = pickle.load(pkf)
        vtmp_ls = []
        for m in mdome_ls:
            vtmp_ls.append(v_ls[m])
        _ave = mean(vtmp_ls)
        if prop_name == "FLUXK#E":
            _ave *= -1.0
        props.setdefault("Average", _ave)
        if prop_name == "FLUXK#E":
            _sum = -1.0 * sum(vtmp_ls)
            props.setdefault("Sum", _sum)

    return props


def get_latest_fumarole_prop(
    cond_dir: PathLike,
    prop_name: str = "TEMPC",
    calc_average: bool = True
) -> Dict[str, float]:
    global FUMAROLE_IJK
    get_fumarole_ijk()
    cond_dir = Path(cond_dir)
    fpth_ls = []
    for i in range(10000):
        fn = str(i).zfill(4)
        fpth = cond_dir.joinpath(f"tmp.{fn}.SUM")
        if fpth.exists():
            fpth_ls.append(fpth)

    if len(fpth_ls) == 0:
        return
    _, v_ls = load_snap(fpth_ls[-1], [prop_name])[0]
    props: Dict[str, float] = get_fumarole_prop(v_ls, prop_name, calc_average)
    with open(cond_dir.joinpath(f"fumarole_{prop_name}.txt"), "w") as f:
        for name, v in props.items():
            f.write(f"{name}: {v}\n")
    return props


def plot_sum_foreach_tstep(
    simdir: PathLike,
    axes=("X", "Y", "Z"),
    prop_names: List[str] = [
        "TEMPC",
    ],
    idx_ls=(
        [20,],
        [20,],
        [20,],
    ),
    showtime: bool = False,
    minmax: Optional[Tuple] = None,
    diff: bool = False,
    xlim=(-2000.0,2000.0),
):
    # TODO: 下のサブディレクトリを含めてプロットする仕様に変更する
    assert len(axes) == len(idx_ls)
    if minmax is not None:
        assert len(prop_names) == len(minmax)
    simdir = Path(simdir)
    fpth_ls = get_fpth_in_timeseries(simdir)
    nx, ny, nz = len(DXYZ[0]), len(DXYZ[1]), len(DXYZ[2])
    nxyz = nx * ny * nz
    time, time0 = 0.0, 0.0
    itern0: str = None
    v0_dct: Dict = {}
    for i, fpth in enumerate(fpth_ls):
        print(fpth)
        prop_ls = load_snap(fpth, prop_names)
        timetmp = prop_ls[0][0]
        m = re.search(r"ITER_\d+", str(fpth.parent))
        if m is not None:
            iterntmp = m.group()
        # fix time
        if m is None:
            time0 = timetmp
            time = timetmp
        elif itern0 is None and m is not None:
            time = time0 + timetmp
            itern0 = iterntmp
        elif itern0 != iterntmp:
            time0 = time
            itern0 = iterntmp
            time = time0 + timetmp
        else:
            time = time0 + timetmp
        for j, prop_name in enumerate(prop_names):
            v_ls = prop_ls[j][1][:nxyz]
            if diff:
                if i == 0:
                    v0_dct.setdefault(prop_name, v_ls)
                if v0_dct.get(prop_name, None) is not None:
                    v_ls = [v1 - v0 for v1, v0 in zip(v_ls, v0_dct.get(prop_name))]
            for k, ax in enumerate(axes):
                grid_x, grid_y, val_3d = generate_3darr(v_ls, ax)
                if prop_name == "FLUXK#E":
                    val_3d *= -1.0
                time_dir = simdir.joinpath("tstep").joinpath(prop_name).joinpath(ax)
                if diff:
                    time_dir = time_dir.joinpath("diff")
                makedirs(time_dir, exist_ok=True)
                for idx in idx_ls[k]:
                    fpth = time_dir.joinpath(f"{time}_{idx}.png")
                    # if fpth.exists():
                    #     continue
                    vmin: Optional[float]
                    vmax: Optional[float]
                    if minmax is not None:
                        vmin, vmax = minmax[j]
                    else:
                        vmin, vmax = None, None
                    plt_single_cs(grid_x,
                                  grid_y,
                                  val_3d,
                                  idx,
                                  prop_name,
                                  vmin,
                                  vmax,
                                  fpth,
                                  xlim=xlim,
                                  delete_spines=['right', 'top', 'bottom', 'left'],
                                  conduid_bounds=get_conduit_bounds(ax, NY-idx-1)
                                  )


def get_obs_props(prop_names: List[str]) -> Dict:
    # lim, 物性値のキー, 火口のキー
    # suffix to mufits key in obsdata dir
    suffix_mkey = {"tempe": "TEMPC",
                   "height": "FLUXK#E",
                   "CO2": "COMP1T"}
    props: Dict[str, Dict] = {}
    for fpth in OBSDIR.glob("*.csv"):
        _name = fpth.name.replace(".csv", "")
        fumarore, suffix = _name.split("_")
        mkey = suffix_mkey[suffix]
        if mkey in prop_names:
            _dct: Dict = props.setdefault(mkey, {})
            __dct: Dict = _dct.setdefault(fumarore, {})
            _df = pd.read_csv(fpth)
            columns = _df.columns.tolist()
            __dct.setdefault(0, _df[columns[0]].tolist())
            __dct.setdefault(1, _df[columns[1]].tolist())
    return props


def _normalize_fumarole_condition(condition: Dict) -> Dict:
    """Compare condition dictionaries independently of order/numeric formatting."""
    numeric_keys = {
        "temp", "comp1t", "inj_rate", "perm", "cap_scale",
        "permf_cap", "db", "pfail",
    }
    normalized = dict(condition)
    for key in numeric_keys:
        value = normalized.get(key)
        if value is None or isinstance(value, bool):
            continue
        try:
            normalized[key] = Decimal(str(value))
        except (InvalidOperation, ValueError):
            pass
    return normalized


def get_cached_fumarole_times(
    simdir: PathLike,
    cache_fpth: Optional[PathLike] = None,
) -> Dict:
    """Read condition-keyed threshold times without modifying either cache file.

    Cache layout: {str(condition): {fumarole: {300.0: days, ...}}}.
    Missing files/conditions return an empty dictionary with a warning.
    Supply cache_fpth to select a specific cache instead of the default search.
    """
    if cache_fpth is None:
        filename = "condition_fumarole_times.pkl"
        candidates = [
            Path(CACHE_DIR).joinpath(filename),
            Path(__file__).resolve().parent.joinpath(filename),
            Path.cwd().joinpath(filename),
        ]
        cache_fpth = next((p for p in candidates if p.is_file()), None)
        if cache_fpth is None:
            warnings.warn(
                "condition_fumarole_times.pkl was not found; "
                "pass cache_fpth explicitly.", RuntimeWarning,
            )
            return {}
    cache_fpth = Path(cache_fpth)
    if not cache_fpth.is_file():
        warnings.warn(f"Fumarole cache not found: {cache_fpth}", RuntimeWarning)
        return {}
    # Always read-only: never open the existing cache with 'wb'.
    with open(cache_fpth, "rb") as pkf:
        cache = pickle.load(pkf)
    if not isinstance(cache, dict):
        raise ValueError(f"Expected a condition dictionary in {cache_fpth}")

    # Use the unrest directory itself, not its parent (quiescent conditions).
    condition = dir_to_condition(Path(simdir))
    if not isinstance(condition, dict):
        raise TypeError("dir_to_condition(simdir) must return a condition dictionary")
    normalized = _normalize_fumarole_condition(condition)
    matches = []
    for key, value in cache.items():
        if not isinstance(key, str):
            raise ValueError(f"Expected string condition keys in {cache_fpth}")
        try:
            cached_condition = ast.literal_eval(key)
        except (ValueError, SyntaxError) as exc:
            raise ValueError(f"Invalid condition key in {cache_fpth}: {key}") from exc
        if not isinstance(cached_condition, dict):
            raise ValueError(f"Expected a dictionary condition key in {cache_fpth}")
        if _normalize_fumarole_condition(cached_condition) == normalized:
            if not isinstance(value, dict):
                raise ValueError(f"Expected a fumarole dictionary for {key}")
            matches.append(value)
    if len(matches) > 1:
        raise ValueError(f"Multiple cache entries match the condition: {condition}")
    if matches:
        return matches[0]
    warnings.warn(
        f"No fumarole cache entry for {simdir}: {condition}", RuntimeWarning,
    )
    return {}


def plot_fumarole_props_foreach_tstep(
    simdir: PathLike,
    prop_names: List[str] = [
        "TEMPC", "FLUXK#E", "COMP1T"
    ],
    calc_average: bool = True,
    step: int = 1,
    with_obs: bool = True, 
    obs_props: Dict = None,
    cache_fpth: Optional[PathLike] = None,
    reference_year: Optional[float] = None,
    reference_fumarole: str = "Sim.",
    reference_temp: float = 300.0,
):
    """Plot snapshots, optionally aligning cached threshold time to a year.

    reference_year=None preserves the original 1990-based time axis.
    For example, reference_year=1999.0 aligns the cached Sim. 300 C time
    to 1999.0. Threshold times in the cache are in days (not years).
    The cache contains threshold summaries, not full snapshot time series.
    """
    global FUMAROLE_IJK
    get_fumarole_ijk()

    simdir = Path(simdir)
    fpth_ls = get_fpth_in_timeseries(simdir)
    fumarole_times = get_cached_fumarole_times(simdir, cache_fpth)

    if with_obs and obs_props is None:
        obs_props: Dict = get_obs_props(prop_names)
    props: Dict = {}
    time0, time = 0.0, 0.0
    itern0: str = None
    for fpth in tqdm(fpth_ls[::step]):
        prop_ls = load_snap(fpth, prop_names)
        timetmp = prop_ls[0][0]
        m = re.search(r"ITER_\d+", str(fpth.parent))
        if m is not None:
            iterntmp = m.group()
        # fix time
        if m is None:
            time0 = timetmp
            time = timetmp
        elif itern0 is None and m is not None:
            time = time0 + timetmp
            itern0 = iterntmp
        elif itern0 != iterntmp:
            time0 = time
            itern0 = iterntmp
            time = time0 + timetmp
        else:
            time = time0 + timetmp
        props_time: Dict = props.setdefault(time, {})
        for i, prop_name in enumerate(prop_names):
            _prop = get_fumarole_prop(prop_ls[i][1], prop_name, calc_average)
            props_time.setdefault(prop_name, _prop)

    start = 1999.0
    if reference_year is not None:
        reference_time = 0.0
        for t in sorted(props.keys()):
            temp = props[t]["TEMPC"]["1819"]
            if temp > reference_temp:
                reference_time = t
                break

        start = reference_year - reference_time / 365.25

        print("Simulation directory:", simdir)
        print("Reference time (days):", reference_time)
        print("Simulation start year:", start)

    # plot
    savedir = simdir.joinpath("tstep").joinpath("fumarole")
    makedirs(savedir, exist_ok=True)
    sim_dct: Dict = {}
    for prop_name in prop_names:
        time_ls = []
        name_v: Dict = {}
        for time, _props in props.items():
            time_ls.append(time)
            for name, v in _props[prop_name].items():
                name_v.setdefault(name, []).append(v)
        _dct: Dict = sim_dct.setdefault(prop_name, {})
        _dct.setdefault("time", time_ls)
        _dct.setdefault("name_v", name_v)
        for i, (name, v_ls) in enumerate(name_v.items()):
            fig, ax = plt.subplots()
            ax.plot(time_ls, v_ls)
            figpth = savedir.joinpath(f"{prop_name}_{name}.png")
            fig.savefig(figpth, dpi=200, bbox_inches="tight")
            plt.clf()
            plt.close()
            
    # with obs
    if obs_props is None:
        return
    cmap = mpl.colormaps['viridis']
    name_color: Dict = {}
    name_in_obs = []
    for prop_name, dct in obs_props.items():
        name_in_obs.extend(list(dct.keys()))
    name_in_obs = list(set(name_in_obs))
    fnames = ["A", "B", "1819"]
    for i, name in enumerate(fnames):
        name_color.setdefault(name, cmap(i/len(fnames)))

    for prop_name, fum_dct in obs_props.items():
        isflux = False
        if prop_name == "FLUXK#E":
            isflux = True
        fig, ax = plt.subplots()
        if isflux:
            ax2 = ax.twinx()
            _prepare_ticks(plt, [ax, ax2], inner=True)
        else:
            _prepare_ticks(plt, [ax,], inner=True)
        # obs
        t_tmp = []
        markers = ["o", "^", "s"]
        for i, (name, values) in enumerate(fum_dct.items()):
            if isflux:
                ax2.scatter(values[0], values[1], label=f"OBS: {name}", color=name_color[name], marker=markers[i])
            else:
                ax.scatter(values[0], values[1], label=f"OBS: {name}", color=name_color[name], marker=markers[i])
            t_tmp.extend(values[0]) # time
        # simulation results
        props = sim_dct[prop_name]
        styles = ["dashed", "dotted", "solid", "dashdot"]
        for i, name in enumerate(fnames):
            if isflux:
                name = "Sum"
                name_color.setdefault(name, cmap(0))
            time_ls = [t / 365.25 + start for t in props["time"]]
            ax.plot(time_ls, props["name_v"][name], label=f"SIM: {name}", color=name_color[name], linestyle=styles[i])
            # before start
            if min(t_tmp) <= start:
                tls = np.linspace(min(t_tmp), start, 200)
                vls = np.full(tls.shape, props["name_v"][name][0])
                ax.plot(tls, vls, color=name_color[name], linestyle="dashed")
            if isflux:
                break
        labelsize = 14
        ax.set_xlim(min(t_tmp) - 3.0, min((max(t_tmp) + 30, time_ls[-1])) + 3.0)
        ax.set_xlabel("Year", fontsize=labelsize)
        labelname_map = {"FLUXK#E": "Energy Flux (MW)",
                         "TEMPC": "Temperature (℃)",
                         "COMP1T": "CO$_2$ (Molar Fraction)"
                         }
        ax.set_ylabel(labelname_map[prop_name], fontsize=labelsize)
        if isflux:
            ax2.set_ylabel("Plume Height (m)", fontsize=labelsize)
            ax.legend(bbox_to_anchor=(1.1, 1), loc='upper left',frameon=False)
        else:
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left',frameon=False)
        fig.savefig(savedir.joinpath(f"{prop_name}_withobs.png"), dpi=200, bbox_inches="tight")
        plt.clf()
        plt.close()


def sanity_check(pth, prop_ls: List = ["TEMPC", "PRES", "COMP1T"]):
    cellid_props, srcprops, timetmp = load_sum(pth)
    nxyz = len(DXYZ[0]) * len(DXYZ[1]) * len(DXYZ[2])
    badconds: List = []
    for name in prop_ls:
        _ls = get_v_ls(cellid_props, name)
        _ls = _ls[:nxyz]
        if name == "TEMPC":
            if min(_ls) < 0.0:
                badconds.append(f"min {name} < 0℃: {min(_ls)}")
            if max(_ls) > 1000.0:
                badconds.append(f"max {name} > 1000℃: {max(_ls)}")
        if name == "PRES":
            if min(_ls) < 0.1:
                badconds.append(f"min {name} < 0.1 MPa: {min(_ls)}")
            if max(_ls) > 150.0:
                badconds.append(f"max {name} > 150 MPa: {max(_ls)}")
        if name == "COMP1T":
            if min(_ls) < 0.0:
                badconds.append(f"min {name} < 0: {min(_ls)}")
            if max(_ls) > 1.0:
                badconds.append(f"max {name} > 1: {max(_ls)}")
    print(badconds)
    

def img2mov(imgdir: PathLike, movdir: PathLike= None) -> None:
    imgdir = Path(imgdir)
    if movdir is None:
        movdir = Path(imgdir)
    movdir = Path(movdir)
    idxdct: Dict = {}
    for pth in imgdir.glob('**/*.png'):
        fname = pth.name.replace(".png", "")
        _ls: List = fname.split("_")
        idxdct.setdefault(int(_ls[1]), []).append([float(_ls[0]), pth])
        
    for idx, _ls in idxdct.items():
        time_ls = [_l[0] for _l in _ls]
        pth_ls = [_l[1] for _l in _ls]
        time_ls, pth_ls = zip(*sorted(zip(time_ls, pth_ls)))
        img_ls: List = []
        for j, (time, pth) in enumerate(zip(time_ls, pth_ls)):
            img = cv2.imread(str(pth))
            cv2.putText(img, str(time), (10, 50), cv2.FONT_HERSHEY_PLAIN, 3, (0, 0, 0), 3, 4)
            height, width, layers = img.shape
            if j == 0:
                size = (width, height)
            img_ls.append(img)
        
        codec = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(movdir.joinpath(f"{idx}.mp4")), codec, 30000/1001, size, 1)
        for img in img_ls:
            writer.write(img)
        writer.release()

def progress_time(dirpth):
    fpth_ls = get_fpth_in_timeseries(dirpth)
    simdirs = set()
    simdirs.add(Path(dirpth))
    for pth in fpth_ls:
        if "ITER" in str(pth):
            simdirs.add(Path(pth.parent))
    time = 0.0
    for _dirpth in list(simdirs):
        for i in range(10000, -1, -1):
            fn = str(i).zfill(4)
            fpth = _dirpth.joinpath(f"tmp.{fn}.SUM")
            if fpth.exists():
                time += load_sum(fpth, only_time=True)
                break
    return time

Region = Literal["surface", "conduit", "capvent", "aquifer"]

m_in_surface: Optional[set[int]] = None
m_in_conduit: Optional[set[int]] = None
m_in_capvent: Optional[set[int]] = None
m_in_aquifer: Optional[set[int]] = None

def set_m_in_surface() -> None:
    gx, gy, gz = DXYZ
    nx = len(gx)
    ny = len(gy)
    xc = stack_from_center(gx)
    yc = stack_from_center(gy)
    nxyz = nx * ny * len(gz)
    with open(CACHE_DIR.joinpath("topo_ls"), "rb") as pkf:
        topo_ls, _ = pickle.load(pkf)
    global m_in_surface
    m_in_surface = set()
    for m in range(nxyz):
        i, j, k = calc_ijk(m, nx, ny)
        above_700 = ORIGIN[2]-sum(gz[:k])>=700.0
        isin_center = abs(xc[i])<=2000.0 and abs(yc[j])<=2000.0
        not_in_air = topo_ls[m] not in (IDX_AIR, IDX_LAKE, IDX_SEA)
        if above_700 and isin_center and not_in_air:
            m_in_surface.add(m)

def set_m_in_conduit():
    with open(CACHE_DIR.joinpath("topo_ls"), "rb") as pkf:
        topo_ls, (xc_m, yc_m, zc_m, _, _, _, _,) = pickle.load(pkf)
    with open("./analyze_magnetic_coords/elv_bounds_mufits.pkl", "rb") as pkf:
        elv_bounds_mufits: Dict = pickle.load(pkf)
    topo_ls = generate_simple_vent(topo_ls, xc_m, yc_m, zc_m, elv_bounds_mufits)
    global m_in_conduit
    m_in_conduit = set()
    for m, idx in enumerate(topo_ls):
        if idx == IDX_VENT:
            m_in_conduit.add(m)

def set_m_in_capvent():
    with open(CACHE_DIR.joinpath("topo_ls"), "rb") as pkf:
        topo_ls, (xc_m, yc_m, zc_m, _, _, _, _,) = pickle.load(pkf)
    with open("./analyze_magnetic_coords/elv_bounds_mufits.pkl", "rb") as pkf:
        elv_bounds_mufits: Dict = pickle.load(pkf)
    topo_ls = generate_simple_vent(topo_ls, xc_m, yc_m, zc_m, elv_bounds_mufits)
    with open("./analyse_crator_coords/crator.pkl", "rb") as pkf:
        crator_coords: Polygon = pickle.load(pkf)
    generate_simple_cap(topo_ls, xc_m, yc_m, 700.0, crator_coords)
    global m_in_capvent
    m_in_capvent = set()
    for m, idx in enumerate(topo_ls):
        if idx == IDX_CAPVENT:
            m_in_capvent.add(m)

def set_m_in_aquifer():
    if m_in_capvent is None:
        set_m_in_capvent()
    nx, ny, nz = len(DXYZ[0]), len(DXYZ[1]), len(DXYZ[2])
    global m_in_aquifer
    m_in_aquifer = set()
    for m in range(nx*ny*nz):
        i, j, k = calc_ijk(m, nx, ny)
        if k == nz-1:
            continue
        m_below = calc_m(i,j,k+1,nx,ny)
        if m_below in m_in_capvent:
            m_in_aquifer.add(m)

def clip_surface(v_ls: List[float]) -> List[float]:
    if m_in_surface is None:
        set_m_in_surface()
    v_clipped: List[float] = []
    for m, v in enumerate(v_ls):
        if m in m_in_surface:
            v_clipped.append(v)
    return v_clipped

def clip_conduit(v_ls: List[float]) -> List[float]:
    if m_in_conduit is None:
        set_m_in_conduit()
    v_clipped: List[float] = []
    for m, v in enumerate(v_ls):
        if m in m_in_conduit:
            v_clipped.append(v)
    return v_clipped

def clip_capvent(v_ls: List[float]) -> List[float]:
    if m_in_capvent is None:
        set_m_in_capvent()
    v_clipped: List[float] = []
    for m, v in enumerate(v_ls):
        if m in m_in_capvent:
            v_clipped.append(v)
    return v_clipped

def clip_aquifer(v_ls: List[float]) -> List[float]:
    if m_in_aquifer is None:
        set_m_in_aquifer()
    v_clipped: List[float] = []
    for m, v in enumerate(v_ls):
        if m in m_in_aquifer:
            v_clipped.append(v)
    return v_clipped

def clip_value(v_ls: List[float], region: Region) -> List[float]:
    assert region in ("surface", "conduit", "capvent", "aquifer")
    if region == "surface":
        v_clipped = clip_surface(v_ls)
    if region == "conduit":
        v_clipped = clip_conduit(v_ls)
    if region == "capvent":
        v_clipped = clip_capvent(v_ls)
    if region == "aquifer":
        v_clipped = clip_aquifer(v_ls)
    return v_clipped

def get_regional_timeseries(dirpth: PathLike,
                            regions: List[Region],
                            prop_names: List[str],
                            ) -> Dict[Region, Dict[str, List[Tuple[float, List[float]]]]]:
    sumpth_ls = get_fpth_in_timeseries(dirpth)
    regionnal_timeseries: Dict[Region, Dict[str, List[Tuple[float, List[float]]]]] = {}
    for sumpth in sumpth_ls:
        print(sumpth)
        props = load_snap(sumpth, prop_names)
        for region in regions:
            prop_timeseries: Dict[str, List[Tuple[float, List[float]]]] = regionnal_timeseries.setdefault(region, {})
            for i, prop_name in enumerate(prop_names):
                timeseries = prop_timeseries.setdefault(prop_name, [])
                timeseries.append((props[i][0], clip_value(props[i][1], region)))
    return regionnal_timeseries

def plt_p_k_relation(dirpth: PathLike,):
    # plot pressure and permeability relation in caprock
    sumpth_ls = get_fpth_in_timeseries(dirpth)
    time_ls = []
    xi_ls = []
    p_ls = []
    iterated = False
    time0 = 0.0
    time0_tmp = 0.0
    for sumpth in tqdm(sumpth_ls):
        props = load_snap(sumpth, ["PRES", "TRANFRMT"])
        time = props[0][0]
        if time==0.0 and time0_tmp>0.0:
            iterated = True
            time0 = time0_tmp
        if iterated:
            time += time0
        time0_tmp = time
        time_ls.append(time/365.25+1990.0)
        p_ls.append(mean(clip_value(props[0][1], "capvent")))
        xi_ls.append(mean(clip_value(props[1][1], "capvent")))
    fig, ax1 = plt.subplots()
    ax2 = ax1.twinx()
    _prepare_ticks(plt, axes=[ax1, ax2])
    ax1.plot(time_ls, p_ls, c="#696969")
    ax2.plot(time_ls, xi_ls, c="#a9a9a9", linestyle="dashed")
    savedir = Path(dirpth).joinpath("tstep").joinpath("capvent")
    makedirs(savedir, exist_ok=True)
    fig.savefig(savedir.joinpath("p_k.png"), dpi=200, bbox_inches="tight")
    return

def plt_regional_timeseries(dirpth: PathLike,
                            regions: List[Region],
                            prop_names: List[str]) -> None:
    regionnal_timeseries = get_regional_timeseries(dirpth,
                                                   regions,
                                                   prop_names)
    savedir_parent = Path(dirpth).joinpath("tstep")
    for region, prop_timeseries in regionnal_timeseries.items():
        for prop_name, timeseries in prop_timeseries.items():
            propdir = savedir_parent.joinpath(prop_name)
            makedirs(propdir, exist_ok=True)
            time_ls: List[float] = []
            ave_ls: List[float] = []
            max_ls: List[float] = []
            min_ls: List[float] = []
            iterated = False
            time0 = 0.0
            time0_tmp = 0.0
            for time, v_clipped_ls in timeseries:
                if time==0.0 and time0_tmp>0.0:
                    iterated = True
                    time0 = time0_tmp
                if iterated:
                    time += time0
                time0_tmp = time
                time_ls.append(time/365.25)
                ave_ls.append(mean(v_clipped_ls))
                max_ls.append(max(v_clipped_ls))
                min_ls.append(min(v_clipped_ls))
            fig, ax = plt.subplots()
            _prepare_ticks(plt, axes=[ax])
            ax.plot(time_ls, min_ls, label="Min.")
            ax.plot(time_ls, max_ls, label="Max.")
            ax.plot(time_ls, ave_ls, label="Ave.")
            ax.set_xscale("log")
            ax.set_xlabel("Year")
            ax.set_ylabel(prop_name)
            ax.legend(bbox_to_anchor=(1.05, 1))
            fig.savefig(propdir.joinpath(f"{region}.png"), bbox_inches="tight")
            plt.clf()
            plt.close()
    pass

def time_variation(dirpth: PathLike,
                   prop_names: List[str]):
    dirpth = Path(dirpth)
    sumpth_ls = get_fpth_in_timeseries(dirpth)
    pname_diff: Dict[str, List[List[float], List[float]]] = {}
    time, time0 = 0.0, 0.0
    itern0: str = None
    nx, ny, nz = len(DXYZ[0]), len(DXYZ[1]), len(DXYZ[2])
    nxyz = nx * ny * nz
    v_arr = np.zeros(nxyz)
    for i, dx in enumerate(DXYZ[0]):
        for j, dy in enumerate(DXYZ[1]):
            for k, dz in enumerate(DXYZ[2]):
                m = calc_m(i,j,k,nx,ny)
                v_arr[m] = dx*dy*dz
    for i, sumpth in enumerate(sumpth_ls):
        if i == 0:
            continue
        print(sumpth)
        props0 = load_snap(sumpth_ls[i-1], prop_names)
        props1 = load_snap(sumpth, prop_names)
        timetmp = props1[0][0]
        m = re.search(r"ITER_\d+", str(sumpth.parent))
        if m is not None:
            iterntmp = m.group()
        # fix time
        if m is None:
            time0 = timetmp
            time = timetmp
        elif itern0 is None and m is not None:
            time = time0 + timetmp
            itern0 = iterntmp
        elif itern0 != iterntmp:
            time0 = time
            itern0 = iterntmp
            time = time0 + timetmp
        else:
            time = time0 + timetmp
        for i, pname in enumerate(prop_names):
            ls: List = pname_diff.setdefault(pname, [[],[]])
            ls[0].append(time / 365.25)
            diff = np.array(props1[i][1]) - np.array(props0[i][1])
            pv = np.abs(diff[:nxyz])*v_arr
            ls[1].append(np.abs(pv).sum())
    savedir = dirpth.joinpath("tstep").joinpath("variation")
    makedirs(savedir, exist_ok=True)
    for pname in prop_names:
        ls = pname_diff[pname]
        fig, ax = plt.subplots()
        ax.plot(ls[0], ls[1])
        ax.set_xscale("log")
        fig.savefig(savedir.joinpath(f"{pname}.png"))
        plt.clf()
        plt.close()
    return


def simlation_for_flowplot(sumpth: PathLike,
                           simdir: PathLike,
                           add_props=["FLUXI#E",
                                      "FLUXJ#E",
                                      "FLUXK#E",
                                      "FLUXI#T",
                                      "FLUXJ#T",
                                      "FLUXK#T"]) -> Path:
    # calculate flow field
    sumpth = Path(sumpth)
    simdir = Path(simdir)
    condition = dir_to_condition(simdir.parent.parent)
    props = ["TEMPC", "PRES", "COMP1T"]
    if condition.get("permf_cap", None):
        props.append("TRANFRMT")

    values = load_snap(sumpth, props)

    makedirs(simdir, exist_ok=True)
    refpth = sumpth.parent.joinpath("tmp.RUN")
    tranfrmt_ls = None
    if condition.get("permf_cap", None):
        tranfrmt_ls = values[3][1]
    runpth = simdir.joinpath("tmp.RUN")
    nxyz = len(DXYZ[0])*len(DXYZ[1])*len(DXYZ[2])
    modify_file(refpth,
                runpth,
                values[0][1][:nxyz],
                values[1][1][:nxyz],
                values[2][1][:nxyz],
                tranfrmt_ls,
                tend=0.0,
                add_props=add_props
                )
    # run simulation
    exepth = Path(getcwd()).joinpath("H64.EXE")
    logpth = simdir.joinpath("log.txt")
    print(f"RUN: {runpth}")
    with open(logpth, "w") as outfile:
        outfile.write("")
        p = Popen(f"{exepth} {runpth}", stdout=outfile)
    p.wait()
    outpth = simdir.joinpath("tmp.0000.SUM")
    return outpth

def plt_stream_line(sumpth: PathLike,
                    flux_props: List[str]=["FLUXI#T",
                                           "FLUXJ#T",
                                           "FLUXK#T",],
                    axis="Y",

                                           ) -> None:
    
    assert len(flux_props)==3
    sumpth = Path(sumpth)
    cond_dir = sumpth.parent
    while "ITER" in cond_dir.name:
        cond_dir = cond_dir.parent
    simdir = cond_dir.joinpath("flow").joinpath(str(get_sumpth_time(sumpth)))
    flux_ls = ["FLUXI#T",
               "FLUXJ#T",
               "FLUXK#T",
               "FLUXI#E",
               "FLUXJ#E",
               "FLUXK#E",]
    outpth = simdir.joinpath("tmp.0000.SUM")
    if not outpth.exists():
        simlation_for_flowplot(sumpth, simdir, add_props=flux_ls)

    values = load_snap(outpth, flux_props)
    nxyz = NX*NY*NZ
    total_flux = np.log10(np.sqrt(np.square(np.array(values[flux_ls.index(flux_props[0])][1])) \
                                + np.square(np.array(values[flux_ls.index(flux_props[1])][1])) \
                                + np.square(np.array(values[flux_ls.index(flux_props[2])][1]))))

    plot_values(total_flux.tolist()[:nxyz],
                "Log Total Mass Flux (t/day)",
                simdir,
                axis=axis,
                vmin=-4.0,
                vmax=4.0,
                indexes=[20],
                flux=(values[0][1][:nxyz],
                      values[1][1][:nxyz],
                      values[2][1][:nxyz]),
                xlim=(-750.0, 750.0),
                ylim=None,
                delete_spines=("right", "top", "bottom", "left"),
                show_conduit_boundary=True
                )

def calc_liq500_statistic(sg500_dct: Dict[int, float]) -> Dict[Literal["ave", "min", "max"],
                                                              float]:
    sg500_ls = [sg500_dct[m] for m in sg500_dct]
    return {"ave": 1.0-mean(sg500_ls),
            "min": 1.0-min(sg500_ls),
            "max": 1.0-max(sg500_ls)}

def liq_sat_at500(sumpth: PathLike,) -> Dict[int, float]:
    sumpth = Path(sumpth)
    IDX_SUBSURF = set([IDX_LAND, IDX_VENT, IDX_CAP, IDX_CAPVENT])
    _, sg_ls = load_snap(sumpth, ["SAT#GAS"])[0]
    cache_topo = CACHE_DIR.joinpath("topo_ls")
    assert cache_topo.exists()
    with open(cache_topo, "rb") as pkf:
        topo_ls, _ = pickle.load(pkf)
    z_ls = stack_from_0(DXYZ[2])
    elv_ls = [ORIGIN[2]-z for z in z_ls]
    k500 = np.argmin(np.square(np.array(elv_ls)-500.0))

    sg500_dct: Dict[int, float] = {}
    for i in range(NX):
        for j in range(int(NY*0.5), NY):
            m = calc_m(i,j,k500,NX,NY)
            if topo_ls[m] not in IDX_SUBSURF:
                continue
            if i < NX-1:
                mtmp = calc_m(i+1,j,k500,NX,NY)
                if topo_ls[mtmp] not in IDX_SUBSURF:
                    sg500_dct.setdefault(m, sg_ls[m])
                    continue
            if i > 0:
                mtmp = calc_m(i-1,j,k500,NX,NY)
                if topo_ls[mtmp] not in IDX_SUBSURF:
                    sg500_dct.setdefault(m, sg_ls[m])
                    continue
            if j < NY-1:
                mtmp = calc_m(i,j+1,k500,NX,NY)
                if topo_ls[mtmp] not in IDX_SUBSURF:
                    sg500_dct.setdefault(m, sg_ls[m])
                    continue
            if j > 0:
                mtmp = calc_m(i,j-1,k500,NX,NY)
                if topo_ls[mtmp] not in IDX_SUBSURF:
                    sg500_dct.setdefault(m, sg_ls[m])
                    continue
    
    dct = calc_liq500_statistic(sg500_dct)

    with open(sumpth.parent.joinpath("liq_sat_500m.txt"), "w") as f:
        f.write(f"ave: {dct["ave"]}\n")
        f.write(f"min: {dct["min"]}\n")
        f.write(f"max: {dct["max"]}\n")

    return sg500_dct

def calc_tempe_change_rate(dirpth: PathLike,
                           criteria: Tuple[float,float]=(300.0, 500.0)) -> Dict[str, Dict[Union[float, str], float]]:
    # 温度上昇速度の最大値・最小値・平均
    # 300℃→500℃まで上昇するのにかかった時間
    # 参考速度：７か月で約300℃
    # 1998.7946381949598で174.9267629211131, 1999/5/17で482℃
    global FUMAROLE_IJK
    get_fumarole_ijk()

    dirpth = Path(dirpth)
    fpth_ls = get_fpth_in_timeseries(dirpth)
    time_ls = []
    props_ls: List[Dict[str, float]] = []
    time0, time = 0.0, 0.0
    itern0: str = None
    for fpth in fpth_ls:
        values = load_snap(fpth, ["TEMPC"])
        timetmp = values[0][0]
        m = re.search(r"ITER_\d+", str(fpth.parent))
        if m is not None:
            iterntmp = m.group()
        # fix time
        if m is None:
            time0 = timetmp
            time = timetmp
        elif itern0 is None and m is not None:
            time = time0 + timetmp
            itern0 = iterntmp
        elif itern0 != iterntmp:
            time0 = time
            itern0 = iterntmp
            time = time0 + timetmp
        else:
            time = time0 + timetmp
        time_ls.append(time)
        props_ls.append(get_fumarole_prop(
            values[0][1],
            "TEMPC",
            calc_average=True))

    criteria: Tuple[float, float] = (300.0, 500.0)
    fumarole_times: Dict[str, Dict[Union[float, str], Union[float, Tuple[float, float]]]] = {}
    for time, fumarole_prop in zip(time_ls, props_ls):
        for fname, v in fumarole_prop.items():
            criteria_time: Dict[float, float] = fumarole_times.setdefault(fname, {})
            if v > criteria[0]:
                criteria_time.setdefault(criteria[0], time)
            if v > criteria[1]:
                criteria_time.setdefault(criteria[1], time)
    for fname, criteria_time in fumarole_times.items():
        if len(criteria_time) < 2:
            criteria_time["speed"] = None
            criteria_time["last prop"] = (time_ls[-1]/365.25, props_ls[-1][fname])
        else:
            t0 = criteria_time[criteria[0]]
            t1 = criteria_time[criteria[1]]
            criteria_time["speed"] = (criteria[1]-criteria[0])/(t1-t0)*365.25  # ℃/year
            criteria_time["last prop"] = (time_ls[-1]/365.25, props_ls[-1][fname])
    
    # save in text
    with open(dirpth.joinpath("fumarole_time_temperature.txt"), "w") as f:
        f.write(f"criteria: {criteria[0]}, {criteria[1]}\n")
        for fname, criteria_time in fumarole_times.items():
            time0 = criteria_time.get(criteria[0], "None")
            time1 = criteria_time.get(criteria[1], "None")
            if isinstance(time0, float):
                time0 /= 365.25
            if isinstance(time1, float):
                time1 /= 365.25
            f.write(f"{fname}: {time0}, {time1}, {criteria_time["speed"]} (℃/year), last prop: {criteria_time["last prop"][0]}, {criteria_time["last prop"][1]}\n")

    return fumarole_times

# TODO: 温度の上昇速度計算(定量的な基準で)
# → TODO: 変化点が分かれば、そこを1999/1/1としてプロット（論文用にきれいに直す）
# TODO: 地盤膨張・全磁力計算結果と観測データの比較（平均などで比較したほうがよいか）
# TODO: 計算領域の図 (GMT)

if __name__ == "__main__":
    dirpth_ls = [
        # r"F:\tarumai2\900.0_0.0_1000.0_10.0_1.0_v\unrest\900.0_0.0_35000.0_10.0_1.0_v_d_dyn100000.0_brit_pf2.7",
        # r"F:\tarumai2\900.0_0.0_1000.0_10.0_100000.0_v\unrest\900.0_0.0_35000.0_10.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.0_10000.0_10.0_100000.0_v\unrest\900.0_0.0_35000.0_10.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_1000.0_10.0_100000.0_v\unrest\900.0_0.1_35000.0_10.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.0_1000.0_10.0_1.0_v\unrest\900.0_0.0_30000.0_10.0_1.0_v_d_dyn100000.0_brit_pf2.7",
        # r"F:\tarumai2\900.0_0.0_1000.0_10.0_100000.0_v\unrest\900.0_0.0_15000.0_10.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.0_1000.0_10.0_100000.0_v\unrest\900.0_0.0_20000.0_10.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.0_1000.0_10.0_100000.0_v\unrest\900.0_0.0_25000.0_10.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.0_1000.0_10.0_100000.0_v\unrest\900.0_0.0_30000.0_10.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.0_1000.0_10.0_v\unrest\900.0_0.0_15000.0_10.0_v_d",
        # r"F:\tarumai2\900.0_0.0_1000.0_10.0_v\unrest\900.0_0.0_20000.0_10.0_v_d",
        # r"F:\tarumai2\900.0_0.0_1000.0_10.0_v\unrest\900.0_0.0_25000.0_10.0_v_d",
        # r"F:\tarumai2\900.0_0.0_1000.0_10.0_v\unrest\900.0_0.0_30000.0_10.0_v_d",
        # r"F:\tarumai2\900.0_0.0_1000.0_10.0_v\unrest\900.0_0.0_35000.0_10.0_v_d",
        # r"F:\tarumai2\900.0_0.0_1000.0_10000.0_100000.0_v\unrest\900.0_0.0_15000.0_10000.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.0_1000.0_10000.0_100000.0_v\unrest\900.0_0.0_20000.0_10000.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.0_1000.0_10000.0_100000.0_v\unrest\900.0_0.0_25000.0_10000.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.0_1000.0_10000.0_100000.0_v\unrest\900.0_0.0_30000.0_10000.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.0_1000.0_10000.0_100000.0_v\unrest\900.0_0.0_35000.0_10000.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.0_1000.0_10000.0_v\unrest\900.0_0.0_15000.0_10000.0_v_d",
        # r"F:\tarumai2\900.0_0.0_1000.0_10000.0_v\unrest\900.0_0.0_20000.0_10000.0_v_d",
        # r"F:\tarumai2\900.0_0.0_1000.0_10000.0_v\unrest\900.0_0.0_25000.0_10000.0_v_d",
        # r"F:\tarumai2\900.0_0.0_1000.0_10000.0_v\unrest\900.0_0.0_30000.0_10000.0_v_d",
        # r"F:\tarumai2\900.0_0.0_1000.0_10000.0_v\unrest\900.0_0.0_35000.0_10000.0_v_d",
        # r"F:\tarumai2\900.0_0.0_10000.0_10.0_100000.0_v\unrest\900.0_0.0_15000.0_10.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.0_10000.0_10.0_100000.0_v\unrest\900.0_0.0_20000.0_10.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.0_10000.0_10.0_100000.0_v\unrest\900.0_0.0_25000.0_10.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.0_10000.0_10.0_100000.0_v\unrest\900.0_0.0_30000.0_10.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.0_10000.0_10.0_v\unrest\900.0_0.0_15000.0_10.0_v_d",
        # r"F:\tarumai2\900.0_0.0_10000.0_10.0_v\unrest\900.0_0.0_20000.0_10.0_v_d",
        # r"F:\tarumai2\900.0_0.0_10000.0_10.0_v\unrest\900.0_0.0_25000.0_10.0_v_d",
        # r"F:\tarumai2\900.0_0.0_10000.0_10.0_v\unrest\900.0_0.0_30000.0_10.0_v_d",
        # r"F:\tarumai2\900.0_0.0_10000.0_10.0_v\unrest\900.0_0.0_35000.0_10.0_v_d",
        # r"F:\tarumai2\900.0_0.0_10000.0_10000.0_100000.0_v\unrest\900.0_0.0_15000.0_10000.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.0_10000.0_10000.0_100000.0_v\unrest\900.0_0.0_20000.0_10000.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.0_10000.0_10000.0_100000.0_v\unrest\900.0_0.0_25000.0_10000.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.0_10000.0_10000.0_100000.0_v\unrest\900.0_0.0_30000.0_10000.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.0_10000.0_10000.0_100000.0_v\unrest\900.0_0.0_35000.0_10000.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.0_10000.0_10000.0_v\unrest\900.0_0.0_15000.0_10000.0_v_d",
        # r"F:\tarumai2\900.0_0.0_10000.0_10000.0_v\unrest\900.0_0.0_20000.0_10000.0_v_d",
        # r"F:\tarumai2\900.0_0.0_10000.0_10000.0_v\unrest\900.0_0.0_25000.0_10000.0_v_d",
        # r"F:\tarumai2\900.0_0.0_10000.0_10000.0_v\unrest\900.0_0.0_30000.0_10000.0_v_d",
        # r"F:\tarumai2\900.0_0.0_10000.0_10000.0_v\unrest\900.0_0.0_35000.0_10000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_1000.0_10.0_100000.0_v\unrest\900.0_0.1_15000.0_10.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_1000.0_10.0_100000.0_v\unrest\900.0_0.1_20000.0_10.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_1000.0_10.0_100000.0_v\unrest\900.0_0.1_25000.0_10.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_1000.0_10.0_100000.0_v\unrest\900.0_0.1_30000.0_10.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_1000.0_10.0_v\unrest\900.0_0.1_15000.0_10.0_v_d",
        # r"F:\tarumai2\900.0_0.1_1000.0_10.0_v\unrest\900.0_0.1_20000.0_10.0_v_d",
        # r"F:\tarumai2\900.0_0.1_1000.0_10.0_v\unrest\900.0_0.1_25000.0_10.0_v_d",
        # r"F:\tarumai2\900.0_0.1_1000.0_10.0_v\unrest\900.0_0.1_30000.0_10.0_v_d",
        # r"F:\tarumai2\900.0_0.1_1000.0_10.0_v\unrest\900.0_0.1_35000.0_10.0_v_d",
        # r"F:\tarumai2\900.0_0.1_1000.0_10000.0_100000.0_v\unrest\900.0_0.1_15000.0_10000.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_1000.0_10000.0_100000.0_v\unrest\900.0_0.1_20000.0_10000.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_1000.0_10000.0_100000.0_v\unrest\900.0_0.1_25000.0_10000.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_1000.0_10000.0_100000.0_v\unrest\900.0_0.1_30000.0_10000.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_1000.0_10000.0_100000.0_v\unrest\900.0_0.1_35000.0_10000.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_1000.0_10000.0_v\unrest\900.0_0.1_15000.0_10000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_1000.0_10000.0_v\unrest\900.0_0.1_20000.0_10000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_1000.0_10000.0_v\unrest\900.0_0.1_25000.0_10000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_1000.0_10000.0_v\unrest\900.0_0.1_30000.0_10000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_1000.0_10000.0_v\unrest\900.0_0.1_35000.0_10000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_10000.0_10000.0_100000.0_v\unrest\900.0_0.1_15000.0_10000.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_10000.0_10000.0_100000.0_v\unrest\900.0_0.1_20000.0_10000.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_10000.0_10000.0_100000.0_v\unrest\900.0_0.1_25000.0_10000.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_10000.0_10000.0_100000.0_v\unrest\900.0_0.1_30000.0_10000.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_10000.0_10000.0_100000.0_v\unrest\900.0_0.1_35000.0_10000.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_10000.0_10000.0_v\unrest\900.0_0.1_15000.0_10000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_10000.0_10000.0_v\unrest\900.0_0.1_20000.0_10000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_10000.0_10000.0_v\unrest\900.0_0.1_25000.0_10000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_10000.0_10000.0_v\unrest\900.0_0.1_30000.0_10000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_10000.0_10000.0_v\unrest\900.0_0.1_35000.0_10000.0_v_d",
        # r"F:\tarumai2\900.0_0.0_1000.0_10.0_1.0_v\unrest\900.0_0.0_15000.0_10.0_1.0_v_d_dyn100000.0_brit_pf2.7",
        # r"F:\tarumai2\900.0_0.0_1000.0_10.0_1.0_v\unrest\900.0_0.0_20000.0_10.0_1.0_v_d_dyn100000.0_brit_pf2.7",
        # r"F:\tarumai2\900.0_0.0_1000.0_10.0_1.0_v\unrest\900.0_0.0_25000.0_10.0_1.0_v_d_dyn100000.0_brit_pf2.7",
        # r"F:\tarumai2\900.0_0.0_10000.0_10.0_1.0_v\unrest\900.0_0.0_15000.0_10.0_1.0_v_d_dyn100000.0_brit_pf2.7",
        # r"F:\tarumai2\900.0_0.0_10000.0_10.0_1.0_v\unrest\900.0_0.0_20000.0_10.0_1.0_v_d_dyn100000.0_brit_pf2.7",
        # r"F:\tarumai2\900.0_0.0_10000.0_10.0_1.0_v\unrest\900.0_0.0_25000.0_10.0_1.0_v_d_dyn100000.0_brit_pf2.7",
        # r"F:\tarumai2\900.0_0.0_10000.0_10.0_1.0_v\unrest\900.0_0.0_30000.0_10.0_1.0_v_d_dyn100000.0_brit_pf2.7",
        # r"F:\tarumai2\900.0_0.0_10000.0_10.0_1.0_v\unrest\900.0_0.0_35000.0_10.0_1.0_v_d_dyn100000.0_brit_pf2.7",
        # r"F:\tarumai2\900.0_0.1_1000.0_10000.0_100000.0_v\unrest\900.0_0.1_30000.0_10000.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_1000.0_10000.0_100000.0_v\unrest\900.0_0.1_35000.0_10000.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_1000.0_10000.0_v\unrest\900.0_0.1_15000.0_10000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_1000.0_10000.0_v\unrest\900.0_0.1_20000.0_10000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_1000.0_10000.0_v\unrest\900.0_0.1_25000.0_10000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_1000.0_10000.0_v\unrest\900.0_0.1_30000.0_10000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_1000.0_10000.0_v\unrest\900.0_0.1_35000.0_10000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_10000.0_10.0_1.0_v\unrest\900.0_0.1_20000.0_10.0_1.0_v_d_dyn10000",
        # r"F:\tarumai2\900.0_0.1_10000.0_10.0_1.0_v\unrest\900.0_0.1_25000.0_10.0_1.0_v_d_dyn10000",
        # r"F:\tarumai2\900.0_0.1_10000.0_10.0_1.0_v\unrest\900.0_0.1_30000.0_10.0_1.0_v_d_dyn10000",
        # r"F:\tarumai2\900.0_0.1_10000.0_10.0_1.0_v\unrest\900.0_0.1_35000.0_10.0_1.0_v_d_dyn10000",
        # r"F:\tarumai2\900.0_0.1_10000.0_10000.0_1.0_v\unrest\900.0_0.1_15000.0_10000.0_1.0_v_d_dyn100000.0_brit_pf2.7",
        # r"F:\tarumai2\900.0_0.1_10000.0_10000.0_1.0_v\unrest\900.0_0.1_20000.0_10000.0_1.0_v_d_dyn100000.0_brit_pf2.7",
        # r"F:\tarumai2\900.0_0.1_10000.0_10000.0_1.0_v\unrest\900.0_0.1_25000.0_10000.0_1.0_v_d_dyn100000.0_brit_pf2.7",
        # r"F:\tarumai2\900.0_0.1_10000.0_10000.0_1.0_v\unrest\900.0_0.1_30000.0_10000.0_1.0_v_d_dyn100000.0_brit_pf2.7",
        # r"F:\tarumai2\900.0_0.1_10000.0_10000.0_1.0_v\unrest\900.0_0.1_35000.0_10000.0_1.0_v_d_dyn100000.0_brit_pf2.7"
        # r"F:\tarumai2\900.0_0.1_10000.0_10000.0_100000.0_v\unrest\900.0_0.1_15000.0_10000.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_10000.0_10000.0_100000.0_v\unrest\900.0_0.1_20000.0_10000.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_10000.0_10000.0_100000.0_v\unrest\900.0_0.1_25000.0_10000.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_10000.0_10000.0_100000.0_v\unrest\900.0_0.1_30000.0_10000.0_100000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_10000.0_10000.0_v\unrest\900.0_0.1_15000.0_10000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_10000.0_10000.0_v\unrest\900.0_0.1_20000.0_10000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_10000.0_10000.0_v\unrest\900.0_0.1_25000.0_10000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_10000.0_10000.0_v\unrest\900.0_0.1_30000.0_10000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_10000.0_10000.0_v\unrest\900.0_0.1_35000.0_10000.0_v_d",
        # r"F:\tarumai2\900.0_0.1_10000.0_10.0_1.0_v\unrest\900.0_0.1_15000.0_10.0_1.0_v_d_dyn100000.0_brit_pf2.7",
        # r"F:\tarumai2\900.0_0.1_10000.0_10.0_1.0_v\unrest\900.0_0.1_20000.0_10.0_1.0_v_d_dyn100000.0_brit_pf2.7",
        # r"F:\tarumai2\900.0_0.1_10000.0_10.0_1.0_v\unrest\900.0_0.1_25000.0_10.0_1.0_v_d_dyn100000.0_brit_pf2.7",
        # r"F:\tarumai2\900.0_0.1_10000.0_10.0_1.0_v\unrest\900.0_0.1_30000.0_10.0_1.0_v_d_dyn100000.0_brit_pf2.7",
        # r"F:\tarumai2\900.0_0.1_10000.0_10.0_1.0_v\unrest\900.0_0.1_35000.0_10.0_1.0_v_d_dyn100000.0_brit_pf2.7",
        # r"F:\tarumai2\900.0_0.0_10000.0_10.0_1.0_v\unrest\900.0_0.0_20000.0_10.0_1.0_v_d_dyn100000.0_brit_pf2.7",
        # r"F:\tarumai2\900.0_0.0_10000.0_10000.0_1.0_v\unrest\900.0_0.0_15000.0_10000.0_1.0_v_d_dyn100000.0_brit_pf2.7",
        # r"F:\tarumai2\900.0_0.0_10000.0_10000.0_1.0_v\unrest\900.0_0.0_20000.0_10000.0_1.0_v_d_dyn100000.0_brit_pf2.7",
        # r"F:\tarumai2\900.0_0.0_10000.0_10000.0_1.0_v\unrest\900.0_0.0_25000.0_10000.0_1.0_v_d_dyn100000.0_brit_pf2.7",
        # r"F:\tarumai2\900.0_0.0_10000.0_10000.0_1.0_v\unrest\900.0_0.0_30000.0_10000.0_1.0_v_d_dyn100000.0_brit_pf2.7",
        # r"F:\tarumai2\900.0_0.1_10000.0_10.0_1.0_v\unrest\900.0_0.1_15000.0_10.0_1.0_v_d_dyn100000.0_brit_pf2.7",
        # r"F:\tarumai2\900.0_0.1_10000.0_10.0_1.0_v\unrest\900.0_0.1_20000.0_10.0_1.0_v_d_dyn100000.0_brit_pf2.7",
        # r"F:\tarumai2\900.0_0.1_10000.0_10.0_1.0_v\unrest\900.0_0.1_25000.0_10.0_1.0_v_d_dyn100000.0_brit_pf2.7",
        # r"F:\tarumai2\900.0_0.1_10000.0_10.0_1.0_v\unrest\900.0_0.1_30000.0_10.0_1.0_v_d_dyn100000.0_brit_pf2.7",
        # r"F:\tarumai2\900.0_0.1_10000.0_10.0_1.0_v\unrest\900.0_0.1_35000.0_10.0_1.0_v_d_dyn100000.0_brit_pf2.7",
        # r"F:\tarumai2\900.0_0.1_10000.0_10000.0_1.0_v\unrest\900.0_0.1_15000.0_10000.0_1.0_v_d_dyn100000.0_brit_pf2.7",
        # r"F:\tarumai2\900.0_0.1_10000.0_10000.0_1.0_v\unrest\900.0_0.1_20000.0_10000.0_1.0_v_d_dyn100000.0_brit_pf2.7",
        # r"F:\tarumai2\900.0_0.1_10000.0_10000.0_1.0_v\unrest\900.0_0.1_25000.0_10000.0_1.0_v_d_dyn100000.0_brit_pf2.7",
        # r"F:\tarumai2\900.0_0.1_10000.0_10000.0_1.0_v\unrest\900.0_0.1_30000.0_10000.0_1.0_v_d_dyn100000.0_brit_pf2.7",
        # r"F:\tarumai2\900.0_0.1_10000.0_10000.0_1.0_v\unrest\900.0_0.1_35000.0_10000.0_1.0_v_d_dyn100000.0_brit_pf2.7",
        ]
    for dirpth in dirpth_ls:
        plot_fumarole_props_foreach_tstep(dirpth,
                                          cache_fpth=r"F:\tarumai2\summary\unrest\condition_fumarole_times.pkl",
                                          reference_year=1999.0)
    
    # plot_fumarole_props_foreach_tstep(r"F:\tarumai2\900.0_0.1_1000.0_10.0_100000.0_v\unrest\900.0_0.1_35000.0_10.0_100000.0_v_d",
    #                                   cache_fpth=r"F:\tarumai2\summary\unrest\condition_fumarole_times.pkl",
    #                                                                             reference_year=1999.0)
    pass
