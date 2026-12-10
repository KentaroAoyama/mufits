# 論文描画用の図・データをまとめるための関数
from typing import Dict, Union
from pathlib import Path
from os import makedirs

import pickle

from constants import OUTDIR
from utils import get_fpth_in_timeseries
from monitor import (plt_stream_line,
                     get_latest_fumarole_prop,
                     calc_liq500_statistic,
                     liq_sat_at500,
                     calc_tempe_change_rate,
                     plot_sum_foreach_tstep)

# 準定常の最後・Unrestシナリオの最後・浸透率動的変化シナリオで浸透率に大きな変化がある時点・浸透率固定

def plt_static_last():
    dirpth_ls = [
        r"F:\tarumai2\900.0_0.0_100.0_10.0_1.0_v",
        r"F:\tarumai2\900.0_0.0_100.0_10.0_100000.0_v",
        r"F:\tarumai2\900.0_0.0_100.0_10.0_v",
        r"F:\tarumai2\900.0_0.0_100.0_10000.0_1.0_v",
        r"F:\tarumai2\900.0_0.0_100.0_10000.0_100000.0_v",
        r"F:\tarumai2\900.0_0.0_100.0_10000.0_v",
        r"F:\tarumai2\900.0_0.0_1000.0_10.0_1.0_v",
        r"F:\tarumai2\900.0_0.0_1000.0_10.0_100000.0_v",
        r"F:\tarumai2\900.0_0.0_1000.0_10.0_v",
        r"F:\tarumai2\900.0_0.0_1000.0_10000.0_1.0_v",
        r"F:\tarumai2\900.0_0.0_1000.0_10000.0_100000.0_v",
        r"F:\tarumai2\900.0_0.0_1000.0_10000.0_v",
        r"F:\tarumai2\900.0_0.0_10000.0_10.0_1.0_v",
        r"F:\tarumai2\900.0_0.0_10000.0_10.0_100000.0_v",
        r"F:\tarumai2\900.0_0.0_10000.0_10.0_v",
        r"F:\tarumai2\900.0_0.0_10000.0_10000.0_1.0_v",
        r"F:\tarumai2\900.0_0.0_10000.0_10000.0_100000.0_v",
        r"F:\tarumai2\900.0_0.0_10000.0_10000.0_v",
        r"F:\tarumai2\900.0_0.1_100.0_10.0_1.0_v",
        r"F:\tarumai2\900.0_0.1_100.0_10.0_100000.0_v",
        r"F:\tarumai2\900.0_0.1_100.0_10.0_v",
        r"F:\tarumai2\900.0_0.1_100.0_10000.0_1.0_v",
        r"F:\tarumai2\900.0_0.1_100.0_10000.0_100000.0_v",
        r"F:\tarumai2\900.0_0.1_100.0_10000.0_v",
        r"F:\tarumai2\900.0_0.1_1000.0_10.0_1.0_v",
        r"F:\tarumai2\900.0_0.1_1000.0_10.0_100000.0_v",
        r"F:\tarumai2\900.0_0.1_1000.0_10.0_v",
        r"F:\tarumai2\900.0_0.1_1000.0_10000.0_1.0_v",
        r"F:\tarumai2\900.0_0.1_1000.0_10000.0_100000.0_v",
        r"F:\tarumai2\900.0_0.1_1000.0_10000.0_v",
        r"F:\tarumai2\900.0_0.1_10000.0_10.0_1.0_v",
        r"F:\tarumai2\900.0_0.1_10000.0_10.0_100000.0_v",
        r"F:\tarumai2\900.0_0.1_10000.0_10.0_v",
        r"F:\tarumai2\900.0_0.1_10000.0_10000.0_1.0_v",
        r"F:\tarumai2\900.0_0.1_10000.0_10000.0_100000.0_v",
        r"F:\tarumai2\900.0_0.1_10000.0_10000.0_v"
                 ]
    dirpth_latest_fumarole: Dict[Path, Dict[str, Dict[str, float]]] = {}
    dirpth_liq500_statistic: Dict[Path, Dict[str, float]] = {}
    for dirpth in dirpth_ls:
        dirpth = Path(dirpth)
        fpth_ls = get_fpth_in_timeseries(dirpth)
        plt_stream_line(fpth_ls[-1],
                        flux_props=["FLUXI#T",
                                    "FLUXJ#T",
                                    "FLUXK#T",
                                    ],
                        axis="Y",
                        )
        dirpth_latest_fumarole.setdefault(dirpth, {})
        for prop_name in ("TEMPC", "COMP1T", "FLUXK#E"):
            dirpth_latest_fumarole.setdefault(prop_name,
                                              get_latest_fumarole_prop(dirpth,
                                                                       prop_name,
                                                                       calc_average=True))
        sg500_dct = liq_sat_at500(fpth_ls[-1])
        dirpth_liq500_statistic.setdefault(dirpth, calc_liq500_statistic(sg500_dct))

    # save as pickle object
    outdir = Path(OUTDIR)
    savedir = outdir.joinpath("summary").joinpath("quasi-stationary")
    makedirs(savedir, exist_ok=True)
    with open(savedir.joinpath("dirpth_latest_fumarole.pkl"), "wb") as pkf:
        pickle.dump(dirpth_latest_fumarole, pkf, pickle.HIGHEST_PROTOCOL)
    with open(savedir.joinpath("dirpth_liq500_statistic.pkl"), "wb") as pkf:
        pickle.dump(dirpth_liq500_statistic, pkf, pickle.HIGHEST_PROTOCOL)

    return dirpth_latest_fumarole, dirpth_liq500_statistic

unrest_dirs = [
    # r"F:\tarumai2\900.0_0.0_1000.0_10.0_100000.0_v\unrest\900.0_0.0_15000.0_10.0_100000.0_v_d",
    # r"F:\tarumai2\900.0_0.0_1000.0_10.0_100000.0_v\unrest\900.0_0.0_20000.0_10.0_100000.0_v_d",
    # r"F:\tarumai2\900.0_0.0_1000.0_10.0_100000.0_v\unrest\900.0_0.0_25000.0_10.0_100000.0_v_d",
    # r"F:\tarumai2\900.0_0.0_1000.0_10.0_100000.0_v\unrest\900.0_0.0_30000.0_10.0_100000.0_v_d",
    # r"F:\tarumai2\900.0_0.0_1000.0_10.0_100000.0_v\unrest\900.0_0.0_35000.0_10.0_100000.0_v_d",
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
    # r"F:\tarumai2\900.0_0.0_10000.0_10.0_100000.0_v\unrest\900.0_0.0_35000.0_10.0_100000.0_v_d",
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
    # r"F:\tarumai2\900.0_0.1_1000.0_10.0_100000.0_v\unrest\900.0_0.1_35000.0_10.0_100000.0_v_d",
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
]
def get_tempe_speed() -> None:
    dirpth_liq500_statistic: Dict[Path, Dict[str, float]] = {}
    dirpth_fumarole_times: Dict[Path, Dict[str, Dict[Union[float, str], float]]] = {}
    for dirpth in unrest_dirs:
        dirpth = Path(dirpth)
        fpth_ls = get_fpth_in_timeseries(dirpth)
        plt_stream_line(fpth_ls[-1],
                        flux_props=["FLUXI#T",
                                    "FLUXJ#T",
                                    "FLUXK#T",
                                    ],
                        axis="Y",
                        )
        sg500_dct = liq_sat_at500(fpth_ls[-1])
        dirpth_liq500_statistic.setdefault(dirpth, calc_liq500_statistic(sg500_dct))
        fumarole_times = calc_tempe_change_rate(dirpth, criteria=(300.0, 500.0))
        dirpth_fumarole_times.setdefault(dirpth, fumarole_times)
    
    # save as pickle object
    outdir = Path(OUTDIR)
    savedir = outdir.joinpath("summary").joinpath("unrest")
    makedirs(savedir, exist_ok=True)
    with open(savedir.joinpath("dirpth_fumarole_times.pkl"), "wb") as pkf:
        pickle.dump(dirpth_fumarole_times, pkf, pickle.HIGHEST_PROTOCOL)

    with open(savedir.joinpath("dirpth_liq500_statistic.pkl"), "wb") as pkf:
        pickle.dump(dirpth_liq500_statistic, pkf, pickle.HIGHEST_PROTOCOL)

    return dirpth_fumarole_times, dirpth_liq500_statistic

def plt_unrest_cs():
    for dirpth in unrest_dirs:
        print(dirpth)
        plot_sum_foreach_tstep(dirpth,
                               ("Y",),
                               ["TEMPC",
                                "SAT#GAS",
                                "PRES",
                                "COMP1T",],
                                ([20,],),
                                False,
                                ((0.0, 500.0), 
                                 (0.0, 1.0), 
                                 (0.0, 15.0),
                                 (0.0, 0.1),),
                                 xlim=(-2000.0,2000.0)
                                )
    return


if __name__ == "__main__":
    pass