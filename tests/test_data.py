"""数据层：清洗结果的关键不变量。"""
import pandas as pd

from uavr.config import get_paths


def _read(name):
    return pd.read_csv(get_paths().processed / name, encoding="utf-8-sig")


def test_no_failed_checks():
    df = _read("data_checks.csv")
    assert (df.status != "FAIL").all()


def test_demand_totals(scn):
    assert len(scn.boxes) == 80
    assert sum(b.weight_kg for b in scn.boxes.values()) == 758
    assert abs(sum(b.volume_m3 for b in scn.boxes.values()) - 2.011) < 1e-9


def test_hard_deadlines(scn):
    hard = [b for b in scn.boxes.values() if b.hard_deadline_s is not None]
    assert len(hard) == 31
    assert sum(b.hard_deadline_s == 3600 for b in hard) == 17
    # 医疗且首批、首批截止更早 → 取首批截止
    assert scn.boxes["S012-MED-01"].hard_deadline_s == 3600
    assert scn.boxes["S014-MED-01"].hard_deadline_s == 3600
    assert scn.boxes["S001-MED-02"].hard_deadline_s == 3600 and not scn.boxes["S001-MED-02"].is_first


def test_fleet(scn):
    assert [d.type_id for d in scn.drones].count("A") == 4
    assert {t: dt.n_batteries for t, dt in scn.drone_types.items()} == {"A": 6, "B": 4, "C": 4}
    assert len(scn.relays) == 2 and len(scn.modules) == 6


def test_link_budget_values(scn):
    L = {k: v.l_max_db for k, v in scn.comm.links.items()}
    assert L == {"UAV-G01": 122.0, "UAV-RELAY_ACCESS": 116.0, "RELAY_BACKHAUL-G01": 126.0}


def test_op_altitudes(scn):
    assert scn.depot.op_alt_m == scn.depot.elev_m == 127.7
    for a in scn.area_ids:
        n = scn.nodes[a]
        assert abs(n.op_alt_m - (n.elev_m + 30)) < 1e-9
    assert abs(scn.gateway_alt_m - 147.7) < 1e-9
