"""问题三通信库：链路预算与视距（link、los）、航段通信可用性空间库（library）、中继站与中继架次（stations）、
运输架次的盲区时间窗与通信保障记录（windows）。接口约定见 docs/design/Q2-Q4_接口约定.md 第 2 节。"""
from .library import CommLibrary, Observer, ObserverLib, build_observer_lib, gateway_observer
from .link import link_ok, link_specs
from .stations import (
    RelayProfile,
    Station,
    backhaul,
    build_relay_sortie,
    candidate_stations,
    relay_profile,
    select_stations,
    station_at,
    station_from_info,
)
from .windows import BlindWindow, get_library, sortie_comm_status, template_windows, windows_feasible

__all__ = ["BlindWindow", "CommLibrary", "Observer", "ObserverLib", "RelayProfile", "Station", "backhaul",
           "build_observer_lib", "build_relay_sortie", "candidate_stations", "gateway_observer", "get_library",
           "link_ok", "link_specs", "relay_profile", "select_stations", "sortie_comm_status", "station_at",
           "station_from_info", "template_windows", "windows_feasible"]
