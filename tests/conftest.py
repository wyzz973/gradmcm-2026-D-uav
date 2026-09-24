import pytest

from uavr.io.dataset import load_scenario
from uavr.physics.arcs import get_arcs


@pytest.fixture(scope="session")
def scn():
    return load_scenario()


@pytest.fixture(scope="session")
def arcs(scn):
    return get_arcs(scn)
