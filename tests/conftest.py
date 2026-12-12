from __future__ import annotations

import pytest

from media_entity_linker.dataset import Dataset, write_dataset
from media_entity_linker.kb import LinkLog
from media_entity_linker.nil import calibrate
from media_entity_linker.pipeline import Linker
from media_entity_linker.synth import generate


@pytest.fixture(scope="session")
def generated():
    return generate()


@pytest.fixture(scope="session")
def dataset(generated):
    return Dataset(generated.kb, LinkLog(generated.link_rows), generated.articles)


@pytest.fixture(scope="session")
def calibrated(dataset):
    linker = Linker(dataset.kb, dataset.link_log)
    return linker, calibrate(linker, dataset.train, dataset.dev, 0.02)


@pytest.fixture(scope="session")
def linker(calibrated):
    return calibrated[0]


@pytest.fixture(scope="session")
def data_dir(generated, tmp_path_factory):
    path = tmp_path_factory.mktemp("data")
    write_dataset(path, generated.kb, generated.link_rows, generated.articles)
    return path
