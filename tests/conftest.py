"""Install into an isolated PCC site shared by the consumer checks."""

from pathlib import Path

import pytest

from pcc.package.install import install_package

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def package_site(tmp_path_factory):
    work = tmp_path_factory.mktemp("install")
    site = work / "site"
    result = install_package(
        str(ROOT), target_dir=site, cache_dir=work / "cache", build_source=True,
    )
    assert result["ok"], result
    assert result["name"] == "pcc-llm"
    assert result["build_report"]["reason"] == "declarative_python_source"
    assert (site / "pcc_llm" / "engine.py").is_file()
    return site


@pytest.fixture(scope="session")
def model_files():
    # Only selected model tests read and hash the files. Never download in pytest.
    from scripts.llama2c_models import model_files as pinned_files

    files, reason = pinned_files()
    if files is None:
        pytest.fail(reason)
    return files
