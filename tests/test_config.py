"""PROJECT_ROOT must not depend on the working directory (SPEC R7)."""

import importlib
import os
from pathlib import Path


def test_project_root_is_repo_root_from_any_working_directory(tmp_path):
    previous = Path.cwd()
    os.chdir(tmp_path)
    try:
        import favorita.config as config

        config = importlib.reload(config)
        assert (config.PROJECT_ROOT / "pyproject.toml").is_file()
        assert (config.PROJECT_ROOT / "src" / "favorita").is_dir()
        assert config.DATA_DIR == config.PROJECT_ROOT / "data"
    finally:
        os.chdir(previous)
