from pathlib import Path
from src.cli import fixture
def test_fixture_cli(tmp_path:Path):
    out=fixture(tmp_path/'run'); assert (out/'articles.sqlite').exists() and (out/'metrics.json').exists()
