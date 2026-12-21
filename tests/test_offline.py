"""La interfaz web debe cargar sin internet: todos sus archivos salen de static/."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HTML = (ROOT / 'templates' / 'index.html').read_text(encoding='utf-8')
RESOURCES = re.findall(r'(?:src|href)="([^"]+)"', HTML)


def test_index_only_loads_existing_local_files():
    assert RESOURCES
    for url in RESOURCES:
        assert url.startswith('/static/'), f"{url} necesita internet"
        path = ROOT / url.lstrip('/')
        assert path.is_file() and path.stat().st_size > 0, f"Falta {url}"
