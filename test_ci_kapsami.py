"""CI kapsamı: her tarayıcı testi dosyası "Testler" iş akışında bir gruba yazılı olmalı.

testler.yml tarayıcı testlerini elle gruplar; listeye eklenmeyen yeni bir
test_browser_*.py dosyası CI'da hiç çalışmazdı (inceleme R7, MIM-8).
"""
from pathlib import Path


def test_her_tarayici_testi_ci_grubunda():
    here = Path(__file__).parent
    workflow = (here / ".github" / "workflows" / "testler.yml").read_text(encoding="utf-8")
    missing = [p.name for p in sorted(here.glob("test_browser_*.py")) if p.name not in workflow]
    assert not missing, f"testler.yml tarayıcı gruplarına eklenmemiş: {missing}"
