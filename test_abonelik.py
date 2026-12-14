import os
import uuid

import pandas as pd
import pytest
from starlette.testclient import TestClient
from starlette.applications import Starlette
import db
from nobet_core import now_tr
from nobet_abonelik import routes
import nobet_abonelik as feed


@pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="PostgreSQL gerekli")
def test_calendar(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", os.environ["TEST_DATABASE_URL"])
    assert db.init_db()
    owner = uuid.uuid4().hex
    y, m = now_tr().year, now_tr().month
    team = ["Ali", "Ece"]
    def save(d):
        f = pd.DataFrame([[d==1,d==2],[False,True]], index=team, columns=["1 Pzt","2 Sal"])
        assert db.save_schedule(f"Otomatik_{y}_{m:02d}", y, m, team, f,
            rows_liste=[{"Tarih":f"{d:02}.{m:02}.{y}", "AYB":"Ali","GYB":"Ece"}],
            owner=owner, expected_version=db.FORCE)
    def settings(pin):
        assert db.save_app_settings({"team":"Ali, Ece","share_pins":{"Ali":pin}},owner,expected_version=db.FORCE)
    def link(name="Ali"):
        token, number = feed.create_feed(owner, name, share)
        return "/takvim/"+token+".ics", number
    settings("abc")
    share = db.create_share_link(owner,0,0)
    save(1)
    assert not feed.create_feed(owner,"Ali","wrong")
    assert not feed.create_feed(owner,"Dışarı",share)
    url, first = link()
    other, _ = link("Ece")
    assert db.init_db()
    with TestClient(Starlette(routes=routes)) as client:
        assert client.get(url).status_code == 200
        assert "VEVENT" not in client.get(url).text
        assert db.set_month_published(owner,y,m,True)
        old = client.get(url)
        assert old.headers["content-type"].startswith("text/calendar")
        assert "Ece" not in old.text and "Ali" not in old.text and "SUMMARY:Nöbet (AYB)" in old.text
        assert old.text.count("BEGIN:VEVENT") == 1
        save(2)
        assert old.text == client.get(url).text
        assert db.set_month_published(owner,y,m,True)
        assert f"DTSTART;VALUE=DATE:{y}{m:02}02" in client.get(url).text
        assert db.set_month_published(owner,y,m,False)
        assert "VEVENT" not in client.get(url).text
        new, second = link()
        assert first != second
        assert client.get(url).status_code == client.get(other).status_code == 200
        assert client.get(new).status_code == 200
        for pin in ("", None, "wrong"):
            assert not feed.manage_feeds(owner,"Ali",pin)
            assert not feed.manage_feeds(owner,"Ali",pin,second)
        assert not feed.manage_feeds(owner,"Ece","",first)
        assert feed.manage_feeds(owner,"Ali","abc") == [second, first]
        assert feed.manage_feeds(owner,"Ali","abc",second)
        assert client.get(new).status_code == 404
        assert client.get(url).status_code == 200
        settings("def")
        assert client.get(url).status_code == 404
        newest, _ = link()
        db.delete_all_share_links(owner)
        assert client.get(newest).status_code == 404


def test_ornek_ve_baglanti_kontrolu(monkeypatch):
    import httpx
    import nobet_abonelik as feed
    with TestClient(Starlette(routes=routes)) as client:
        sample = client.get("/takvim/ornek.ics")
        assert "SUMMARY:Nöbet (Örnek)" in sample.text
        assert client.get("/takvim/kontrol.ics").status_code == 404
    calls = []
    def get(url, **options):
        calls.append(url)
        assert options["follow_redirects"] is False
        return sample if "/~/+/" in url else httpx.Response(200, text="<html>")
    monkeypatch.setattr(httpx, "get", get)
    for base in [feed.CLOUD, feed.CLOUD + "/~/+/"]:
        assert feed.subscription_base(base) == feed.CLOUD + "/~/+"
    assert calls == [feed.CLOUD + "/~/+/takvim/ornek.ics"] * 2
    monkeypatch.setattr(httpx, "get", lambda *a, **k: httpx.Response(200, text="<html>"))
    assert feed.subscription_base(feed.CLOUD) is None
    assert feed.subscription_base("http://localhost:8501") == "http://localhost:8501"


def test_abonelikte_gorev_yeri_ve_bos_gun(monkeypatch):
    import json
    import nobet_abonelik as feed
    rows = [{"Tarih": "01.12.2026", "AYB 1": "Ece", "AYB 2": "Ali"},
            {"Tarih": "02.12.2026", "Çocuk Acil": "Ali"}]
    record = ("Ali", feed._hash("link:pin"), "link",
              json.dumps({"team": "Ali, Ece", "share_pins": {"Ali": "pin"}}),
              2026, 12, "20261201T000000Z", [["Ali", str(i), True] for i in (1, 2, 3)], json.dumps(rows))
    monkeypatch.setattr(db, "_metadata", lambda *a: [record])
    data = feed._calendar("test")
    assert [s for s in data.splitlines() if s.startswith("SUMMARY:")] == [
        "SUMMARY:Nöbet (AYB)", "SUMMARY:Nöbet (Çocuk Acil)", "SUMMARY:Nöbet"]
    assert "Ece" not in data


def test_cloud_subscription_when_module_flag_is_stale(monkeypatch):
    """Yeniden yüklemede modül bayrağı sıfırlansa da Cloud rotası çalışabilir."""
    from streamlit.testing.v1 import AppTest
    import nobet_abonelik as feed
    import nobet_disa_aktar as export

    monkeypatch.setattr(feed, "active", False)
    monkeypatch.setattr(export, "app_base_url", lambda: feed.CLOUD)
    monkeypatch.setattr(feed, "subscription_base", lambda base: base + "/~/+")
    calls = []
    def create(*args, **kwargs):
        calls.append((args, kwargs))
        return "deneme", 42
    monkeypatch.setattr(feed, "create_feed", create)
    app = AppTest.from_string("""
from nobet_paylasim import render_subscription
render_subscription("test", "Ada", "digest")
""").run()
    assert not app.exception
    assert any(w.label == "Takvim aboneliği" for w in app.toggle)
    app.toggle[0].set_value(True).run()
    app.button[0].click().run()
    assert len(calls) == 1 and app.code[0].value == feed.CLOUD + "/~/+/takvim/deneme.ics"
    monkeypatch.setattr(feed, "subscription_base", lambda base: None)
    app.button[0].click().run()
    assert len(calls) == 1 and app.error
