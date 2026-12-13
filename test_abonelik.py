import os
import uuid

import pandas as pd
import pytest
from starlette.testclient import TestClient
from starlette.applications import Starlette
import db
from nobet_core import now_tr
from nobet_abonelik import change_feed, routes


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
    def link(pin):
        return "/takvim/"+change_feed(owner,"Ali",pin)+".ics"
    settings("abc")
    db.create_share_link(owner,0,0)
    save(1)
    assert not change_feed(owner,"Ali","wrong")
    url = link("abc")
    with TestClient(Starlette(routes=routes)) as client:
        assert client.get(url).status_code == 200
        assert "VEVENT" not in client.get(url).text
        assert db.set_month_published(owner,y,m,True)
        old = client.get(url)
        assert old.headers["content-type"].startswith("text/calendar")
        assert "Ece" not in old.text and "Ali" not in old.text and "SUMMARY:Nöbet — AYB" in old.text
        assert old.text.count("BEGIN:VEVENT") == 1
        save(2)
        assert old.text == client.get(url).text
        assert db.set_month_published(owner,y,m,True)
        assert f"DTSTART;VALUE=DATE:{y}{m:02}02" in client.get(url).text
        assert db.set_month_published(owner,y,m,False)
        assert "VEVENT" not in client.get(url).text
        new = link("abc")
        assert client.get(url).status_code == 404
        assert client.get(new).status_code == 200
        assert change_feed(owner,"Ali","abc",revoke=True)
        assert client.get(new).status_code == 404
        new = link("abc")
        settings("def")
        assert client.get(new).status_code == 404
        newest = link("def")
        db.delete_all_share_links(owner)
        assert client.get(newest).status_code == 404
