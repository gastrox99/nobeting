from test_bozuk_kayit import _app, _stop


def test_yayin_engeli_tek_yerde_esnek_hedeften_once():
    at, patches = _app(lambda *a, **k: None, lambda *a, **k: True)
    try:
        at.run()
        frame = at.session_state["schedule_bool"]
        frame.iat[0, 0] = True
        at.session_state["work_rules"] = {frame.index[0]: {"soft_half": 2}}
        at.run()
        assert not at.exception
        assert at.button(key="listeyi_yayinla").disabled
        labels = [e.label for e in at.expander]
        hard = next(i for i, label in enumerate(labels) if label.startswith("Yayın engelleri"))
        assert hard < next(i for i, label in enumerate(labels) if "sapma" in label)
        assert sum("Eksik nöbetçi" in w.value for w in at.warning) == 1
        assert not any("görev yerleri atamalarla uyuşmuyor" in t.value for t in [*at.text, *at.warning, *at.error])
        assert any("#liste-kontrol" in e.value for e in at.error)
        assert any("#liste-duzenle" in m.value for m in at.markdown)
        # Hatalı atama ayrıca görünmeli. Eksik gün uyarısı onun yerini tutmaz.
        row = at.session_state["cached_rows_liste"][0]
        role = next(k for k, v in row.items() if v == frame.index[0])
        row[role] = frame.index[1]
        at.run()
        assert not at.exception and at.button(key="listeyi_yayinla").disabled
        assert any("1. gün görev yerleri atamalarla uyuşmuyor" in w.value for w in at.warning)
    finally:
        _stop(patches)
