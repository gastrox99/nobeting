from test_bozuk_kayit import _app, _stop


def test_yayin_engeli_tek_yerde_kisayolsuz():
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
        assert labels[hard] and not any("sapma" in label for label in labels)
        assert sum("Eksik nöbetçi" in w.value for w in at.warning) == 1
        assert not any("görev yerleri atamalarla uyuşmuyor" in t.value for t in [*at.text, *at.warning, *at.error])
        assert any("#liste-kontrol" in e.value for e in at.error)
        assert not any("#liste-duzenle" in m.value or "#liste-ayarlari" in m.value for m in at.markdown)
        # Hatalı atama ayrıca görünmeli. Eksik gün uyarısı onun yerini tutmaz.
        row = at.session_state["cached_rows_liste"][0]
        role = next(k for k, v in row.items() if v == frame.index[0])
        row[role] = frame.index[1]
        at.run()
        assert not at.exception and at.button(key="listeyi_yayinla").disabled
        assert any("1. gün görev yerleri atamalarla uyuşmuyor" in w.value for w in at.warning)
    finally:
        _stop(patches)


def test_iki_gunu_nobetcileri_degistirmeden_esitle_ve_yayinla():
    published = []
    at, patches = _app(lambda *a, **k: None, lambda *a, **k: True,
                       team="Ali, Ayşe, Can, Deniz, Ece, Ela, Oya, Cem",
                       set_month_published=lambda *a, **k: published.append(a) or True)
    try:
        at.session_state["ay_val"] = 12
        at.run()
        frame = at.session_state["schedule_bool"]
        for i in range(len(frame.columns)):
            frame.iloc[2*(i%4):2*(i%4)+2, i] = True
        expected = frame.copy()
        at.run()
        rows = at.session_state["cached_rows_liste"]
        roles = at.session_state["cached_role_names"]
        original = [dict(row) for row in rows]
        rows[10][roles[1]] = rows[10][roles[0]]
        rows[24][roles[0]] = "Eski kişi"
        at.run()
        assert at.button(key="listeyi_yayinla").disabled
        next(b for b in at.button if "nöbetçileri koru" in b.label).click().run()
        assert not at.exception and not published
        assert at.session_state["schedule_bool"].equals(expected)
        assert at.session_state["cached_rows_liste"] == original
        assert not at.button(key="listeyi_yayinla").disabled, [w.value for w in at.warning]
        at.button(key="listeyi_yayinla").click().run()
        assert published == [("", 2026, 12, True)]
    finally:
        _stop(patches)
