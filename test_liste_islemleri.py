import pytest
from test_bozuk_kayit import _app, _stop


@pytest.mark.parametrize("clear_prefs", [False, True])
def test_sifirla_onay_vazgec_ve_geri(clear_prefs):
    at, patches = _app(lambda *a, **k: None, lambda *a, **k: True)
    try:
        at.run()
        assert any(b.label == "Liste oluştur" for b in at.button)
        schedule = at.session_state["schedule_bool"]
        owner, day = schedule.index[0], schedule.columns[0]
        schedule.iat[0, 0] = True
        at.session_state["locked_cells"] = {(owner, day)}
        at.session_state["hidden_people"] = {"Deneme": {"shifts": [4], "prefs": {"7": 3}}}
        at.session_state["pref_df"].iat[1, 1] = 3

        def click(label):
            next(b for b in at.button if b.label == label).click().run()
            assert not at.exception

        click("Sıfırla")
        click("Vazgeç")
        assert at.session_state["schedule_bool"].iat[0, 0]
        click("Sıfırla")
        click("Tercih ve izinleri de sil" if clear_prefs else "Yalnız nöbetleri sil")
        assert not at.session_state["schedule_bool"].values.any()
        assert not at.session_state["locked_cells"]
        assert ("Deneme" in at.session_state["hidden_people"]) == (not clear_prefs)
        assert at.session_state["pref_df"].iat[1, 1] == (0 if clear_prefs else 3)
        click("↩️ Geri")
        assert at.session_state["schedule_bool"].iat[0, 0]
        assert (owner, day) in at.session_state["locked_cells"]
        assert at.session_state["hidden_people"]["Deneme"]["prefs"] == {"7": 3}
        assert at.session_state["pref_df"].iat[1, 1] == 3
        click("↪️ İleri")
        assert not at.session_state["schedule_bool"].values.any()
    finally:
        _stop(patches)
