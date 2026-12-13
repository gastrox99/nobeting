from datetime import date

import pandas as pd

from nobet_core import apply_app_settings, collect_app_settings
from nobet_tablo import weekly_preview


def test_kayitli_hafta_kurali():
    state = {}
    rules = {"Ali": [4, 1, 0, 2, 0, 0, 0]}
    apply_app_settings(state, {"weekly_rules": {**rules, "X": [3]*7, "Y": [1]}})
    assert collect_app_settings(state)["weekly_rules"] == rules


def test_haftalik_kural_korumalari():
    # 1 Şubat 2027 pazartesi
    prefs = pd.DataFrame(0, index=["Ali"], columns=range(1, 16))
    shifts = prefs.astype(bool)
    prefs.at["Ali", 8] = 3
    shifts.at["Ali", 9] = True
    updates, conflicts = weekly_preview({"Ali":[4,1,0,2,0,0,0], "Eski":[1]*7}, prefs, shifts,
                                        {i:{"day_num":i} for i in prefs}, 2027, 2, date(2027,2,2))
    assert updates == [("Ali", 4, 2), ("Ali", 11, 2), ("Ali", 15, 4)]
    assert conflicts == [("Ali", 8), ("Ali", 9)]
    assert prefs.at["Ali", 8] == 3 and shifts.at["Ali", 9]


def test_haftalik_ekran():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_string("""
import pandas as pd
import streamlit as st
from datetime import date
from nobet_tablo import _weekly_panel
st.session_state.setdefault("pref_df", pd.DataFrame(0, index=["Ali"], columns=["1 Pzt"]))
st.session_state.setdefault("schedule_bool", st.session_state.pref_df.astype(bool) & False)
_weekly_panel(["Ali"], {"1 Pzt":{"day_num":1}}, 2027, 2, date(2027,1,1))
""").run()
    at.toggle[0].set_value(True).run()
    at.selectbox[1].select(4)
    at.button[0].click().run()
    assert not at.exception
    assert at.session_state["pref_df"].iat[0,0] == 0
    at.button[1].click().run()
    assert not at.exception
    assert at.session_state["pref_df"].iat[0,0] == 4
