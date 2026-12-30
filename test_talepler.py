"""Ekip talepleri: gün ayrıştırma, özet ve tercih tablosuna işleme."""

from datetime import date

import pandas as pd

from nobet_core import (
    apply_team_request,
    format_day_ranges,
    parse_team_request,
    request_open_months,
    team_request_summary,
)

TODAY = date(2026, 10, 19)


def test_acik_aylar_bu_ay_ve_sonraki_iki_ay():
    assert request_open_months(TODAY) == [(2026, 10), (2026, 11), (2026, 12)]
    assert request_open_months(date(2026, 12, 5)) == [(2026, 12), (2027, 1), (2027, 2)]


def test_kutular_ayrisir():
    days, errors = parse_team_request(
        {"tercih": "3,5,10-12", "kacin": " 20 ", "izin": "", "musait_degil": "28-30"}, 2026, 11, TODAY,
    )
    assert errors == []
    assert days == {"tercih": [3, 5, 10, 11, 12], "kacin": [20], "musait_degil": [28, 29, 30]}


def test_hatali_parca_ve_ay_disi_gun_reddedilir():
    days, errors = parse_team_request({"tercih": "3,abc", "izin": "30-31"}, 2026, 11, TODAY)
    assert days == {}
    assert any("'abc'" in e for e in errors)
    assert any("'30-31'" in e for e in errors)


def test_gecmis_ay_ve_gecmis_gun_kapali():
    assert parse_team_request({"tercih": "3"}, 2026, 9, TODAY)[1] == ["Bu ay için talep gönderilemez."]
    assert parse_team_request({"tercih": "3"}, 2027, 2, TODAY)[1] == ["Bu ay için talep gönderilemez."]
    days, errors = parse_team_request({"izin": "15-21"}, 2026, 10, TODAY)
    assert days == {} and any("geçmiş günler" in e and "15-18" in e for e in errors)
    assert parse_team_request({"izin": "19-21"}, 2026, 10, TODAY) == ({"izin": [19, 20, 21]}, [])


def test_ayni_gun_iki_kutuda_olamaz_ve_bos_talep():
    days, errors = parse_team_request({"tercih": "5", "izin": "4-6"}, 2026, 11, TODAY)
    assert days == {} and any("5. gün" in e for e in errors)
    assert parse_team_request({"tercih": " "}, 2026, 11, TODAY)[1] == ["En az bir kutuya gün yazın."]


def test_uzun_metin_reddedilir():
    assert parse_team_request({"tercih": "1," * 60}, 2026, 11, TODAY)[0] == {}


def test_ozet_araliklari_birlestirir():
    assert format_day_ranges([12, 3, 10, 11, 5]) == "3, 5, 10-12"
    assert format_day_ranges([]) == ""
    assert team_request_summary({"izin": [1, 2, 3], "tercih": [7]}) == [("Tercih", "7"), ("İzin", "1-3")]


def test_onay_yalnizca_yazili_gunleri_degistirir():
    pref = pd.DataFrame(0, index=["Ali", "Ayşe"], columns=["1 Paz", "2 Pzt", "3 Sal"])
    pref.at["Ali", "3 Sal"] = 2
    result, changed = apply_team_request(pref, "Ali", {"tercih": [1], "izin": [2], "musait_degil": [31]})
    assert changed == 2
    assert result.loc["Ali"].tolist() == [1, 3, 2]
    assert result.loc["Ayşe"].tolist() == [0, 0, 0]
    assert pref.loc["Ali"].tolist() == [0, 0, 2]  # özgün tablo değişmez
    assert apply_team_request(pref, "Yok", {"tercih": [1]})[1] == 0



def test_guncellenen_onayli_talebin_eski_gunleri_kaldirilir():
    """Onaylı "izin 1-2" "izin 3" olarak güncellenip onaylanınca 1-2 izinli kalmamalı."""
    pref = pd.DataFrame(0, index=["Ali"], columns=["1 Paz", "2 Pzt", "3 Sal", "4 Çar"])
    pref.loc["Ali"] = [3, 3, 0, 2]  # 1-2 eski onaydan izin; 4'ü yönetici elle "kaçın" yaptı
    days = {"izin": [3], "onceki": {"izin": [1, 2], "kacin": [4]}}
    result, changed = apply_team_request(pref, "Ali", days)
    # 4 hâlâ eski talepteki değerde (kaçın): o da kalkar; elle değiştirilen olsaydı kalırdı.
    assert result.loc["Ali"].tolist() == [0, 0, 3, 0]
    assert changed == 4
    pref.loc["Ali"] = [1, 3, 0, 0]  # 1'i yönetici sonradan "tercih" yaptı: dokunulmaz
    result, _ = apply_team_request(pref, "Ali", {"izin": [2, 3], "onceki": {"izin": [1, 2]}})
    assert result.loc["Ali"].tolist() == [1, 3, 3, 0]

def _istek(person, year=2026, month=10):
    return {"id": 1, "year": year, "month": month, "person": person, "days": {}, "status": "pending"}


def test_talep_durumu_gonderen_ve_gondermeyeni_ekip_sirasiyla_ayirir():
    from nobet_talepler import talep_durumu
    istekler = [_istek("Can"), _istek("Ali", 2026, 11), _istek("Eski Ad")]
    gonderen, eksik = talep_durumu(["Ali", "Ayşe", "Can", "Yeni Ad"], istekler, 2026, 10, {"Eski Ad": "Yeni Ad"})
    assert gonderen == ["Can", "Yeni Ad"]          # başka aydaki talep sayılmaz, eski ad güncel adıyla
    assert eksik == ["Ali", "Ayşe"]


def test_talep_durumu_reddedilen_talep_gonderilmis_sayilmaz():
    from nobet_talepler import talep_durumu
    istekler = [dict(_istek("Ali"), status="rejected"), dict(_istek("Ayşe"), status="approved"), _istek("Can")]
    gonderen, eksik = talep_durumu(["Ali", "Ayşe", "Can"], istekler, 2026, 10, {})
    assert gonderen == ["Ayşe", "Can"]
    assert eksik == ["Ali"]


def test_hatirlatma_metni_ay_baglanti_ve_eksikleri_icerir():
    from nobet_talepler import hatirlatma_metni
    metin = hatirlatma_metni(["Ali", "Ayşe"], 2026, 11, "https://x.app?paylas=abc")
    assert "Kasım 2026" in metin and "https://x.app?paylas=abc" in metin
    assert "Ali, Ayşe" in metin
    assert "Henüz göndermeyenler" not in hatirlatma_metni([], 2026, 11, "https://x.app")


def test_uygulamada_talep_durumu_gonderenleri_sayar():
    from test_bozuk_kayit import _app, _stop, _october_columns, _corrupt_month_loader
    at, patches = _app(
        _corrupt_month_loader(_october_columns(), ("Ali", "Ayşe", "Can")), lambda *a, **k: True, team="Ali, Ayşe, Can",
        list_team_requests=lambda *a, **k: [dict(_istek("Can"), created_tr=None)],
        get_share_link=lambda *a: "tok123",
    )
    try:
        at.run()
        assert [e.value for e in at.exception] == []
        etiketler = [e.label for e in at.expander]
    finally:
        _stop(patches)
    assert any("Talep durumu (1/3 gönderdi)" in etiket for etiket in etiketler)


def test_bekleyen_talepler_baska_aya_aitse_aylar_yazilir():
    from nobet_talepler import pending_months_text
    assert pending_months_text([], 2026, 12) == ""
    assert pending_months_text([{"year": 2026, "month": 12}], 2026, 12) == ""
    metin = pending_months_text(
        [{"year": 2027, "month": 1}, {"year": 2026, "month": 12}, {"year": 2026, "month": 12}], 2026, 12)
    assert metin == "Aralık 2026: 2, Ocak 2027: 1"
    assert pending_months_text([{"year": 2027, "month": 1}], 2026, 12) == "Ocak 2027: 1"


def test_uygulamada_baska_aya_ait_talep_rozette_ayiyla_gorunur():
    from test_bozuk_kayit import _app, _stop, _october_columns, _corrupt_month_loader
    at, patches = _app(
        _corrupt_month_loader(_october_columns(), ("Ali", "Ayşe", "Can")), lambda *a, **k: True, team="Ali, Ayşe, Can",
        list_team_requests=lambda *a, **k: [dict(_istek("Can"), year=2027, month=1, created_tr=None)],
        get_share_link=lambda *a: "tok123",
    )
    try:
        at.run()
        assert [e.value for e in at.exception] == []
        notlar = [c.value for c in at.caption]
        etiketler = [e.label for e in at.expander]
    finally:
        _stop(patches)
    assert any("1 ekip talebi onay bekliyor (Ocak 2027: 1)" in n for n in notlar)
    assert any("Talep durumu (0/3 gönderdi) · Ekim 2026" in e for e in etiketler)


def test_talep_durumunda_ad_isaretleri_duz_yazi_kalir():
    # K15: "**Ali**", "[x](y)", "$a$" gibi adlar kalın/bağlantı/formül olarak görünüyordu.
    from nobet_talepler import md_kacis
    assert md_kacis("**Ali**") == r"\*\*Ali\*\*"
    assert md_kacis("[x](http://a)") == r"\[x\]\(http://a\)"
    assert md_kacis("$a$") == r"\$a\$"
    assert md_kacis("Ayşe Nur") == "Ayşe Nur"


def _toplu_onay_uygulamasi(istekler, kararlar):
    # Geçmiş ay kilitli olduğundan Aralık 2026 (kilitsiz) kullanılır.
    import nobet_core
    from test_bozuk_kayit import _app
    sutunlar = list(nobet_core.build_gun_detaylari(2026, 12, 31, set()))

    def yukle(name, year, month, raise_on_error=False, owner="", version_out=None, **kwargs):
        if version_out is not None:
            version_out["version"] = "h:temiz"
        kayit = pd.DataFrame(False, index=["Ali", "Ayşe", "Can"], columns=sutunlar)
        return ["Ali", "Ayşe", "Can"], kayit, None, {"locked": [], "hidden": {}}, None
    def save(*a, **k):
        kararlar.extend((rid, "approved") for rid, _, _, _ in k["approvals"])
        return True
    at, patches = _app(
        yukle, save, team="Ali, Ayşe, Can",
        list_team_requests=lambda *a, **k: [dict(r, created_tr=None) for r in istekler],
        decide_team_request=lambda owner, rid, durum, days=None: kararlar.append((rid, durum)) or True,
        get_share_link=lambda *a: "tok123",
    )
    at.session_state["ay_val"] = 12
    return at, patches


def test_hepsini_onayla_tum_bekleyenleri_tek_adimda_isler():
    from test_bozuk_kayit import _stop
    istekler = [dict(_istek(k, 2026, 12), id=i, days={"tercih": [3]}) for i, k in enumerate(["Ali", "Ayşe", "Can"], 1)]
    kararlar = []
    at, patches = _toplu_onay_uygulamasi(istekler, kararlar)
    try:
        at.run()
        assert [e.value for e in at.exception] == []
        dugme = next(b for b in at.button if b.label == "✅ Hepsini onayla (3)")
        dugme.click()
        at.run()
        assert [e.value for e in at.exception] == []
        pref = at.session_state["pref_df"]
        sutun = next(c for c in pref.columns if c.startswith("3 "))
        assert all(pref.at[k, sutun] != 0 for k in ["Ali", "Ayşe", "Can"])
        assert sorted(kararlar) == [(1, "approved"), (2, "approved"), (3, "approved")]
    finally:
        _stop(patches)


def test_tek_talepte_hepsini_onayla_dugmesi_yok():
    from test_bozuk_kayit import _stop
    at, patches = _toplu_onay_uygulamasi([dict(_istek("Ali", 2026, 12), days={"tercih": [3]})], [])
    try:
        at.run()
        assert [e.value for e in at.exception] == []
        assert not [b for b in at.button if "Hepsini onayla" in b.label]
        assert any(b.label == "✅ Onayla" for b in at.button)
    finally:
        _stop(patches)


def test_yanitlar_yonetici_ekraninda_ayrilir():
    from test_bozuk_kayit import _stop
    items = [dict(_istek("Ali", 2026, 12), status="no_request"),
             dict(_istek("Ayşe", 2026, 12), id=2, days={"tercih": [3], "_done": True})]
    at, patches = _toplu_onay_uygulamasi(items, [])
    try:
        at.run()
        assert not at.exception
        lines = [m.value for m in at.markdown]
        for line in ("**Talebim yok:** Ali", "**Tamamladım:** Ayşe", "**Yanıt bekleniyor:** Can"):
            assert line in lines
    finally:
        _stop(patches)


def test_baska_aydaki_talep_icin_o_aya_git_dugmesi():
    """Talep başka aydaysa 'ayına git' düğmesi çıkar ve dönemi o aya taşır."""
    from streamlit.testing.v1 import AppTest

    import nobet_talepler

    def uygulama():
        from datetime import datetime

        import streamlit as st

        import nobet_talepler as nt

        nt._requests = lambda owner: [
            {"id": 1, "year": 2026, "month": 11, "person": "Ayşe", "days": {"tercih": [3]},
             "created_tr": datetime(2026, 12, 1, 10, 0), "status": "pending"},
            {"id": 2, "year": 2026, "month": 11, "person": "Ali", "days": {"izin": [4]},
             "created_tr": datetime(2026, 12, 1, 11, 0), "status": "pending"},
        ]

        def git(y, m):
            st.session_state.donem = (y, m)

        nt.render_team_requests("o", 2027, 3, ["Ayşe", "Ali"], lambda *a, **k: None, go_to_period=git)
        st.write(f"donem={st.session_state.get('donem')}")

    assert nobet_talepler  # modül içe aktarılabilir
    at = AppTest.from_function(uygulama).run()
    assert not at.exception
    dugme = [b for b in at.button if b.key == "talep_git_2026_11"]
    assert dugme and dugme[0].label == "📅 Kasım 2026 ayına git (2 talep)"
    dugme[0].click().run()
    assert any("donem=(2026, 11)" in m.value for m in at.markdown)
