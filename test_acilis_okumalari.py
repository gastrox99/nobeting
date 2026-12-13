"""İlk açılışta veritabanı okuma sayısı (13 Kasım 2026, ilk açılış yavaşlığı).

Canlıda her okuma ayrı bağlantı açıyor ve ~1,2 sn sürüyor. Aynı tablodan iki kez
okunan veriler tek okumada gelmeli; sonuç değişmemeli.
"""
from unittest.mock import MagicMock, patch

import pandas as pd

import nobet_core
from test_bozuk_kayit import _app, _stop

TEAM = "Ali, Ayşe, Can"
_AUTH = {"client_id": "x", "client_secret": "y", "redirect_uri": "http://localhost:8501/oauth2callback"}


def _talep(id_, person, status):
    return {"id": id_, "year": 2026, "month": 10, "person": person, "days": {},
            "created_tr": None, "status": status, "decided_tr": None}


def test_ekip_talepleri_acilista_bir_kez_okunur_bekleyenler_suzulur():
    calls = []

    def list_team_requests(owner, raise_on_error=False, include_decided=False):
        calls.append(include_decided)
        rows = [_talep(1, "Can", "pending"), _talep(2, "Ali", "approved")]
        return rows if include_decided else [r for r in rows if r["status"] == "pending"]

    at, patches = _app(
        lambda *a, **k: (None, None, None, None, None), lambda *a, **k: True, team=TEAM,
        list_team_requests=list_team_requests,
    )
    try:
        at.run()
        assert [e.value for e in at.exception] == []
        captions = [c.value for c in at.caption]
        labels = [e.label for e in at.expander]
    finally:
        _stop(patches)
    assert len(calls) == 1
    # Onaylanan talep "onay bekliyor" sayısına girmez, ama "gönderdi" sayısına girer.
    assert any("1 ekip talebi onay bekliyor" in c for c in captions)
    assert any("Talep durumu (2/3 gönderdi)" in label for label in labels)


def test_onceki_aylar_ve_sonraki_ay_tek_okumada_gelir():
    gd = nobet_core.build_gun_detaylari(2026, 11, 30, set())
    columns = list(gd)
    kasim = pd.DataFrame(False, index=["Ali", "Ayşe", "Can"], columns=columns)
    kasim.at["Ali", columns[0]] = True      # 1 Kasım
    kasim.at["Can", columns[2]] = True      # 3 Kasım
    calls = []

    def loader(periods, owner="", include_preferences=False):
        calls.append(list(periods))
        frames = {(2026, 11): kasim} if (2026, 11) in periods else {}
        return (frames, {}) if include_preferences else frames

    at, patches = _app(
        lambda *a, **k: (None, None, None, None, None), lambda *a, **k: True, team=TEAM,
        load_auto_saved_assignments=loader,
    )
    try:
        at.run()
        assert [e.value for e in at.exception] == []
        first_shift = at.session_state["next_month_first_shift"]
        ctx = at.session_state["prev_month_context"]
    finally:
        _stop(patches)
    assert len(calls) == 1 and (2026, 11) in calls[0] and (2026, 9) in calls[0]
    assert first_shift == {"Ali": 1, "Can": 3}
    # Sonraki ay önceki aylar dengesine karışmaz ve oturumda tutulmaz.
    assert ctx["months"] == 0 and "next_frame" not in ctx


def _sirali(node, out):
    """Sayfa ağacını ekrandaki sırayla gezer: (tür, etiket)."""
    out.append((getattr(node, "type", ""), getattr(node, "label", None)))
    for _key in sorted(getattr(node, "children", {}) or {}):
        _sirali(node.children[_key], out)
    return out


def test_talepler_tablodan_sonra_okunur_ama_tablonun_ustunde_gorunur():
    sira = []

    def list_team_requests(owner, raise_on_error=False, include_decided=False):
        sira.append("talepler")
        return [_talep(1, "Can", "pending")]

    def loader(periods, owner="", include_preferences=False):
        sira.append("onceki_aylar")
        return ({}, {}) if include_preferences else {}

    at, patches = _app(
        lambda *a, **k: (None, None, None, None, None), lambda *a, **k: True, team=TEAM,
        list_team_requests=list_team_requests, load_auto_saved_assignments=loader,
    )
    try:
        at.run()
        assert [e.value for e in at.exception] == []
        agac = _sirali(at.main, [])
        analysis = next(t for t in at.tabs if t.label == "Analiz")
        assert {"balance_window", "yil_ozeti_ac"} <= {t.key for t in analysis.toggle}
    finally:
        _stop(patches)
    assert sira == ["onceki_aylar", "talepler"]        # tablo verisinden sonra okunur
    etiketler = [label for _type, label in agac]
    talep = next(i for i, label in enumerate(etiketler) if label and "Talep durumu" in label)
    istek = next(i for i, label in enumerate(etiketler) if label and "Ekip talepleri" in label)
    sekme = next(i for i, label in enumerate(etiketler) if label == "Tablo")
    assert istek < talep < sekme                        # ekranda yeri değişmez
    assert any("1 ekip talebi onay bekliyor" in c.value for c in at.caption)


# 28 Kasım 2026 (A0 planı): canlıda her okuma ~0,15 sn; açılışta gereksiz tur kalmasın.
def test_yonetici_acilisinda_eski_veri_aktarimi_calismaz():
    # Girişli kullanımda her kayıt kullanıcının e-postasıyla yazılır; sahipsiz ('')
    # kayıt oluşmaz, aktarılacak bir şey kalmadı. Yönetici her yeni oturumda bunun
    # için bir okuma yapıyordu.
    claim = MagicMock(return_value=True)
    at, patches = _app(lambda *a, **k: (None, None, None, None, None), lambda *a, **k: True,
                       claim_legacy_data=claim)
    at.secrets["auth"] = _AUTH
    for item in (patch("streamlit.user_info._get_user_info",
                       return_value={"is_logged_in": True, "email": "ali@example.com"}),
                 patch.dict("os.environ", {"ADMIN_EMAIL": "ali@example.com"})):
        item.start()
        patches.append(item)
    try:
        at.run()
        assert [e.value for e in at.exception] == []
        claim.assert_not_called()
    finally:
        _stop(patches)


def test_uygulamadaki_yedek_acilista_degil_geri_donerken_okunur():
    # Yedek bölümü kapalıyken bile seçili yedeğin tamamı her açılışta okunuyordu.
    import json
    snap = {"id": 5, "year": 2026, "month": 10, "created_tr": "2026-10-31 20:00", "reason": "Yedekle",
            "summary": "", "size": 10}
    load = MagicMock(return_value=json.dumps({"format": "x"}))
    at, patches = _app(lambda *a, **k: (None, None, None, None, None), lambda *a, **k: True, team=TEAM,
                       list_backup_snapshots=lambda **k: [snap], load_backup_snapshot=load)
    try:
        at.run()
        assert [e.value for e in at.exception] == []
        load.assert_not_called()
        at.checkbox(key="snapshot_restore_confirm").check().run()
        at.button(key="snapshot_restore_btn").click().run()
        load.assert_called_once_with(5, owner="")
        assert any("geri yüklenemedi" in e.value for e in at.error)   # sahte yedek geçersiz: okunduğu görülür
    finally:
        _stop(patches)


def test_yedek_indirme_dosyasi_tiklaninca_okunur(monkeypatch):
    import pytest

    import nobet_yedek
    monkeypatch.setattr(nobet_yedek, "load_backup_snapshot", lambda i, owner: '{"a": 1}' if i == 5 else None)
    assert nobet_yedek._snapshot_bytes(5, "ali@example.com") == b'{"a": 1}'
    with pytest.raises(RuntimeError):            # boş dosya inmesin; Streamlit indirme hatası gösterir
        nobet_yedek._snapshot_bytes(6, "ali@example.com")


def test_gunluk_yedek_arka_planda_alinir_sayfa_beklemez():
    # 30 Kasım 2026: günün ilk açılışında yedek (~1,7 sn) tablonun hemen altında alınıyordu;
    # araç çubuğu, Yedek bölümü, Analiz ve yıllık özet onu bekliyordu (#199 sayfa sonuna aldı).
    # 9 Aralık 2026 (K3c): sayfa sonunda hatalı sayfada hiç alınmıyordu; artık arka planda alınır.
    import threading
    olaylar = []

    def auto_saved(*a, **k):
        olaylar.append("aylar")
        return ({}, {}) if k.get("include_preferences") else {}

    def liste(**k):
        olaylar.append("arka liste" if threading.current_thread().name == "gunluk-yedek" else "liste")
        return []

    def export(owner=""):
        olaylar.append("arka yedek" if threading.current_thread().name == "gunluk-yedek" else "yedek")
        return {"team": "Ali"}, []

    at, patches = _app(lambda *a, **k: (None, None, None, None, None), lambda *a, **k: True, team=TEAM,
                       is_database_configured=lambda: True, load_auto_saved_assignments=auto_saved,
                       list_backup_snapshots=liste, export_owner_data=export,
                       save_backup_snapshot=lambda *a, **k: True)
    girissiz = patch.dict("os.environ", {"GIRISSIZ_KULLANIM": "1"})
    girissiz.start()
    patches.append(girissiz)
    try:
        at.run()
        assert [e.value for e in at.exception] == []
    finally:
        _stop(patches)
    # Yedek sayfanın iş parçacığında değil, arka planda bir kez alınır; sayfa yedek listesini bir kez okur.
    assert olaylar.count("arka yedek") == 1 and "yedek" not in olaylar
    assert olaylar.count("liste") == 1 and olaylar.count("arka liste") == 1
