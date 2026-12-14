"""Yalnız yayımlanan aylardan kişisel takvim üretir."""
import hashlib
import json
import re
import secrets
from datetime import date, timedelta

from starlette.responses import Response
from starlette.routing import Route

import db
from nobet_core import (_ics_escape, _ics_fold, _row_day_and_weekday, now_tr, resolve_alias,
                        infer_place_groups, place_of_role, shift_title)

active = False


def _hash(value):
    return hashlib.sha256(value.encode()).hexdigest()


def _identity(settings, person):
    team = [p.strip() for p in (settings.get("team") or "").split(",")]
    return (settings.get("share_pins") or {}).get(person) if person in team else None


def change_feed(owner, person, digest, revoke=False):
    """Bağlantının yalnızca özeti saklanır. PIN ve ekip bağlantısı değişirse geçersizleşir."""
    conn = db._connect()
    try:
        with conn, conn.cursor() as cur:
            cur.execute("""SELECT a.value, s.token FROM app_settings a CROSS JOIN share_links s
                           WHERE a.key=%s AND s.owner=%s AND s.year=0 AND s.month=0 FOR SHARE""",
                        (db.settings_key(owner), owner))
            row = cur.fetchone()
            if not row or not digest or _identity(json.loads(row[0]), person) != digest:
                return None
            if revoke:
                cur.execute("DELETE FROM calendar_feeds WHERE owner=%s AND person=%s", (owner, person))
                return True
            token = secrets.token_urlsafe(32)
            cur.execute("""INSERT INTO calendar_feeds(owner,person,token_hash,binding)
                           VALUES (%s,%s,%s,%s) ON CONFLICT(owner,person) DO UPDATE
                           SET token_hash=excluded.token_hash, binding=excluded.binding""",
                        (owner, person, _hash(token), _hash(row[1] + ":" + digest)))
            return token
    finally:
        conn.close()


def _calendar(token):
    today = now_tr().date()
    index = today.year * 12 + today.month
    records = db._metadata("""
        SELECT f.person,f.binding,s.token,a.value,p.year,p.month,
               to_char(p.published_at AT TIME ZONE current_setting('TimeZone') AT TIME ZONE 'UTC',
                       'YYYYMMDD"T"HH24MISS"Z"'),
               p.snapshot->'data_rows',p.snapshot->>'rows_liste_json'
        FROM calendar_feeds f JOIN share_links s ON s.owner=f.owner AND s.year=0 AND s.month=0
        JOIN app_settings a ON a.key=CASE WHEN f.owner='' THEN 'default' ELSE 'user:'||f.owner END
        LEFT JOIN published_months p ON p.owner=f.owner AND p.snapshot IS NOT NULL
             AND p.year*12+p.month BETWEEN %s AND %s
        WHERE f.token_hash=%s ORDER BY p.year,p.month""", (index-1, index+1, _hash(token)))
    if not records:
        return None
    person, binding, share, raw = records[0][:4]
    settings = json.loads(raw)
    pin = _identity(settings, person)
    if not pin or binding != _hash(share + ":" + pin):
        return None
    team = [p.strip() for p in settings["team"].split(",")]

    def mine(name):
        return resolve_alias(name, settings.get("name_aliases"), team) == person

    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Nobeting//TR",
             "CALSCALE:GREGORIAN", "X-WR-CALNAME:Nöbetlerim"]
    for _, _, _, _, year, month, stamp, cells, raw_rows in records:
        if year is None:
            continue
        days = {int(col.split()[0]) for name, col, on in cells or [] if on and mine(name)}
        units = {}
        for row in json.loads(raw_rows or "[]") or []:
            day, _ = _row_day_and_weekday(row)
            groups = infer_place_groups(r for r in row if r != "Tarih")
            for role, name in row.items():
                if role != "Tarih" and name and mine(name):
                    units.setdefault(day, {})[place_of_role(role, groups)] = None
        for day in sorted(days):
            start = date(year, month, day)
            end = start + timedelta(days=1)
            title = shift_title(", ".join(units.get(day, {})))
            lines.extend(["BEGIN:VEVENT", f"UID:{_hash(token)[:20]}-{start:%Y%m%d}@nobeting",
                          "DTSTAMP:" + stamp, "LAST-MODIFIED:" + stamp,
                          f"DTSTART;VALUE=DATE:{start:%Y%m%d}", f"DTEND;VALUE=DATE:{end:%Y%m%d}",
                          "SUMMARY:" + _ics_escape(title), "END:VEVENT"])
    lines.append("END:VCALENDAR")
    return "\r\n".join(_ics_fold(line) for line in lines) + "\r\n"


CLOUD = "https://nobeting-n3t8zgwcucrj9fgmo5eswn.streamlit.app"
SAMPLE = ("BEGIN:VCALENDAR\r\nVERSION:2.0\r\nPRODID:-//Nobeting//TR\r\n"
          "BEGIN:VEVENT\r\nUID:kontrol@nobeting\r\nDTSTAMP:20260101T000000Z\r\n"
          "DTSTART;VALUE=DATE:20260101\r\nDTEND;VALUE=DATE:20260102\r\n"
          f"SUMMARY:{shift_title('Örnek')}\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n")


def subscription_base(base):
    """Only probe our fixed public Cloud host. No session, PIN or personal token."""
    import httpx
    if base.rstrip("/") not in (CLOUD, CLOUD + "/~/+"):
        return base.rstrip("/")
    for candidate in (CLOUD + "/~/+", CLOUD):
        try:
            response = httpx.get(candidate + "/takvim/ornek.ics", timeout=5, follow_redirects=False)
            if (response.status_code == 200 and response.headers.get("content-type", "").split(";")[0] == "text/calendar"
                    and response.content == SAMPLE.encode()):
                return candidate
        except httpx.HTTPError:
            continue
    return None


def calendar_response(request):
    token = request.path_params["token"]
    headers = {"X-Nobeting-Calendar":"1", "Cache-Control":"private, no-store", "X-Robots-Tag":"noindex, nofollow",
               "Referrer-Policy":"no-referrer", "X-Content-Type-Options":"nosniff"}
    if token == "ornek":
        return Response(SAMPLE, media_type="text/calendar", headers=headers)
    try:
        data = _calendar(token) if re.fullmatch(r"[A-Za-z0-9_-]{43}", token) else None
    except Exception:
        return Response(status_code=503, headers=headers)
    if data is None:
        return Response(status_code=404, headers=headers)
    return Response(data, media_type="text/calendar", headers=headers)


routes = [Route("/takvim/{token}.ics", calendar_response, methods=["GET"])]


def render_subscription(owner, person, digest):
    import streamlit as st
    from nobet_disa_aktar import app_base_url
    if not active:
        st.caption("Takvim aboneliği bu sunucuda etkin değil. Nöbetlerimi takvime ekle ile tek seferlik aktarım yapabilirsin.")
        return
    if not digest or not st.toggle("Takvim aboneliği", key="subscription_" + person):
        return
    st.caption("Önceki, mevcut ve sonraki ayın yayımlanan nöbetleri gösterilir. "
               "Yenileme sıklığını takvim uygulaman belirler. Acil değişikliklerde ekip listesini kontrol et.")
    st.warning("Bağlantıyı bilen herkes nöbet günlerini ve görev yerlerini görür. "
               "PIN veya ekip bağlantısı değişirse yeniden abone ol.")
    with st.form("feed_" + person):
        confirm = st.checkbox("Varsa eski abonelik bağlantım kapatılsın")
        create = st.form_submit_button("Yeni abonelik bağlantısı oluştur")
        revoke = st.form_submit_button("Abonelik bağlantısını iptal et")
    if not (create or revoke):
        return
    if not confirm:
        st.info("İşlem için eski bağlantının kapatılmasını onayla.")
        return
    base = app_base_url()
    if create and not base.startswith(("https://", "http://localhost:", "http://127.0.0.1:")):
        st.error("Güvenli uygulama adresi alınamadı.")
        return
    if create:
        base = subscription_base(base)
        if not base:
            st.error("Takvim adresi şu an doğrulanamadı. Mevcut bağlantın değiştirilmedi. "
                     "Daha sonra tekrar dene veya takvim dosyasını indir.")
            return
    try:
        result = change_feed(owner, person, digest, revoke=revoke)
    except Exception:
        st.error("Abonelik işlemi tamamlanamadı.")
        return
    if not result:
        st.warning("Güncel ekip bağlantısı ve PIN ile tekrar giriş yap.")
    elif revoke:
        st.success("Bağlantı kapatıldı. Eski kayıtları kaldırmak için cihazdan da aboneliği sil.")
    else:
        st.caption("Bu adres yalnız şimdi gösterilir. Takvim uygulamanda abonelik adresi olarak ekle. "
                   "Aynı nöbetleri ayrıca dosyadan aktarırsan çift görünebilir.")
        st.code(f"{base}/takvim/{result}.ics", language=None)
