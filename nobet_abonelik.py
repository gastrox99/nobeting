"""Yalnız yayımlanan aylardan kişisel takvim üretir."""
import hashlib
import json
import os
import re
import secrets
from datetime import date, timedelta

from starlette.responses import Response
from starlette.routing import Route

import db
from nobet_core import (_ics_escape, _ics_fold, _row_day_and_weekday, now_tr, resolve_alias,
                        infer_place_groups, month_aliases, name_now, place_of_role, shift_title, with_active_people)

active = globals().get("active", False)


def _hash(value):
    return hashlib.sha256(value.encode()).hexdigest()


def _settings(raw, teams):
    return with_active_people(json.loads(raw), db.active_teams(teams))


def _identity(settings, person):
    team = [p.strip() for p in (settings.get("team") or "").split(",")]
    if not person or person not in team:
        return None
    return (settings.get("share_pins") or {}).get(person) or ""


def _bindings(share, pin):
    """Geçerli bağlar: yeni abonelikler yalnız ekip bağlantısına bağlıdır (PIN değişse de
    sürer); eski abonelikler PIN'siz ya da güncel PIN'le açılmış olabilir."""
    return [_hash(share), _hash(share + ":"), _hash(share + ":" + pin)]


def _names(settings, person):
    """Kişinin güncel adı ve ona çevrilen eski adları (ad düzeltmesinden önce açılan abonelikler)."""
    team = [p.strip() for p in (settings.get("team") or "").split(",")]
    aliases = settings.get("name_aliases") or {}
    return [person] + [old for old in aliases if old != person and resolve_alias(old, aliases, team) == person]


def create_feed(owner, person, share):
    """Kalıcı ekip bağlantısıyla yeni bir abonelik aç. Mevcutları değiştirme."""
    if not share:
        return None
    return _feeds(owner, person, share=share)


def manage_feeds(owner, person, digest, revoke_id=None):
    """PIN doğrulanmış oturumda yalnızca geçerli bağlantı numaralarını yönet."""
    if not digest:
        return None
    return _feeds(owner, person, digest=digest, revoke_id=revoke_id)


def _feeds(owner, person, *, share=None, digest=None, revoke_id=None):
    conn = db._connect()
    try:
        with conn, conn.cursor() as cur:
            cur.execute(f"""SELECT a.value, s.token, {db.ACTIVE_TEAMS_SQL.format(owner='%s')} FROM app_settings a CROSS JOIN share_links s
                           WHERE a.key=%s AND s.owner=%s AND s.year=0 AND s.month=0 FOR SHARE OF a, s""",  # nosec B608
                        (owner, db.active_from(), db.settings_key(owner), owner))
            row = cur.fetchone()
            if not row:
                return None
            settings = _settings(row[0], row[2])
            pin = _identity(settings, person)
            if pin is None:
                return None
            if share and share == row[1]:
                token = secrets.token_urlsafe(32)
                cur.execute("""INSERT INTO calendar_feeds(owner,person,token_hash,binding)
                               VALUES (%s,%s,%s,%s) RETURNING id""",
                            (owner, person, _hash(token), _hash(row[1])))
                return token, cur.fetchone()[0]
            if not digest or pin != digest:
                return None
            args = (owner, _names(settings, person), _bindings(row[1], pin))
            if revoke_id is not None:
                cur.execute("""DELETE FROM calendar_feeds WHERE owner=%s AND person=ANY(%s)
                               AND binding=ANY(%s) AND id=%s""", (*args, revoke_id))
                return cur.rowcount == 1
            cur.execute("""SELECT id FROM calendar_feeds WHERE owner=%s AND person=ANY(%s)
                           AND binding=ANY(%s) ORDER BY id DESC""", args)
            return [r[0] for r in cur.fetchall()]
    finally:
        conn.close()


def _calendar(token):
    today = now_tr().date()
    index = today.year * 12 + today.month
    records = db._metadata(f"""
        SELECT f.person,f.binding,s.token,a.value,p.year,p.month,
               to_char(p.published_at AT TIME ZONE current_setting('TimeZone') AT TIME ZONE 'UTC',
                       'YYYYMMDD"T"HH24MISS"Z"'),
               p.snapshot->'data_rows',p.snapshot->>'rows_liste_json', p.snapshot->>'settings_json', {db.ACTIVE_TEAMS_SQL.format(owner='f.owner')}
        FROM calendar_feeds f JOIN share_links s ON s.owner=f.owner AND s.year=0 AND s.month=0
        JOIN app_settings a ON a.key=CASE WHEN f.owner='' THEN 'default' ELSE 'user:'||f.owner END
        LEFT JOIN published_months p ON p.owner=f.owner AND p.snapshot IS NOT NULL
             AND p.year*12+p.month BETWEEN %s AND %s
        WHERE f.token_hash=%s ORDER BY p.year,p.month""",  # nosec B608 - sabit ifade
        (db.active_from(), index-1, index+1, _hash(token)))
    if not records:
        return None
    person, binding, share, raw = records[0][:4]
    settings = _settings(raw, records[0][-1])
    team = [p.strip() for p in (settings.get("team") or "").split(",")]
    person = resolve_alias(person, settings.get("name_aliases"), team)
    pin = _identity(settings, person)
    if pin is None or binding not in _bindings(share, pin):
        return _renew_notice(token)

    def mine(name):
        return name_now(name, aliases) == person

    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Nobeting//TR",
             "CALSCALE:GREGORIAN", "X-WR-CALNAME:Nöbetlerim"]
    for _, _, _, _, year, month, stamp, cells, raw_rows, raw_settings, _ in records:
        if year is None:
            continue
        aliases = month_aliases(settings.get("name_aliases"), db._own_names(raw_settings))
        days = {int(col.split()[0]) for name, col, on in cells or [] if on and mine(name)}
        units, partners = {}, {}
        for row in json.loads(raw_rows or "[]") or []:
            day, _ = _row_day_and_weekday(row)
            groups = infer_place_groups(r for r in row if r != "Tarih")
            for role, name in row.items():
                if role != "Tarih" and name and mine(name):
                    units.setdefault(day, {})[place_of_role(role, groups)] = None
            if day in units:
                partners.setdefault(day, []).extend(
                    f"{name_now(name, aliases)} ({place_of_role(role, groups)})"
                    for role, name in row.items() if role != "Tarih" and name and name != "-" and not mine(name))
        for day in sorted(days):
            start = date(year, month, day)
            end = start + timedelta(days=1)
            unit = ", ".join(units.get(day, {}))
            note = [f"Görev yeri: {unit}"] if unit else []
            if partners.get(day):
                note.append("Birlikte: " + ", ".join(partners[day]))
            lines.extend(["BEGIN:VEVENT", f"UID:{_hash(token)[:20]}-{start:%Y%m%d}@nobeting",
                          "DTSTAMP:" + stamp, "LAST-MODIFIED:" + stamp,
                          f"DTSTART;VALUE=DATE:{start:%Y%m%d}", f"DTEND;VALUE=DATE:{end:%Y%m%d}",
                          "SUMMARY:" + _ics_escape(shift_title(unit))])
            if note:
                lines.append("DESCRIPTION:" + _ics_escape("\n".join(note)))
            lines.append("END:VEVENT")
    lines.append("END:VCALENDAR")
    return "\r\n".join(_ics_fold(line) for line in lines) + "\r\n"


def _renew_notice(token):
    """Ekip bağlantısı yenilenmiş ya da kişi ekipten çıkmış: takvim eski nöbetlerde
    sessizce donmasın, bugüne tek bir 'yenileyin' notu düşsün."""
    today = now_tr().date()
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Nobeting//TR", "CALSCALE:GREGORIAN",
             "X-WR-CALNAME:Nöbetlerim", "BEGIN:VEVENT", f"UID:{_hash(token)[:20]}-yenile@nobeting",
             f"DTSTAMP:{today:%Y%m%d}T000000Z", f"DTSTART;VALUE=DATE:{today:%Y%m%d}",
             f"DTEND;VALUE=DATE:{today + timedelta(days=1):%Y%m%d}",
             "SUMMARY:" + _ics_escape("Nöbet takvimi güncellenmiyor: ekip bağlantısından aboneliği yenileyin"),
             "END:VEVENT", "END:VCALENDAR"]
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


# st.App rotayı açılışta bir kez alır; modül yeniden yüklense de güncel işlev çalışsın.
routes = [Route("/takvim/{token}.ics", lambda request: calendar_response(request), methods=["GET"])]

_nobet_loaded_stamp = os.stat(__file__).st_mtime_ns
