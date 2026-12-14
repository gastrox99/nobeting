# -*- coding: utf-8 -*-
"""Tablo Görünümü sekmesi: tercih boyama ve elle nöbet atama tablosu."""
from datetime import date
from functools import partial

import pandas as pd
import streamlit as st

from nobet_core import (
    PREF_LEAVE, PREF_UNAVAILABLE,
    active_locks,
    escape_html,
    get_preference_grid_legend,
    get_preference_grid_state,
    name_column_width,
    normalize_preference_grid,
    parse_holiday_days,
    redo_history_state,
    short_display_names,
    undo_history_state,
    update_locked_cells,
    use_compact_schedule_editor,
)
from nobet_durum import current_state_snapshot, restore_snapshot, save_undo_state
from nobet_stil import grid_css

# Tablo hücrelerinin tek öğe olarak çizimi (st.components.v2). Satır ve hücreler
# Streamlit sütunlarıyla aynı yapıda (stHorizontalBlock/stColumn/stButton) üretilir;
# böylece nobet_stil.grid_css'teki renk, kilit ve telefon kuralları aynen geçerli kalır.
# Streamlit her dokunuşta sayfadaki tüm öğeleri yeniden çizdiği için hücre başına
# düğme (~1.250 öğe) telefonda dokunuş başına saniyeler sürüyordu.
GRID_TAPS_KEPT = 1000

_GRID_CSS = """
.nobet-grid { display: flex; flex-direction: column; gap: 1rem; }
.nobet-grid [data-testid="stHorizontalBlock"] { display: flex; gap: 0; width: 100%; box-sizing: border-box; }
.nobet-grid [data-testid="stColumn"] { flex: 1 1 0; min-width: 0; box-sizing: border-box; }
.nobet-grid .stButton > button {
    font-family: inherit; cursor: pointer; touch-action: manipulation; user-select: none;
    -webkit-user-select: none; -webkit-tap-highlight-color: transparent; box-sizing: border-box; margin: 0;
}
.nobet-grid .stButton > button.grid-bekliyor { opacity: 0.5; }
/* Eski düğmelerde simge kalın değildi (Streamlit etiketi kendi yazı ağırlığını taşıyordu). */
.nobet-grid .grid-sembol { font-weight: 400; font-size: 14px; }
/* Başlık satırı eskisi gibi alçak: gün adları satırın altına taşar, ilk satır yerinde kalır. */
.nobet-grid > [data-testid="stHorizontalBlock"]:first-child { height: 23px; align-items: flex-start !important; }
.nobet-grid > [data-testid="stHorizontalBlock"]:first-child > [data-testid="stColumn"] { height: 22px; }
"""

# Dokunuşlar sırayla biriktirilir ve her seferinde hepsi gönderilir: önceki çizim
# sürerken gelen dokunuş kaybolmaz. Sunucu son gelen listedeki kimlikleri ("done")
# geri yollar; onlar listeden düşer. Yanıt gelmezse 2,5 sn sonra yeniden gönderilir.
# Parmak hücreye basılıyken tablo baştan çizilirse basılan düğme yerinden sökülür ve
# tarayıcı tıklamayı göndermez; bu yüzden basılıyken gelen çizim bırakılana kadar bekler
# (en çok 10 sn: bırakma olayı hiç gelmezse tablo donup kalmasın).
_GRID_JS = """
export default function (component) {
  const { parentElement, data, setTriggerValue } = component;
  const host = parentElement;
  host.__nobet = { data, setTriggerValue };
  const samePeriod = (t) => String(t.period) === String(data.period);
  const send = () => {
    const now = Date.now();
    host.__pending.forEach((t) => { t.sent = now; });
    host.__nobet.setTriggerValue('taps', host.__pending.map(({ sent, ...tap }) => tap));
    clearTimeout(host.__timer);
    host.__timer = setTimeout(() => { if (host.isConnected && host.__pending.length) send(); }, 2500);
  };
  let root = host.querySelector('.nobet-grid');
  if (!root) {
    root = document.createElement('div');
    root.className = 'nobet-grid';
    host.appendChild(root);
    host.__pending = [];
    host.__seq = 0;
    host.__pressedAt = 0;
    const release = () => setTimeout(() => {
      host.__pressedAt = 0;
      if (host.__repaint) { host.__repaint = false; host.__paint(); }
    }, 0);
    // Sayfa dokunuş sırasında kayarsa pointerup yine basılan düğmeye gelir.
    // Kullanıcının kendisi sürüklerse yakalamayı bırak, normal kaydırma çalışsın.
    root.addEventListener('pointerdown', (event) => {
      const button = event.target.closest('button[data-i]');
      if (!button || !event.isPrimary || event.button !== 0) return;
      host.__pressedAt = Date.now();
      host.__press = [event.clientX, event.clientY, root.__axes];
      button.setPointerCapture(event.pointerId);
    });
    root.addEventListener('pointermove', (event) => {
      const button = event.target.closest('button[data-i]');
      if (!button || !button.hasPointerCapture(event.pointerId) || !host.__press) return;
      const [x, y] = host.__press;
      if (Math.hypot(event.clientX - x, event.clientY - y) > 10) {
        button.releasePointerCapture(event.pointerId);
      }
    });
    // Bırakma tablonun dışında olsa da yakalansın (belge düzeyinde dinlenir).
    document.addEventListener('pointerup', release, true);
    document.addEventListener('pointercancel', release, true);
    root.addEventListener('click', (event) => {
      const button = event.target.closest('button[data-i]');
      if (!button) return;
      const cur = host.__nobet;
      if (event.detail && host.__press && host.__press[2] !==
          JSON.stringify([cur.data.period, cur.data.mode, cur.data.people, cur.data.cols])) return;
      const p = cur.data.people[Number(button.dataset.i)];
      const c = cur.data.cols[Number(button.dataset.j)];
      const adding = cur.data.mode === 'atama' && button.dataset.assigned === '0';
      if (adding && button.dataset.block === 'leave') {
        window.alert(p + ' ' + c + ' tarihinde izinli. Nöbet atanamaz.');
        return;
      }
      const confirmed = adding && button.dataset.block === 'unavailable';
      if (confirmed && !window.confirm(p + ' ' + c + ' tarihinde müsait değil. İstisna olarak nöbet atamayı onaylıyor musunuz?')) return;
      host.__seq += 1;
      host.__pending.push({
        id: Date.now().toString(36) + '-' + host.__seq + '-' + Math.random().toString(36).slice(2, 6),
        p, c, confirmed,
        mode: cur.data.mode,
        period: cur.data.period,
        sent: Date.now(),
      });
      button.classList.add('grid-bekliyor');
      send();
    });
  }
  const done = new Set(data.done || []);
  host.__pending = host.__pending.filter((t) => !done.has(t.id) && t.mode === data.mode && samePeriod(t));
  host.__paint = () => {
    const cur = host.__nobet.data;
    if (root.__html !== cur.html) {
      // Aynı ay ve ekipte düğmeleri yerinde tut. Yeniden çizim, basış ile
      // click arasında DOM düğmesini söküp bekleyen dokunuşu düşürmesin.
      const axes = JSON.stringify([cur.period, cur.mode, cur.people, cur.cols]);
      if (root.__axes !== axes) {
        root.innerHTML = cur.html;
        root.__axes = axes;
      } else {
        const next = document.createElement("div");
        next.innerHTML = cur.html;
        root.firstElementChild.replaceWith(next.firstElementChild.cloneNode(true));
        for (let i = 1; i < next.children.length; i++) {
          const row = root.children[i], fresh = next.children[i];
          row.firstElementChild.replaceWith(fresh.firstElementChild.cloneNode(true));
          for (let j = 1; j < fresh.children.length; j++) {
            const cell = row.children[j], updated = fresh.children[j];
            cell.firstElementChild.className = updated.firstElementChild.className;
            const mark = cell.querySelector(".grid-sembol");
            const symbol = updated.querySelector(".grid-sembol").textContent;
            if (mark.textContent !== symbol) mark.textContent = symbol;
          }
        }
      }
      root.__html = cur.html;
    }
    root.querySelectorAll(".grid-bekliyor").forEach(b => b.classList.remove("grid-bekliyor"));
    for (const t of host.__pending) {
      const i = cur.people.indexOf(t.p);
      const j = cur.cols.indexOf(t.c);
      const button = root.querySelector('button[data-i="' + i + '"][data-j="' + j + '"]');
      if (button) button.classList.add('grid-bekliyor');
    }
  };
  if (Date.now() - host.__pressedAt < 10000) host.__repaint = true;
  else host.__paint();
  if (!host.__pending.length) clearTimeout(host.__timer);
}
"""

_grid_component = st.components.v2.component(
    "nobet_tablo_hucreleri", css=_GRID_CSS, js=_GRID_JS, isolate_styles=False,
)


def _grid_row_html(cells):
    """Bir tablo satırı: Streamlit sütun yapısını taklit eder (CSS kuralları bu yapıya göre)."""
    return (
        '<div data-testid="stHorizontalBlock">'
        + "".join(f'<div data-testid="stColumn">{cell}</div>' for cell in cells)
        + "</div>"
    )


def apply_grid_taps(state, taps, save_undo):
    """Tablodan gelen dokunuşları işler; yeni nöbet eklenen/kaldırılan hücreleri döner.

    Her dokunuş kimliğiyle bir kez işlenir (tarayıcı bekleyenleri yeniden gönderebilir).
    Başka moda, başka aya, kilitli aya ya da artık olmayan kişi/güne ait dokunuş yok sayılır.
    """
    done = list(state.get("grid_taps_done") or [])
    seen = []
    period = list(state.get("loaded_period") or [])
    mode = state.get("edit_mode")
    toggled = []
    for tap in taps if isinstance(taps, list) else []:
        if not isinstance(tap, dict) or not tap.get("id"):
            continue
        seen.append(str(tap["id"]))
        if seen[-1] in done:
            continue
        done.append(seen[-1])
        person, col = tap.get("p"), tap.get("c")
        schedule, prefs = state.get("schedule_bool"), state.get("pref_df")
        if (
            state.get("ay_kilitli")
            or tap.get("mode") != mode or list(tap.get("period") or []) != period
            or schedule is None or prefs is None
            or person not in schedule.index or col not in schedule.columns
            or person not in prefs.index or col not in prefs.columns
        ):
            continue
        if mode != "tercih" and not schedule.at[person, col]:
            status = prefs.at[person, col]
            if status == PREF_LEAVE or (status == PREF_UNAVAILABLE and tap.get("confirmed") is not True):
                continue
        save_undo()
        if mode == "tercih":
            prefs.at[person, col] = state.get("paint_color", 0)
        else:
            schedule.at[person, col] = not schedule.at[person, col]
            now_on = bool(schedule.at[person, col])
            state["locked_cells"] = update_locked_cells(
                state.get("locked_cells"),
                [(person, col)] if now_on else [],
                [] if now_on else [(person, col)],
            )
            toggled.append((person, col))
    state["grid_taps_done"] = done[-GRID_TAPS_KEPT:]
    # Tarayıcıya geri bildirilir: gönderdiği listenin tamamı alındı.
    state["grid_taps_seen"] = seen
    return toggled


def _on_grid_taps(widget_key, queue_assignment_warnings):
    # Geri çağırma sayfa çizilmeden önce çalışır: tablo, sayılar ve kayıt aynı çalıştırmada güncellenir.
    taps = (st.session_state.get(widget_key) or {}).get("taps")
    toggled = apply_grid_taps(st.session_state, taps, save_undo_state)
    if toggled:
        queue_assignment_warnings(toggled)


@st.fragment
def _render_palette(color_info):
    # Renk seçimi yalnız boyanacak rengi değiştirir; sayfanın geri kalanı yeniden
    # çizilmez (telefonda araç seçimi ~3 sn sürüyordu).
    color_cols = st.container(key="paint-palette").columns(len(color_info))
    for i, (val, label) in enumerate(color_info):
        with color_cols[i]:
            btn_type = "primary" if st.session_state.paint_color == val else "secondary"
            # Geri çağırma çizimden önce çalışır: ikinci bir çalıştırma gerekmez ve
            # sayfanın tamamı çizilirken basılırsa da hata vermez.
            st.button(label, key=f"color_{val}", type=btn_type,
                      on_click=st.session_state.update, kwargs={"paint_color": val})


def render_grid_tab(isimler, sutunlar, gun_detaylari, yil, ay, today_date, ui,
                    person_colors, conflict_cells, queue_assignment_warnings):
    if st.session_state.get("ay_kilitli"):
        st.session_state.reset_pending = False
        st.info("🔒 Bu ay kilitli; yalnızca görüntülenir. Değiştirmek için ayın üstündeki 🔓 düğmesiyle kilidi açın.")
        st.dataframe(st.session_state.schedule_bool.replace({True: "●", False: ""}), width="stretch")
        return
    # Mode selector and paint color
    mode_cols = st.columns([2, 3])
    with mode_cols[0]:
        # Simülasyondan sonra düzeltme yapılacağı için tablo Nöbet Ata moduna geçer
        # (tercih modunda dokunulan hücre nöbet yerine tercih boyuyordu).
        if st.session_state.pop("switch_to_assign_mode", False):
            st.session_state.mode_radio = "✏️ Nöbet Ata/Kaldır"
            st.toast("Düzenleme modu Nöbet Ata/Kaldır'a geçti. Tercih işaretlemek için Tercih Belirle'yi seçin.",
                     icon="✏️")
        edit_mode = st.radio(
            "Düzenleme Modu:",
            ["🎨 Tercih Belirle", "✏️ Nöbet Ata/Kaldır"],
            horizontal=True,
            key="mode_radio"
        )
        st.session_state.edit_mode = "tercih" if "Tercih" in edit_mode else "atama"

    with mode_cols[1]:
        if st.session_state.edit_mode == "tercih":
            color_info = [
                (0, "⬜Nötr"),
                (1, "🟩Tercih"),
                (2, "🟨Kaçın"),
                (3, "🟥İzin"),
                (4, "🟪Müsait Değil"),
            ]
            if 'paint_color' not in st.session_state:
                st.session_state.paint_color = 0
            _render_palette(color_info)
            st.caption("Tercih: bu güne nöbet yazılsın. Kaçın: mümkünse yazılmasın. "
                       "İzin: nöbet yazılmaz, o iş günü mesaiden düşer. "
                       "Müsait Değil: nöbet yazılmaz, mesaiden düşmez.")
        else:
            st.caption("Hücreye dokununca nöbet eklenir ya da kalkar. Elle eklenen nöbetler "
                       "(sarı çerçeve) yeni liste oluştururken korunur.")
        st.caption("İsmin altındaki rozet: toplam nöbet · HS (hafta sonu/tatil) nöbeti.")

    # Onayı açıldığı ayla sınırla. Ay değişince eski onay kullanılamaz.
    pending = st.session_state.get("reset_pending") == (yil, ay)
    if not pending:
        st.session_state.reset_pending = False
    action_cols = st.container(key="grid-actions").columns([2, 2, 1, 1, 1])
    with action_cols[0]:
        if st.button("Liste oluştur", type="primary", width="stretch"):
            st.session_state.run_simulation = True
    with action_cols[1]:
        if st.button(
            "✨ İyileştir", width="stretch",
            disabled=not bool(st.session_state.schedule_bool.values.any()),
            help="Mevcut listeden başlayıp birkaç saniye içinde daha adilini arar. "
                 "Kurallar ve kilitli nöbetler aynen korunur; hafta sonu/tatil, Cuma ve "
                 "toplam dengesi kötüleşmez. Beğenmezseniz Geri ile dönebilirsiniz.",
        ):
            st.session_state.run_improve = True
    with action_cols[2]:
        if st.button("↩️ Geri", width="stretch", disabled=len(st.session_state.undo_history)==0):
            _snap = undo_history_state(st.session_state, current_state_snapshot())
            if _snap is not None:
                restore_snapshot(_snap, sutunlar, gun_detaylari)
                st.session_state.save_action = "Geri"
                st.rerun()
    with action_cols[3]:
        if st.button("↪️ İleri", width="stretch", disabled=len(st.session_state.redo_history)==0):
            _snap = redo_history_state(st.session_state, current_state_snapshot())
            if _snap is not None:
                restore_snapshot(_snap, sutunlar, gun_detaylari)
                st.session_state.save_action = "İleri"
                st.rerun()

    with action_cols[4]:
        if pending:
            if st.button("Vazgeç", width="stretch"):
                st.session_state.reset_pending = False
                st.rerun()
        else:
            with st.popover("Diğer", width="stretch"):
                if st.button("Sıfırla", width="stretch"):
                    st.session_state.reset_pending = (yil, ay)
                    st.rerun()

    if pending:
        st.warning(f"{ay:02}/{yil} taslağında neleri silmek istiyorsunuz? "
                   "Nöbet kilitleri de kalkar. Geri ile işlemi geri alabilirsiniz.")
        left, right = st.columns(2)
        shifts = left.button("Yalnız nöbetleri sil", width="stretch")
        all_data = right.button("Tercih ve izinleri de sil", width="stretch")
        if shifts or all_data:
            save_undo_state("Taslağı temizle")
            if all_data:
                st.session_state.pref_df = pd.DataFrame(0, index=isimler, columns=sutunlar)
                st.session_state.hidden_people = {}
            st.session_state.schedule_bool = pd.DataFrame(False, index=isimler, columns=sutunlar)
            st.session_state.locked_cells = set()
            st.session_state.cached_rows_liste = None
            st.session_state.should_regenerate_assignments = True
            st.session_state.reset_pending = False
            st.rerun()

    if st.session_state.edit_mode == "tercih":
        _render_quick_entry(isimler, sutunlar, gun_detaylari)

    # Dynamic column background CSS
    col_bg_css_parts = []
    grid_css_selector = (
        ".st-key-preference-grid"
        if st.session_state.edit_mode == "tercih"
        else ".st-key-schedule-grid"
    )
    for _i, _col in enumerate(sutunlar):
        _idx = _i + 2
        _info = gun_detaylari[_col]
        _is_today = (date(yil, ay, _info['day_num']) == today_date)
        if _is_today:
            col_bg_css_parts.append(
                f"{grid_css_selector} [data-testid='stHorizontalBlock'] > :is([data-testid='column'],[data-testid='stColumn']):nth-child({_idx})"
                f"{{ background:{ui['today_bg']}!important; border-radius:6px; outline:2px solid #f59e0b; }}"
            )
        elif _info['holiday']:
            col_bg_css_parts.append(
                f"{grid_css_selector} [data-testid='stHorizontalBlock'] > :is([data-testid='column'],[data-testid='stColumn']):nth-child({_idx})"
                f"{{ background:{ui['holiday_bg']}!important; border-radius:6px; }}"
            )
        elif _info['weekend']:
            col_bg_css_parts.append(
                f"{grid_css_selector} [data-testid='stHorizontalBlock'] > :is([data-testid='column'],[data-testid='stColumn']):nth-child({_idx})"
                f"{{ background:{ui['weekend_bg']}!important; border-radius:6px; }}"
            )
    col_bg_css = "\n".join(col_bg_css_parts)
    # Rozet "6 · 2 HS" (toplam · hafta sonu/tatil) için yer ayrılır.
    name_col_px = name_column_width(isimler, maximum=240, badge_px=56)

    st.markdown(grid_css(ui, name_col_px, col_bg_css), unsafe_allow_html=True)

    grid_key = "preference-grid" if st.session_state.edit_mode == "tercih" else "schedule-grid"
    grid_container = st.container(key=grid_key, border=False)

    tr_gunler_short = {0:"Pzt", 1:"Sal", 2:"Çar", 3:"Per", 4:"Cum", 5:"Cmt", 6:"Paz"}
    _compact_editor = use_compact_schedule_editor(len(isimler), len(sutunlar))

    def _day_header_html():
        _parts = [(
            f"<div class='grid-head' style='font-size:12px;font-weight:700;color:{ui['muted']};padding:2px 4px;'"
            " title='Kişi · toplam nöbet · hafta sonu/tatil (HS) nöbeti'>Kişi · Nöbet</div>"
        )]
        for col in sutunlar:
            day_num = gun_detaylari[col]['day_num']
            day_name = tr_gunler_short[date(yil, ay, day_num).weekday()]
            if date(yil, ay, day_num) == today_date:
                num_style = f"color:{ui['today_text']};font-weight:800;font-size:15px;"
                name_style = f"color:{ui['today_text']};font-size:11px;"
            elif gun_detaylari[col]['holiday']:
                num_style = f"color:{ui['holiday_text']};font-weight:700;font-size:14px;"
                name_style = f"color:{ui['holiday_text']};font-size:11px;"
            elif gun_detaylari[col]['weekend']:
                num_style = f"color:{ui['weekend_text']};font-weight:700;font-size:14px;"
                name_style = f"color:{ui['weekend_text']};font-size:11px;"
            else:
                num_style = f"color:{ui['day_text']};font-size:14px;"
                name_style = f"color:{ui['muted']};font-size:11px;"
            # Bugün sarı çerçeve, tatil kırmızı renkle belli; rozet eklenmez
            # (dar sütunda rakamı ikiye bölüyordu).
            _parts.append(
                f"<div style='text-align:center;line-height:1.35;padding:2px 0;'>"
                f"<div style='{num_style}white-space:nowrap;'>{day_num}</div>"
                f"<div style='{name_style}'>{day_name}</div>"
                f"</div>"
            )
        return _grid_row_html(_parts)

    if _compact_editor:
        st.caption(
            "⚡ Büyük çizelge hızlı düzenleme modunda. Hücre başına ayrı buton yerine "
            "tek tablo kullanılır; bu nedenle düzenlemeler daha akıcı kalır."
        )
        if st.session_state.edit_mode == "tercih":
            st.caption("Tercih kodları: 0 = boş, 1 = tercih, 2 = kaçınma, 3 = izin (mesaiden düşer), 4 = müsait değil")
            _compact_pref = st.data_editor(
                st.session_state.pref_df,
                width="stretch",
                key="large_schedule_preference_editor",
                num_rows="fixed",
            )
            _normalized_pref = normalize_preference_grid(_compact_pref)
            if _normalized_pref is None:
                st.error("Tercih hücrelerinde yalnızca 0, 1, 2, 3 veya 4 tam sayıları kullanılabilir.")
            elif not _normalized_pref.equals(st.session_state.pref_df):
                save_undo_state()
                st.session_state.pref_df = _normalized_pref
                st.rerun()
        else:
            pending = st.session_state.pop("compact_confirm", None)
            if pending and pending[:2] == (yil, ay):
                st.warning(f"{pending[2]} {pending[3]} tarihinde müsait değil. İstisnayı onaylamak için aynı hücreyi tekrar işaretleyin.")
                st.session_state.compact_confirm = pending
            if notice := st.session_state.pop("compact_leave", None):
                st.warning(notice)
            _compact_schedule = st.data_editor(
                st.session_state.schedule_bool,
                width="stretch",
                key=f"large_schedule_assignment_editor_{st.session_state.get('compact_revision', 0)}",
                num_rows="fixed",
            )
            if not _compact_schedule.equals(st.session_state.schedule_bool):
                st.session_state.pop("compact_confirm", None)
                rejected = False
                for person in isimler:
                    for col in sutunlar:
                        if not _compact_schedule.at[person, col] or st.session_state.schedule_bool.at[person, col]:
                            continue
                        status = st.session_state.pref_df.at[person, col]
                        request = (yil, ay, person, col)
                        if status == PREF_LEAVE:
                            st.session_state.compact_leave = f"{person} {col} tarihinde izinli. Nöbet atanamaz."
                        elif status == PREF_UNAVAILABLE and pending != request:
                            st.session_state.compact_confirm = request
                        else:
                            continue
                        _compact_schedule.at[person, col] = False
                        rejected = True
                if rejected:
                    st.session_state.compact_revision = st.session_state.get("compact_revision", 0) + 1
                    if _compact_schedule.equals(st.session_state.schedule_bool):
                        st.rerun()
                save_undo_state()
                _previous_schedule = st.session_state.schedule_bool
                st.session_state.schedule_bool = _compact_schedule.astype(bool)
                _compact_cells = [(_p, _c) for _c in sutunlar for _p in isimler]
                st.session_state.locked_cells = update_locked_cells(
                    st.session_state.get("locked_cells"),
                    [x for x in _compact_cells
                     if bool(st.session_state.schedule_bool.at[x]) and not bool(_previous_schedule.at[x])],
                    [x for x in _compact_cells
                     if not bool(st.session_state.schedule_bool.at[x]) and bool(_previous_schedule.at[x])],
                )
                queue_assignment_warnings([
                    (_p, _c)
                    for _c in sutunlar
                    for _p in isimler
                    if bool(st.session_state.schedule_bool.at[_p, _c])
                    and not bool(_previous_schedule.at[_p, _c])
                ])
                st.rerun()
    else:
        _person_limits = st.session_state.get('person_limits', {})
        _short_names = short_display_names(isimler)
        _special_cols = [c for c in sutunlar if gun_detaylari[c]['weekend'] or gun_detaylari[c]['holiday']]
        _locked_now = active_locks(st.session_state.get("locked_cells"), st.session_state.schedule_bool)
        _rows = [_day_header_html()]
        for person in isimler:
            count = int(st.session_state.schedule_bool.loc[person].sum()) if person in st.session_state.schedule_bool.index else 0
            special_count = int(st.session_state.schedule_bool.loc[person, _special_cols].sum()) if (
                person in st.session_state.schedule_bool.index and _special_cols) else 0
            p_lim = _person_limits.get(person, {})
            min_l = p_lim.get('min', 0)
            max_l = p_lim.get('max', 999)
            out_of_limits = count < min_l or (max_l < 999 and count > max_l)
            # Koyu tonlar beyaz yazıyla 5:1; ⚠ renk körlüğünde de sınır dışını gösterir.
            badge_bg = "#b91c1c" if out_of_limits else "#15803d"
            pc = person_colors.get(person, "#e2e8f0")
            # Telefonda kısa ad ("Ayşe Y.") ve rozet alt satırda (CSS: .grid-name);
            # rozet: toplam · hafta sonu/tatil nöbeti.
            _cells = [(
                f"<div class='grid-name' style='font-size:13px;white-space:nowrap;padding:2px 4px;color:{ui['name_text']};"
                f"display:flex;flex-wrap:nowrap;align-items:center;gap:4px;min-height:30px;overflow:hidden;'"
                f" title='{escape_html(person)}: {count} nöbet, {special_count} hafta sonu/tatil'>"
                f"<span class='nm-dot' style='flex-shrink:0;width:11px;height:11px;border-radius:50%;"
                f"background:{pc};border:1px solid rgba(0,0,0,0.12);'></span>"
                f"<b class='nm-full' style='min-width:0;overflow:hidden;text-overflow:ellipsis;'>{escape_html(person)}</b>"
                f"<b class='nm-short' style='min-width:0;overflow:hidden;text-overflow:ellipsis;'>"
                f"{escape_html(_short_names.get(person, person))}</b>"
                f"<span class='nm-badge' style='flex-shrink:0;background:{badge_bg};color:#fff;border-radius:10px;"
                f"padding:1px 7px;font-size:11px;font-weight:700;'>{count}{' ⚠' if out_of_limits else ''}"
                f"<span style='font-weight:600;'> · {special_count} HS</span></span>"
                f"</div>"
            )]
            for i, col in enumerate(sutunlar):
                pref_val = st.session_state.pref_df.at[person, col] if person in st.session_state.pref_df.index else 0
                is_assigned = st.session_state.schedule_bool.at[person, col] if person in st.session_state.schedule_bool.index else False
                has_conflict = (person, col) in conflict_cells
                cell_state = get_preference_grid_state(
                    is_assigned,
                    pref_val,
                    has_conflict,
                )
                block = {PREF_LEAVE: "leave", PREF_UNAVAILABLE: "unavailable"}.get(pref_val, "")
                _cells.append(
                    f'<span class="preference-state {cell_state["css_class"]}'
                    f'{" cell-locked" if (person, col) in _locked_now else ""}" aria-hidden="true"></span>'
                    f'<div class="stButton"><button type="button" data-i="{len(_rows) - 1}" data-j="{i}" '
                    f'data-block="{block}" data-assigned="{int(is_assigned)}">'
                    f'<span class="grid-sembol">{cell_state["symbol"]}</span></button></div>'
                )
            _rows.append(_grid_row_html(_cells))
        _tap_key = f"nobet-grid-{st.session_state.edit_mode}"
        with grid_container:
            # Tablo tek öğe: dokunuş başına sayfa ~1.250 öğe yerine bir öğe çizer.
            # Dokunuşlar çizimden önce işlenir (_on_grid_taps), ikinci çalıştırma olmaz.
            _grid_component(
                data={
                    "html": "".join(_rows),
                    "people": list(isimler),
                    "cols": list(sutunlar),
                    "mode": st.session_state.edit_mode,
                    "period": [yil, ay],
                    "done": list(st.session_state.get("grid_taps_seen") or []),
                },
                key=_tap_key,
                on_taps_change=partial(_on_grid_taps, _tap_key, queue_assignment_warnings),
            )

    legend_container = st.container(key="preference-legend", border=False)
    _soft_style = {
        "neutral": (ui["free_bg"], ui["free_text"], f"1px solid {ui['free_border']}"),
        "preferred": (ui["soft_green_bg"], ui["soft_green_text"], "none"),
        "avoid": (ui["soft_amber_bg"], ui["soft_amber_text"], "none"),
        "unavailable": (ui["soft_red_bg"], ui["soft_red_text"], "none"),
        "not_available": (ui["soft_purple_bg"], ui["soft_purple_text"], "none"),
    }

    def _legend_item(_state, _label):
        if _state.get("soft"):
            _bg, _fg, _border = _soft_style[_state["key"]]
        elif _state["key"] == "assigned_neutral":
            _bg, _fg, _border = ui["assigned_bg"], ui["assigned_text"], "none"
        else:
            _bg, _fg, _border = _state["color"], "#ffffff", "none"
        return (
            f"<span style='display:inline-flex;align-items:center;gap:6px;margin:2px 12px 2px 0;'>"
            f"<span class='preference-legend-swatch swatch-{_state['key']}' style='background:{_bg};color:{_fg} !important;border:{_border};'>"
            f"{_state['symbol']}</span>"
            f"<span style='color:{ui['legend_text']};font-size:12px;'>{_label}</span></span>"
        )

    _legend_states = get_preference_grid_legend()
    _on = [x for x in _legend_states if not x.get("soft")]
    _off = [x for x in _legend_states if x.get("soft")]
    _row_label = f"style='color:{ui['muted']};font-size:11px;font-weight:700;letter-spacing:.04em;margin-right:10px;'"
    _legend_rows = (
        "<div style='display:flex;flex-direction:column;gap:4px;margin-top:6px;'>"
        f"<div style='display:flex;flex-wrap:wrap;align-items:center;'><span {_row_label}>NÖBETLİ</span>"
        + "".join(_legend_item(x, x["description"].replace("Atandı + ", "")) for x in _on)
        + "</div>"
        f"<div style='display:flex;flex-wrap:wrap;align-items:center;'><span {_row_label}>NÖBETSİZ</span>"
        + "".join(_legend_item(x, x["description"]) for x in _off)
        + "</div></div>"
    )
    # Masaüstünde açık; telefonda "🎨 Renkler" altında katlı (CSS: .legend-wide/.legend-fold).
    legend_container.markdown(
        f"<div class='legend-wide'>{_legend_rows}</div>"
        f"<details class='legend-fold'><summary style='cursor:pointer;color:{ui['legend_text']};font-size:13px;'>"
        f"🎨 Renkler</summary>{_legend_rows}</details>",
        unsafe_allow_html=True,
    )


# Hızlı giriş türleri: tablodaki boya düğmeleriyle aynı kodlar.
QUICK_ENTRY_TYPES = {"İzin": 3, "Müsait Değil": 4, "Tercih": 1, "Kaçın": 2, "Nötr (sil)": 0}


def apply_quick_entry(pref_df, person, days, value, gun_detaylari):
    """Kişinin verilen günlerine tercih kodunu yazar; değişen gün sayısını döner."""
    _by_day = {gun_detaylari[_c]["day_num"]: _c for _c in pref_df.columns if _c in gun_detaylari}
    _changed = 0
    for _day in sorted(days):
        _col = _by_day.get(_day)
        if _col is not None and int(pref_df.at[person, _col]) != value:
            pref_df.at[person, _col] = value
            _changed += 1
    return _changed


def _clear_quick_entry_days():
    # Kutuya yeni anahtar vermek, formda yazılıp gönderilmemiş metni de kesin siler.
    st.session_state.quick_entry_days_gen = st.session_state.get("quick_entry_days_gen", 0) + 1


def _render_quick_entry(isimler, sutunlar, gun_detaylari):
    """Kişi + gün aralığı ile tek seferde izin/tercih girişi (hücre hücre boyamaya ek)."""
    _notice = st.session_state.pop("quick_entry_notice", None)
    with st.expander("⚡ Hızlı giriş: kişi + günler", expanded=bool(_notice)):
        if _notice:
            getattr(st, _notice[0])(_notice[1])
        # Tek satır: etiketler gizli, kutuların içindeki yazı yol gösterir. Telefonda da
        # alt alta düşmez (nobet_stil .st-key-quick-entry).
        with st.container(key="quick-entry"):
            _cols = st.columns([3, 7], gap="small", vertical_alignment="center")
            # Kişi formun dışında: değişince önceki kişinin günleri temizlenir, yanlışlıkla
            # başka birine kaydedilmez. Tür seçimi bilerek korunur.
            _person = _cols[0].selectbox(
                "Kişi", isimler, key="quick_entry_person", on_change=_clear_quick_entry_days,
                label_visibility="collapsed",
            )
            # Form: yazarken sayfa yeniden çizilmez, yalnızca Uygula'da işlenir.
            with _cols[1].form("quick_entry_form", border=False):
                _fcols = st.columns([3, 3, 2], gap="small", vertical_alignment="center")
                _days_key = f"quick_entry_days_{st.session_state.get('quick_entry_days_gen', 0)}"
                _days_text = _fcols[0].text_input(
                    "Günler", placeholder="Gün: 3-9, 15", key=_days_key,
                    label_visibility="collapsed",
                )
                _kind = _fcols[1].selectbox(
                    "Tür", list(QUICK_ENTRY_TYPES), key="quick_entry_kind",
                    label_visibility="collapsed",
                )
                _submitted = _fcols[2].form_submit_button("Uygula", type="primary", width="stretch")
        if not _submitted:
            return
        _days, _invalid = parse_holiday_days(_days_text, len(sutunlar))
        if _invalid:
            st.session_state.quick_entry_notice = (
                "warning",
                f"⚠️ Şu günler anlaşılmadı: {', '.join(_invalid)}. Günleri 1-{len(sutunlar)} "
                "arasında tek gün (5) ya da aralık (3-9) olarak yazın; hiçbir şey değişmedi.",
            )
            st.rerun()
        if not _days or _person not in st.session_state.pref_df.index:
            st.session_state.quick_entry_notice = ("info", "Gün yazılmadı; hiçbir şey değişmedi.")
            st.rerun()
        save_undo_state()
        _changed = apply_quick_entry(
            st.session_state.pref_df, _person, _days, QUICK_ENTRY_TYPES[_kind], gun_detaylari,
        )
        _clear_quick_entry_days()
        st.session_state.quick_entry_notice = (
            "success",
            f"✅ {_person}: {_changed} gün {_kind.replace(' (sil)', '')} olarak işaretlendi. "
            "Beğenmezseniz ↩️ Geri ile alabilirsiniz.",
        )
        st.rerun()


def weekly_preview(rules, prefs, shifts, details, year, month, today):
    """Kayıtlı şablonlardan yalnızca gelecekteki boş hücreleri seç."""
    updates, conflicts = [], []
    for person in prefs.index:
        codes = rules.get(person)
        if not codes or person not in shifts.index:
            continue
        for col in prefs:
            day = date(year, month, details[col]["day_num"])
            value = codes[day.weekday()]
            if day <= today or not value or prefs.at[person, col] == value:
                continue
            if prefs.at[person, col] or shifts.at[person, col]:
                conflicts.append((person, col))
            else:
                updates.append((person, col, value))
    return updates, conflicts


def _weekly_panel(team, details, year, month, today):
    state = st.session_state
    rules = state.get("weekly_rules") or {}
    if not st.toggle("Haftalık çalışma kuralları", key="weekly_open"):
        return
    st.caption("Şablon kişiyle birlikte saklanır. Her ay önizleyip uygulayın. Müsait değil kesin engeldir. "
               "Tercih ve kaçın mümkün olduğunca gözetilir. Tüm günleri serbest kaydetmek şablonu siler.")
    labels = {0: "Serbest", 1: "Tercih", 2: "Kaçın", 4: "Müsait değil"}
    weekdays = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]
    person = st.selectbox("Kural sahibi", team, key="weekly_person")
    existing = rules.get(person, [0] * 7)
    with st.form(f"weekly_edit_{person}_{year}_{month}_{existing}"):
        values = []
        for i, day in enumerate(weekdays):
            if i in (0, 4):
                cols = st.columns(4 if i == 0 else 3)
            values.append(cols[i % 4].selectbox(day, list(labels), index=list(labels).index(existing[i]),
                                               format_func=labels.get, key=f"weekly_{person}_{i}_{existing}"))
        if st.form_submit_button("Şablonu kaydet"):
            updated = dict(rules)
            if any(values):
                updated[person] = values
            else:
                updated.pop(person, None)
            state.weekly_rules = updated
            st.rerun()
    if not any(p in rules for p in team):
        return
    st.caption("Yalnız kayıtlı şablonlar kullanılır. Bugün ve geçmiş günler, mevcut nöbetler, izinler ve "
               "tercihler korunur. Şablonu silmek önceden işlenen günleri değiştirmez.")
    scope = st.radio("Uygulanacak kişiler", ["Seçili kişi", "Tüm ekip"], horizontal=True, key="weekly_scope")
    active = rules if scope == "Tüm ekip" else {person: rules.get(person)}
    changes, conflicts = weekly_preview(active, state.pref_df, state.schedule_bool, details, year, month, today)
    if conflicts:
        st.text("Korunan günler · " + ", ".join(f"{p} {c}" for p, c in conflicts))
    if not changes:
        st.caption("Bu seçim için işlenecek yeni gün yok.")
        return
    st.dataframe(pd.DataFrame([{"Kişi": p, "Gün": c, "Kural": labels[v]} for p, c, v in changes]),
                 hide_index=True, width="stretch")
    import hashlib
    signature = hashlib.sha256(repr((year, month, changes)).encode()).hexdigest()
    if st.button(f"{month:02d}/{year} için {len(changes)} hücreye uygula", key="weekly_apply_" + signature):
        save_undo_state()
        for p, c, v in changes:
            state.pref_df.at[p, c] = v
        st.rerun()


def _personal_panel(team, details):
    from nobet_algoritma import full_weekends
    if not st.toggle("Kişisel nöbet sınırları", key="personal_limits_open"):
        return
    rules = st.session_state.get("work_rules") or {}
    st.caption(f"Bu sınırlar her ay geçerlidir. Bu ay {len(full_weekends(details))} tam hafta sonu var. "
               "Yalnız aynı ay içindeki cumartesi ve pazarın ikisi de nöbetsizse boş sayılır. "
               "Cuma sınırına resmî tatiller de dahildir. Ekip dinlenme süresi azaltılamaz.")
    labels = {"max_fridays": "En çok cuma", "free_weekends": "Boş hafta sonu",
              "rest_days": "Dinlenme (gün)", "before_leave": "İzin öncesi",
              "after_leave": "İzin sonrası", "half": "Ayın yarısı"}
    halves = ["Fark etmez", "İlk yarı (1–15)", "İkinci yarı (16–ay sonu)"]

    def display(entry, key):
        value = entry.get(key, entry.get("soft_" + key))
        if value is None:
            return "—"
        text = halves[value] if key == "half" else str(value)
        return text if key in entry else text + " (esnek)"

    rows = [{"Kişi": p, **{label: display(rules[p], k) for k, label in labels.items()}}
            for p in team if p in rules]
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    p = st.selectbox("Sınır konacak kişi", team, key="work_rule_owner")
    saved = rules.get(p, {})
    rule = {k.removeprefix("soft_"): v for k, v in saved.items()}
    with st.form(f"work_limits_{p}_{sorted(saved.items())}"):
        cap = st.selectbox("Ayda en fazla cuma nöbeti", ["Sınırsız", 0, 1, 2, 3, 4, 5],
                           index=rule.get("max_fridays", -1) + 1)
        free = st.selectbox("Ayda en az boş hafta sonu", list(range(6)), index=rule.get("free_weekends", 0))
        rest = st.selectbox("En az tam dinlenme günü", ["Ekip kuralı", *range(1, 8)],
                            index=rule.get("rest_days", 0))
        st.caption("İzin çevresindeki nöbetsiz takvim günleri izin veya mesai sayısını değiştirmez. "
                   "Müsait değil işaretleri bu süreyi başlatmaz. 0 seçerek kapatabilirsiniz.")
        before = st.selectbox("İzin öncesi nöbetsiz gün", list(range(8)), index=rule.get("before_leave", 0))
        after = st.selectbox("İzin sonrası nöbetsiz gün", list(range(8)), index=rule.get("after_leave", 0))
        half = st.selectbox("Nöbet tercih edilen dönem", halves, index=rule.get("half", 0))
        flexible = st.multiselect("Esnek uygulanacak hedefler", list(labels.values()),
                                  default=[v for k, v in labels.items() if "soft_" + k in saved
                                           or (k == "half" and k not in saved)])
        st.caption("Yalnız değer verdiğiniz hedefler uygulanır. Burada seçtikleriniz mümkünse karşılanır. "
                   "Diğerleri zorunludur. Zorunlu dönem seçilirse yalnız o yarıya nöbet yazılır. "
                   "İzin günleri her zaman korunur.")
        save = st.form_submit_button("Sınırları kaydet")
        clear = st.form_submit_button("Bu kişinin sınırlarını kaldır")
    if save or clear:
        updated = dict(rules)
        values = {}
        if isinstance(cap, int):
            values["max_fridays"] = cap
        if free:
            values["free_weekends"] = free
        if isinstance(rest, int):
            values["rest_days"] = rest
        if before:
            values["before_leave"] = before
        if after:
            values["after_leave"] = after
        if half != halves[0]:
            values["half"] = halves.index(half)
        values = {("soft_" + k if labels[k] in flexible else k): v for k, v in values.items()}
        if values and not clear:
            updated[p] = values
        else:
            updated.pop(p, None)
        st.session_state.work_rules = updated
        st.rerun()
