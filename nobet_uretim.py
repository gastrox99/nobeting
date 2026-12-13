"""Liste oluşturma ve otomatik iyileştirme girişleri."""
import os
import streamlit as st
from nobet_algoritma import run_scheduling_core


def run_scheduling_algorithm_v98(isimler, sutunlar, df_unwanted_bool, gun_detaylari, min_bosluk, kisi_sayisi, forbidden_pairs=None, person_limits=None, df_preferred=None, initial_last_shift=None, history_special=None, fixed_assignments=None, history_total=None, history_holiday=None, together_pairs=None):
    progress_bar = st.progress(0)
    def _progress(n):
        if n % 10 == 0:
            progress_bar.progress(n)
    try:
        best_schedule, _ = run_scheduling_core(
            isimler, sutunlar, df_unwanted_bool, gun_detaylari,
            min_bosluk, kisi_sayisi, forbidden_pairs, person_limits, df_preferred,
            simulation_count=100, progress_callback=_progress,
            initial_last_shift=initial_last_shift, history_special=history_special,
            fixed_assignments=fixed_assignments,
            history_total=history_total, history_holiday=history_holiday,
            together_pairs=together_pairs,
        )
    except ValueError as exc:
        st.error(f"Liste oluşturulamadı. {exc}")
        return None
    finally:
        progress_bar.empty()

    if best_schedule is None:
        st.error("Liste oluşturulamadı. Mevcut çizelge değiştirilmedi.")
        return None

    return best_schedule

# Elle İyileştir 5 sn; kendiliğinden çalışanı her simülasyonda beklenmesin diye kısa.
AUTO_IMPROVE_SECONDS = 2.5


def auto_improve(schedule, *args, **kwargs):
    try:
        from nobet_iyilestir import improve_if_needed
    except ImportError:
        return schedule, False
    return improve_if_needed(schedule, *args, time_limit=AUTO_IMPROVE_SECONDS, **kwargs)


_nobet_loaded_stamp = os.stat(__file__).st_mtime_ns
