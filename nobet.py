"""Streamlit arayüzü ve kişisel iCalendar abonelikleri."""
from pathlib import Path

if __name__ == "__main__":
    import runpy
    runpy.run_path(str(Path(__file__).with_name("nobet_ui.py")))
else:
    import streamlit as st
    import nobet_abonelik
    app = st.App("nobet_ui.py", routes=nobet_abonelik.routes)
    nobet_abonelik.active = True
