"""Embed the animated HTML views (3D hospital, monitor wall, intake preview) in Streamlit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import streamlit as st


TEMPLATES = Path(__file__).resolve().parent / "templates"


def _html(template: str, payload: Dict[str, Any]) -> str:
    """Fill a trusted template with data.

    "<" is escaped so data can never close the <script> tag; the templates
    also HTML-escape every value they display.
    """
    source = (TEMPLATES / template).read_text(encoding="utf-8")
    data = json.dumps(payload).replace("<", "\\u003c")
    return source.replace("__PAYLOAD__", data)


def render_hospital_3d(payload: Dict[str, Any], height: int = 660) -> None:
    st.iframe(_html("hospital3d.html", payload), height=height,
              alt="3D floor plan of the emergency department")


def render_monitor_wall(payload: Dict[str, Any]) -> None:
    st.iframe(_html("monitors.html", payload), height="content",
              alt="Bedside monitors for all patients")


def render_intake_preview(payload: Dict[str, Any]) -> None:
    st.iframe(_html("intake_preview.html", payload), height="content",
              alt="Triage preview for the patient being admitted")
