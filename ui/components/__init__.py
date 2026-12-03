"""Custom Streamlit components (plain HTML/JS, no build step)."""

import os

import streamlit.components.v1 as components

_DIR = os.path.dirname(os.path.abspath(__file__))

# Video player with keyboard marks for possession / passes; returns {clip, marks, nonce} on Save.
event_labeler = components.declare_component("event_labeler", path=os.path.join(_DIR, "event_labeler"))
