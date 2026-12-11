"""views - one module per workflow step, each exposing render() -> None.

Deliberately NOT named pages/: Streamlit would auto-generate its own
multipage navigation from a pages/ folder, which we replace with the custom
sidebar stepper in app.py.
"""
