"""
Institution logos + author banner for Assignment 4 UI.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

_ASSET_DIR = Path(__file__).resolve().parent / "assets"
LOGO_BEIHANG = _ASSET_DIR / "beihang_university_logo.png"
LOGO_RCSSTEAP = _ASSET_DIR / "rcssteap_logo.png"


def _logo_on_white_tile(path: Path, max_height_px: int = 130) -> None:
    if not path.exists():
        return
    try:
        with Image.open(path) as im:
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            composed = Image.alpha_composite(bg, im).convert("RGB")
            buf = io.BytesIO()
            composed.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode()
    except Exception:
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()

    components.html(
        f"""
<div style="background:#ffffff;border-radius:10px;padding:8px 10px;text-align:center;box-sizing:border-box;">
  <img src="data:image/png;base64,{b64}" style="max-height:{max_height_px}px;width:100%;object-fit:contain;display:block;margin:0 auto;" alt="logo" />
</div>
        """,
        height=max_height_px + 28,
    )


def render_authors_banner() -> None:
    with st.container(border=True):
        c_logo1, c_logo2, c_text = st.columns([1.0, 1.0, 2.6])
        with c_logo1:
            if LOGO_BEIHANG.exists():
                _logo_on_white_tile(LOGO_BEIHANG, max_height_px=140)
            else:
                st.caption("Add app/assets/beihang_university_logo.png")
        with c_logo2:
            if LOGO_RCSSTEAP.exists():
                _logo_on_white_tile(LOGO_RCSSTEAP, max_height_px=140)
            else:
                st.caption("Add app/assets/rcssteap_logo.png")
        with c_text:
            st.markdown(
                """
**Beihang University** - *Beijing University of Aeronautics and Astronautics*  
**Regional Centre for Space Science and Technology Education in Asia and the Pacific (RCSSTEAP), China**

**Team:** Kodie Amo Kwame (**LS2525226**) - Sumara Alfred Salifu (**LS2525245**) - Peta Mimi Precious (**LS2525255**)
                """
            )
