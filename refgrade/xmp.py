"""Export slider values as a Lightroom / Camera Raw preset (.xmp).

The file follows Adobe's preset format (a ``crs`` settings block with a name
and group). Copy it into Lightroom Classic via *Presets > Import Presets*.

Two things to know when reading the numbers in Lightroom:

* The values are the ones RefGrade's own renderer used. Lightroom's sliders
  follow Adobe's private maths, so the same numbers give a similar but not
  pixel-identical result there.
* White balance is written as *incremental* temperature/tint, which Lightroom
  applies to non-RAW files (JPEG/TIFF). For a RAW file Lightroom wants an
  absolute Kelvin value, which depends on the camera and cannot be known from
  a reference image alone.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from xml.sax.saxutils import escape

from torch import Tensor

from . import sliders as S

# RefGrade slider name -> Camera Raw setting name
_CRS_NAMES = {
    "exposure": "Exposure2012",
    "temperature": "IncrementalTemperature",
    "tint": "IncrementalTint",
    "contrast": "Contrast2012",
    "highlights": "Highlights2012",
    "shadows": "Shadows2012",
    "whites": "Whites2012",
    "blacks": "Blacks2012",
    "saturation": "Saturation",
    "vibrance": "Vibrance",
    **{f"hue_{b}": f"HueAdjustment{b.capitalize()}" for b in S.HSL_BANDS},
    **{f"sat_{b}": f"SaturationAdjustment{b.capitalize()}" for b in S.HSL_BANDS},
}


def crs_settings(theta: Tensor) -> dict[str, str]:
    """The 26 sliders as Camera Raw attribute strings, e.g. ``{'Exposure2012': '+0.35'}``."""
    out = {}
    for name, value in S.to_lightroom(theta).items():
        out[_CRS_NAMES[name]] = f"{value:+.2f}" if name == "exposure" else f"{int(value):+d}"
    return out


def _alt(tag: str, text: str) -> str:
    return (
        f"   <crs:{tag}>\n    <rdf:Alt>\n"
        f'     <rdf:li xml:lang="x-default">{escape(text)}</rdf:li>\n'
        f"    </rdf:Alt>\n   </crs:{tag}>\n"
    )


def theta_to_xmp(theta: Tensor, name: str = "RefGrade", group: str = "RefGrade") -> str:
    """Build the preset file contents."""
    header = {
        "PresetType": "Normal",
        "Cluster": "",
        "UUID": uuid.uuid4().hex.upper(),
        "SupportsAmount": "False",
        "SupportsColor": "True",
        "SupportsMonochrome": "True",
        "SupportsHighDynamicRange": "True",
        "SupportsNormalDynamicRange": "True",
        "SupportsSceneReferred": "True",
        "SupportsOutputReferred": "True",
        "CameraModelRestriction": "",
        "Copyright": "",
        "ContactInfo": "",
        "Version": "15.0",
        "ProcessVersion": "11.0",
    }
    attributes = {**header, **crs_settings(theta), "HasSettings": "True"}
    lines = "\n".join(f'   crs:{k}="{escape(v, {chr(34): "&quot;"})}"' for k, v in attributes.items())
    return (
        '<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="RefGrade">\n'
        ' <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
        '  <rdf:Description rdf:about=""\n'
        '    xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"\n'
        f"{lines}>\n"
        f"{_alt('Name', name)}"
        f"{_alt('ShortName', '')}"
        f"{_alt('SortName', '')}"
        f"{_alt('Group', group)}"
        f"{_alt('Description', 'Estimated by RefGrade from a reference image')}"
        "  </rdf:Description>\n"
        " </rdf:RDF>\n"
        "</x:xmpmeta>\n"
    )


def save_xmp(theta: Tensor, path: str | Path, name: str | None = None, group: str = "RefGrade") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(theta_to_xmp(theta, name=name or path.stem, group=group), encoding="utf-8")
    return path
