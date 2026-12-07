"""Space tools (owner B): box-editing model, floor plan import (DXF, SVG, image).

The GUI edits a single SpaceModel and reads/writes plan.json with save()/load().
All import functions return DraftResult(model, warnings, segments, dropped, extra).
DXF needs ezdxf and images need OpenCV, so each module imports them lazily.
"""
from .draft import DraftOptions, DraftResult
from .model import Box, Issue, SpaceDoor, SpaceModel, SpaceRoom


def import_dxf(*args, **kw):
    from .dxf_import import import_dxf as f
    return f(*args, **kw)


def import_svg(*args, **kw):
    from .svg_import import import_svg as f
    return f(*args, **kw)


def import_image(*args, **kw):
    from .image_import import import_image as f
    return f(*args, **kw)


__all__ = ["Box", "Issue", "SpaceDoor", "SpaceModel", "SpaceRoom", "DraftOptions", "DraftResult",
           "import_dxf", "import_svg", "import_image"]
