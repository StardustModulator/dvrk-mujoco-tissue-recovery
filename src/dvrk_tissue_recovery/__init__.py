"""Public entry points. Importing contracts and control keeps MuJoCo unloaded."""

__all__ = ["DVRKTissueEnv", "Specimen", "Trial", "CRTKArm", "CRTKJaw", "MoveHandle"]


def __getattr__(name: str):
    if name in ("DVRKTissueEnv", "Specimen", "Trial"):
        from . import sim
        return getattr(sim, name)
    if name in ("CRTKArm", "CRTKJaw", "MoveHandle"):
        from . import crtk
        return getattr(crtk, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
