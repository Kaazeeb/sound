"""Speech Sound Lab; importing the package does not initialize audio hardware."""

__version__ = "0.2.0"
__all__ = ["AnalysisParams", "AnalysisResult", "analyze_audio", "__version__"]


def __getattr__(name):
    if name in {"AnalysisParams", "AnalysisResult", "analyze_audio"}:
        from . import analysis

        return getattr(analysis, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
