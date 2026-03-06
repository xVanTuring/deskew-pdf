"""deskew-pdf: A Python project for deskewing PDF files."""

__version__ = "0.1.0"

from deskew_pdf.projection import deskew, deskew_with_min_area_rect

__all__ = ["deskew", "deskew_with_min_area_rect"]
