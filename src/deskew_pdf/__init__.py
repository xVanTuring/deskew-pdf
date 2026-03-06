"""deskew-pdf: A Python project for deskewing PDF files."""

__version__ = "0.1.0"

from deskew_pdf.pdf_processor import (
    images_to_pdf,
    pdf_to_images,
    pil_to_opencv,
    process_pdf,
    resize_to_original,
)
from deskew_pdf.projection import (
    center_content,
    crop_to_content,
    deskew,
    deskew_with_centering,
    deskew_with_crop,
    deskew_with_min_area_rect,
)

__all__ = [
    "deskew",
    "deskew_with_centering",
    "deskew_with_crop",
    "deskew_with_min_area_rect",
    "crop_to_content",
    "center_content",
    "process_pdf",
    "pdf_to_images",
    "images_to_pdf",
    "pil_to_opencv",
    "resize_to_original",
]
