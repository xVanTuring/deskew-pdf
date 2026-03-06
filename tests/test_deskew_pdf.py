"""Test module for deskew-pdf."""

import deskew_pdf


def test_hello():
    """Test the hello function."""
    result = deskew_pdf.hello()
    assert result == "Hello from deskew-pdf!"


def test_version():
    """Test the version is defined."""
    assert deskew_pdf.__version__ == "0.1.0"
