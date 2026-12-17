"""Parse EPUB content and navigation, including legacy HTML entities."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from html.entities import name2codepoint
from xml.parsers.expat import errors as xml_errors

_HTML_ENTITY = re.compile(rb"<!--.*?-->|<!\[CDATA\[.*?\]\]>|<\?.*?\?>|&([A-Za-z][A-Za-z0-9]*);", re.DOTALL)


def _xml_character_reference(match: re.Match[bytes]) -> bytes:
    name = match[1]
    if name is not None:
        codepoint = name2codepoint.get(name.decode("ascii"))
        if codepoint is not None:
            return f"&#{codepoint};".encode("ascii")
    return match[0]


def parse_epub_xml(data: bytes) -> ET.Element:
    try:
        return ET.fromstring(data)
    except ET.ParseError as exc:
        if exc.code != xml_errors.codes[xml_errors.XML_ERROR_UNDEFINED_ENTITY]:
            raise
    # Legacy EPUBs sometimes use HTML entities without declaring them in XHTML.
    return ET.fromstring(_HTML_ENTITY.sub(_xml_character_reference, data))
