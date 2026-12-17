"""BOE corpus loader: unmodified BOE disposition XML -> Document."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date
from pathlib import Path

BOE_URL = "https://www.boe.es/diario_boe/xml.php?id={id}"


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    department: str
    published: date | None
    url: str
    paragraphs: tuple[str, ...]

    @property
    def text(self) -> str:
        return "\n".join(self.paragraphs)


@dataclass(frozen=True)
class Chunk:
    id: str  # "<doc-id>#<n>"
    doc_id: str
    title: str
    text: str

    @property
    def index_text(self) -> str:
        """Text used for indexing: the document title gives each chunk its context."""
        return f"{self.title}\n{self.text}"


def _clean(text: str) -> str:
    return text.replace("\u00a0", " ").strip()


def _text(root: ET.Element, path: str) -> str:
    el = root.find(path)
    return _clean("".join(el.itertext())) if el is not None else ""


def parse_boe(payload: bytes) -> Document:
    try:
        root = ET.fromstring(payload)
    except ET.ParseError as exc:
        raise ValueError(f"invalid XML: {exc}") from exc
    doc_id = _text(root, "metadatos/identificador")
    title = _text(root, "metadatos/titulo")
    if not doc_id or not title:
        raise ValueError("missing identificador or titulo")
    raw = _text(root, "metadatos/fecha_publicacion")
    try:
        published: date | None = date(int(raw[:4]), int(raw[4:6]), int(raw[6:8]))
    except ValueError:
        published = None
    paragraphs = tuple(t for p in root.findall("texto//p") if (t := _clean("".join(p.itertext()))))
    notes = tuple(t for n in root.findall("analisis/notas/nota") if (t := _clean(n.text or "")))
    return Document(
        id=doc_id,
        title=title,
        department=_text(root, "metadatos/departamento"),
        published=published,
        url=BOE_URL.format(id=doc_id),
        paragraphs=notes + paragraphs,
    )


def load_corpus(directory: str | Path) -> list[Document]:
    """Load every ``*.xml`` in ``directory`` sorted by id."""
    files = sorted(Path(directory).glob("*.xml"))
    if not files:
        raise FileNotFoundError(f"no BOE XML files in {directory}")
    return sorted((parse_boe(f.read_bytes()) for f in files), key=lambda d: d.id)
