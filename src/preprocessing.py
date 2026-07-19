from __future__ import annotations

import html
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter


HEADING_TAGS = {"h1", "h2", "h3"}


def normalize_search_text(text: object) -> str:
    if not isinstance(text, str):
        return ""

    value = html.unescape(text)
    value = unicodedata.normalize("NFKC", value)
    value = value.replace("\xa0", " ")
    value = re.sub(r"[\u200b-\u200d\u2060\ufeff]", "", value)
    value = value.replace("–", "-").replace("—", "-").replace("−", "-")
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r" *\n *", "\n", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def table_to_text(table: object) -> str:
    rows: list[str] = []
    for row in table.find_all("tr"):
        cells = [
            normalize_search_text(cell.get_text(" ", strip=True))
            for cell in row.find_all(["th", "td"])
        ]
        cells = [cell for cell in cells if cell]
        if cells:
            rows.append(" | ".join(cells))
    if rows:
        return "\n".join(rows)
    return normalize_search_text(table.get_text("\n", strip=True))


def list_to_text(list_node: object) -> str:
    items = [
        normalize_search_text(item.get_text(" ", strip=True))
        for item in list_node.find_all("li", recursive=False)
    ]
    return "\n".join(item for item in items if item)


def html_to_sections(html_value: object, article_title: object) -> list[dict[str, str]]:
    raw_html = "" if html_value is None or pd.isna(html_value) else str(html_value)
    title = (
        ""
        if article_title is None or pd.isna(article_title)
        else normalize_search_text(str(article_title))
    )
    soup = BeautifulSoup(raw_html, "lxml")
    for tag in soup.find_all(["script", "style", "noscript", "template", "svg"]):
        tag.decompose()

    sections: list[dict[str, str]] = []
    current_title = title
    current_blocks: list[str] = []

    def save_current_section() -> None:
        nonlocal current_blocks
        section_text = "\n\n".join(block for block in current_blocks if block).strip()
        if section_text:
            sections.append(
                {
                    "section_title": current_title or title,
                    "section_text": section_text,
                    "section_type": "text",
                    "city": "",
                    "category": "",
                }
            )
        current_blocks = []

    for node in soup.find_all(["h1", "h2", "h3", "p", "ul", "ol", "table"]):
        if node.name != "table" and node.find_parent("table") is not None:
            continue
        if node.name == "table" and node.find_parent("table") is not None:
            continue
        if node.name in HEADING_TAGS:
            heading = normalize_search_text(node.get_text(" ", strip=True))
            if heading:
                save_current_section()
                current_title = heading
            continue
        if node.name == "p":
            if node.find_parent(["li", "ul", "ol"]):
                continue
            value = normalize_search_text(node.get_text(" ", strip=True))
        elif node.name in {"ul", "ol"}:
            if node.find_parent(["ul", "ol"]):
                continue
            value = list_to_text(node)
        else:
            value = table_to_text(node)
        if value:
            current_blocks.append(value)

    save_current_section()
    if not sections:
        fallback = normalize_search_text(soup.get_text("\n", strip=True))
        if fallback:
            sections.append(
                {
                    "section_title": title,
                    "section_text": fallback,
                    "section_type": "fallback",
                    "city": "",
                    "category": "",
                }
            )
    return sections


def build_article_chunks(articles: pd.DataFrame) -> pd.DataFrame:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=250,
        length_function=len,
        separators=["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""],
    )
    rows: list[dict[str, object]] = []
    for article in articles.itertuples(index=False):
        article_title = normalize_search_text(article.title)
        sections = html_to_sections(article.body, article.title)
        for section_id, section in enumerate(sections):
            for local_chunk_id, chunk_text in enumerate(
                splitter.split_text(section["section_text"])
            ):
                metadata = [f"Название статьи: {article_title}"]
                if (
                    section["section_title"]
                    and section["section_title"] != article_title
                ):
                    metadata.append(f"Раздел: {section['section_title']}")
                rows.append(
                    {
                        "article_id": int(article.article_id),
                        "article_title": article_title,
                        "section_id": section_id,
                        "section_title": section["section_title"],
                        "category": section["category"],
                        "section_text": section["section_text"],
                        "local_chunk_id": local_chunk_id,
                        "embedding_text": "\n".join(metadata) + "\n\n" + chunk_text,
                    }
                )

    chunks = pd.DataFrame(rows)
    chunks.insert(0, "chunk_id", np.arange(len(chunks), dtype=np.int32))
    chunks["article_id"] = chunks["article_id"].astype(np.int32)
    chunks = chunks[
        [
            "chunk_id",
            "article_id",
            "article_title",
            "section_title",
            "category",
            "section_text",
            "embedding_text",
        ]
    ]
    if chunks.empty or not chunks["chunk_id"].is_unique:
        raise RuntimeError("HTML preprocessing produced invalid chunks")
    if (
        chunks["embedding_text"].isna().any()
        or chunks["embedding_text"].str.strip().eq("").any()
    ):
        raise RuntimeError("HTML preprocessing produced empty embedding text")
    return chunks


def write_article_chunks(articles_path: Path, output_path: Path) -> pd.DataFrame:
    chunks = build_article_chunks(pd.read_feather(articles_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    chunks.to_parquet(output_path, index=False)
    return chunks
