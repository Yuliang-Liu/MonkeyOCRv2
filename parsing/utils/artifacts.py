"""OCR output artifacts."""

import hashlib
import json
import os
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw

from .table_merge import merge_cross_page_tables


MAX_FILENAME_BYTES = 255


def make_artifact_filename(stem: str, suffix: str, max_bytes: int = MAX_FILENAME_BYTES) -> str:
    """Build a deterministic filesystem-safe name without changing names that already fit."""
    stem = str(stem)
    suffix = str(suffix)
    candidate = stem + suffix
    if len(candidate.encode("utf-8")) <= max_bytes:
        return candidate

    digest = hashlib.sha256(candidate.encode("utf-8")).hexdigest()[:10]
    trailer = f"_{digest}{suffix}"
    budget = max_bytes - len(trailer.encode("utf-8"))
    if budget <= 0:
        raise ValueError(f"Artifact suffix is too long: {suffix!r}")
    shortened = stem.encode("utf-8")[:budget].decode("utf-8", errors="ignore").rstrip(" .")
    return f"{shortened or 'artifact'}{trailer}"


def draw_layout_pdf(images: list[Image.Image], layouts_per_page: list[list[dict]], save_pdf_path: str):
    vis_pages = []
    for img, items in zip(images, layouts_per_page):
        canvas = img.convert("RGB").copy()
        draw = ImageDraw.Draw(canvas)
        for i, it in enumerate(items):
            x1, y1, x2, y2 = it["bbox"]
            label = it.get("label", "")
            draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=2)
            ty = max(0, y1 - 12)
            draw.text((x1, ty), str(i)+': '+label, fill=(255, 0, 0))
        vis_pages.append(canvas)

    if not vis_pages:
        return
    os.makedirs(os.path.dirname(save_pdf_path), exist_ok=True)
    vis_pages[0].save(save_pdf_path, "PDF", resolution=100.0, save_all=True, append_images=vis_pages[1:])


def result2md(
    names: list[str],
    results: list[list[dict]],
    save_dir: str | None = None,
    keep_header_footer: bool = False,
):
    md_list = []
    out_dir = None
    if save_dir:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

    for i, pdf_items in enumerate(results):
        lines = []
        for item in pdf_items:
            if "table_continuation_of" in item:
                continue
            if not keep_header_footer and item.get("label") in {"Page-header", "Page-footer"}:
                continue
            content = (item.get("content") or "").strip()
            if content:
                lines.append(content)

        md = "\n\n".join(lines).strip() + ("\n" if lines else "")
        md = md.replace("�", '') # Remove invalid characters
        md_list.append(md)

        if out_dir is not None:
            (out_dir / make_artifact_filename(names[i], ".md")).write_text(md, encoding="utf-8")

    return md_list


def _doc_image_size(images: list[Image.Image]):
    sizes = [[int(img.size[0]), int(img.size[1])] for img in images]
    return sizes[0] if len(sizes) == 1 else sizes


def build_result_record(doc: dict, layouts: list[dict], *, merge_tables=False):
    if merge_tables:
        layouts, events = merge_cross_page_tables(layouts)
    else:
        events = []
    record = {
        "image_name": doc.get("image_name") or f"{doc.get('name', '')}",
        "image_path": doc.get("image_path") or "",
        "image_size": doc.get("image_size") or _doc_image_size(doc.get("images", [])),
        "layouts": layouts,
    }
    if events:
        record["table_merges"] = events
    return record


def load_all_results(out_dir: str | Path):
    path = Path(out_dir) / "all_results.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def load_markdowns(md_dir: str | Path):
    return [
        path.read_text(encoding="utf-8")
        for path in sorted(Path(md_dir).glob("*.md"))
    ]


def zip_dir(src_dir: str | Path, zip_path: str | Path):
    src_dir = Path(src_dir)
    zip_path = Path(zip_path)
    already_compressed = {
        ".7z", ".avi", ".gif", ".gz", ".jpeg", ".jpg", ".mp3", ".mp4",
        ".pdf", ".png", ".rar", ".webp", ".zip",
    }
    with zipfile.ZipFile(
        zip_path,
        "w",
        zipfile.ZIP_DEFLATED,
        compresslevel=1,
    ) as zipf:
        for path in src_dir.rglob("*"):
            if path.is_file() and path != zip_path:
                compression = (
                    zipfile.ZIP_STORED
                    if path.suffix.lower() in already_compressed
                    else zipfile.ZIP_DEFLATED
                )
                zipf.write(
                    path,
                    path.relative_to(src_dir),
                    compress_type=compression,
                    compresslevel=1 if compression == zipfile.ZIP_DEFLATED else None,
                )
