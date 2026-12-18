"""Document and image input and rendering."""

import base64
import os
import threading
from collections import OrderedDict
from io import BytesIO
from pathlib import Path
from typing import Union

import requests
from PIL import Image, ImageFile, ImageOps

from .artifacts import make_artifact_filename


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


INPUT_EXTS = IMAGE_EXTS | {".pdf"}


# PDFium is not thread-safe. Every in-process PDFium call must share this lock.
PDFIUM_LOCK = threading.RLock()


def image_to_png_data_uri(image: Image.Image) -> str:
    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def save_picture_block(image: Image.Image, image_dir: Path, doc_name: str, sub_idx: int) -> str:
    image_dir.mkdir(parents=True, exist_ok=True)
    image_name = make_artifact_filename(doc_name, f"_sub{sub_idx}.jpg")
    image.convert("RGB").save(image_dir / image_name, format="JPEG", quality=95)
    return f"../images/{image_name}"


def save_preprocessed_page(image: Image.Image, preprocessed_dir: Path, doc_name: str, page_idx: int) -> str:
    path = get_preprocessed_page_path(preprocessed_dir, doc_name, page_idx)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(path, format="PNG", compress_level=1)
    return str(path)


def get_preprocessed_page_path(preprocessed_dir: Path, doc_name: str, page_idx: int) -> Path:
    return preprocessed_dir / doc_name / f"page_{page_idx + 1:03}.png"


def _render_pdf_page(pdf, page_idx: int) -> Image.Image:
    with PDFIUM_LOCK:
        page = pdf[page_idx]
        try:
            bitmap = page.render(scale=200 / 72)
            try:
                return bitmap.to_pil().convert("RGB")
            finally:
                close_bitmap = getattr(bitmap, "close", None)
                if callable(close_bitmap):
                    close_bitmap()
        finally:
            close_page = getattr(page, "close", None)
            if callable(close_page):
                close_page()


def load_pdf_images(pdf_path: str):
    try:
        import pypdfium2 as pdfium
    except Exception as e:
        raise ImportError("Reading PDF files requires pypdfium2") from e

    with PDFIUM_LOCK:
        pdf = pdfium.PdfDocument(pdf_path)
        try:
            return [_render_pdf_page(pdf, page_idx) for page_idx in range(len(pdf))]
        finally:
            close_pdf = getattr(pdf, "close", None)
            if callable(close_pdf):
                close_pdf()


class _PdfRenderer:
    def __init__(self, max_open_documents: int = 16):
        self.max_open_documents = max(1, int(max_open_documents))
        self._cache = OrderedDict()

    @staticmethod
    def _close_handle(pdf):
        close_pdf = getattr(pdf, "close", None)
        if callable(close_pdf):
            close_pdf()

    def render(self, pdf_path: str | Path, page_idx: int) -> Image.Image:
        try:
            import pypdfium2 as pdfium
        except Exception as exc:
            raise ImportError("Reading PDF files requires pypdfium2") from exc

        with PDFIUM_LOCK:
            key = str(Path(pdf_path).resolve())
            pdf = self._cache.pop(key, None)
            if pdf is None:
                pdf = pdfium.PdfDocument(key)
            self._cache[key] = pdf
            while len(self._cache) > self.max_open_documents:
                _, stale_pdf = self._cache.popitem(last=False)
                self._close_handle(stale_pdf)
            return _render_pdf_page(pdf, page_idx)

    def close(self):
        with PDFIUM_LOCK:
            handles = list(self._cache.values())
            self._cache.clear()
            for pdf in handles:
                try:
                    self._close_handle(pdf)
                except Exception:
                    pass


def _is_jpeg_source(source) -> bool:
    if source is None:
        return False
    source = str(source).lower()
    return source.endswith((".jpg", ".jpeg")) or ".jpg?" in source or ".jpeg?" in source


def _apply_jpeg_orientation(img: Image.Image, source=None) -> Image.Image:
    if _is_jpeg_source(source) or (getattr(img, "format", None) or "").upper() == "JPEG":
        return ImageOps.exif_transpose(img)
    return img


def open_oriented_image(image_path: Union[str, Path]) -> Image.Image:
    img = Image.open(image_path)
    return _apply_jpeg_orientation(img, image_path)


def load_image_from_base64(image: Union[bytes, str]) -> Image.Image:
    """load image from base64 format."""
    return Image.open(BytesIO(base64.b64decode(image)))


def load_image(image_url: Union[str, Path, Image.Image], max_pixels: int = None, min_pixels: int = None, max_size: int = None, min_size: int = None, resize: int = None) -> Image.Image:
    """load image from url, local path or openai GPT4V."""
    FETCH_TIMEOUT = int(os.environ.get('LMDEPLOY_FETCH_TIMEOUT', 10))
    headers = {
        'User-Agent':
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
        '(KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.3'
    }
    try:
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        if isinstance(image_url, Image.Image):
            img = _apply_jpeg_orientation(image_url)
        else:
            image_source = str(image_url)
        if isinstance(image_url, Image.Image):
            pass
        elif image_source.startswith('http'):
            response = requests.get(image_source, headers=headers, timeout=FETCH_TIMEOUT)
            response.raise_for_status()
            img = Image.open(BytesIO(response.content))
            img = _apply_jpeg_orientation(img, image_source)
        elif image_source.startswith('data:image'):
            img = load_image_from_base64(image_source.split(',')[1])
            img = _apply_jpeg_orientation(img, image_source)
        else:
            # Load image from local path
            img = open_oriented_image(image_source)

        # check image valid
        img = img.convert('RGB')
        if resize:
            img = img.resize([img.size[0]*2,img.size[1]*2], Image.LANCZOS)

        # resize image if too small
        if min_pixels and img.size[0] * img.size[1] < min_pixels:
            scale = (min_pixels / (img.size[0] * img.size[1])) ** 0.5
            new_size = (int(img.size[0] * scale), int(img.size[1] * scale))
            img = img.resize(new_size, Image.LANCZOS)
        if min_size and min(img.size) < min_size:
            scale = min_size / min(img.size)
            new_size = (int(img.size[0] * scale), int(img.size[1] * scale))
            img = img.resize(new_size, Image.LANCZOS)

        # resize image if too large
        if max_pixels and img.size[0] * img.size[1] > max_pixels:
            scale = (max_pixels / (img.size[0] * img.size[1])) ** 0.5
            new_size = (int(img.size[0] * scale), int(img.size[1] * scale))
            img = img.resize(new_size, Image.LANCZOS)
        elif max_size and max(img.size) > max_size:
            scale = max_size / max(img.size)
            new_size = (int(img.size[0] * scale), int(img.size[1] * scale))
            img = img.resize(new_size, Image.LANCZOS)
        
        if max(img.size[0], img.size[1]) / min(img.size[0], img.size[1]) > 200:
            img = Image.new('RGB', (32, 32))
    except Exception as error:
        if isinstance(image_url, str) and len(image_url) > 100:
            image_url = image_url[:100] + ' ...'
        print(f'--------{error}, image_url={image_url}')
        # use dummy image
        img = Image.new('RGB', (32, 32))

    return img


def _list_input_files(input_path: str):
    p = Path(input_path)
    return [p] if p.is_file() else sorted([x for x in p.iterdir() if x.is_file()])


def _list_single_task_inputs(input_path: str | Path):
    p = Path(input_path)
    files = [p] if p.is_file() else sorted([x for x in p.iterdir() if x.is_file()])
    return [x for x in files if x.suffix.lower() in INPUT_EXTS]


def _load_task_images(input_file: str | Path):
    input_file = Path(input_file)
    suffix = input_file.suffix.lower()
    if suffix == ".pdf":
        return load_pdf_images(str(input_file))
    if suffix in IMAGE_EXTS:
        return [load_image(str(input_file))]
    raise ValueError(f"Unsupported file type for single task recognition: {input_file}")
