"""Merge consecutive OCR table fragments while retaining their page geometry."""
import re
import unicodedata
from dataclasses import dataclass, replace
from html import unescape
from html.parser import HTMLParser

TABLE = re.compile(r"<table\b[^>]*>.*?</table\s*>", re.I | re.S)
PAGE_DECORATION = {"Page-header", "Page-footer"}
TAG = re.compile(r"<[^>]+>")
IMAGE = re.compile(r"<img\b", re.IGNORECASE)


@dataclass(frozen=True)
class Cell:
    row: int
    column: int
    rowspan: int = 1
    colspan: int = 1
    html: str = ""
    header: bool = False

    @property
    def text(self):
        # A graphical cell is populated even when it has no plain text.
        return unescape(TAG.sub(" ", IMAGE.sub("[image]<img", self.html))).strip()


@dataclass(frozen=True)
class Table:
    rows: int
    columns: int
    cells: tuple[Cell, ...]

    def slots_at(self, row):
        slots = [None] * self.columns
        for cell in self.cells:
            if cell.row <= row < cell.row + cell.rowspan:
                slots[cell.column:cell.column + cell.colspan] = [cell] * cell.colspan
        return slots

    def render(self):
        anchors = {}
        for cell in self.cells:
            anchors.setdefault(cell.row, []).append(cell)
        pending = [0] * self.columns
        parts = ["<table>"]
        for row in range(self.rows):
            cells = {cell.column: cell for cell in anchors.get(row, ())}
            parts.append("<tr>")
            column = 0
            while column < self.columns:
                if pending[column] > row:
                    column += 1
                    continue
                cell = cells.get(column, Cell(row, column))
                tag = "th" if cell.header else "td"
                attrs = ""
                if cell.rowspan > 1:
                    attrs += f' rowspan="{cell.rowspan}"'
                if cell.colspan > 1:
                    attrs += f' colspan="{cell.colspan}"'
                parts.extend((f"<{tag}{attrs}>", cell.html, f"</{tag}>"))
                pending[column:column + cell.colspan] = [row + cell.rowspan] * cell.colspan
                column += cell.colspan
            parts.append("</tr>")
        parts.append("</table>")
        return "".join(parts)


class TableHTML(HTMLParser):
    """Read rectangular table rows and retain each cell's inner markup."""

    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.rows = []
        self.current_row = None
        self.cell = None
        self.parts = []
        self.in_table = False
        self.seen_table = False
        self.in_header = False

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            if self.seen_table:
                raise ValueError("Nested or multiple tables")
            self.in_table = self.seen_table = True
        elif self.cell is not None:
            if tag in {"tr", "td", "th"}:
                raise ValueError("Unclosed table cell")
            self.parts.append(self.get_starttag_text())
        elif self.in_table and tag == "thead":
            self.in_header = True
        elif self.in_table and tag == "tr":
            if self.current_row is not None:
                raise ValueError("Unclosed table row")
            self.current_row = []
        elif tag in {"td", "th"} and self.current_row is not None:
            attrs = dict(attrs)
            self.cell = (self.span(attrs.get("rowspan")), self.span(attrs.get("colspan")),
                         tag, tag == "th" or self.in_header)
            self.parts = []

    def handle_endtag(self, tag):
        if self.cell is not None:
            rowspan, colspan, cell_tag, header = self.cell
            if tag == cell_tag:
                self.current_row.append((rowspan, colspan, header, "".join(self.parts)))
                self.cell = None
            elif tag in {"table", "tr", "td", "th"}:
                raise ValueError("Unclosed table cell")
            else:
                self.parts.append(f"</{tag}>")
        elif tag == "tr" and self.current_row is not None:
            self.rows.append(self.current_row)
            self.current_row = None
        elif tag == "thead":
            self.in_header = False
        elif tag == "table":
            if self.current_row is not None:
                raise ValueError("Unclosed table row")
            self.in_table = False

    def handle_startendtag(self, tag, attrs):
        if self.cell is not None:
            self.parts.append(self.get_starttag_text())
        else:
            super().handle_startendtag(tag, attrs)

    def handle_data(self, data):
        if self.cell is not None:
            self.parts.append(data)

    def handle_entityref(self, name):
        self.handle_data(f"&{name};")

    def handle_charref(self, name):
        self.handle_data(f"&#{name};")

    @staticmethod
    def span(value):
        if value is None:
            return 1
        span = int(value)
        if not 1 <= span <= 256:
            raise ValueError("Unsupported table span")
        return span


def read_table(html):
    parser = TableHTML()
    parser.feed(html)
    parser.close()
    if parser.in_table or not parser.rows:
        raise ValueError("Invalid table")
    cells = []
    pending = {}
    for row, raw_cells in enumerate(parser.rows):
        column = 0
        for rowspan, colspan, header, content in raw_cells:
            while pending.get(column, 0) > row:
                column += 1
            if column + colspan > 256 or any(pending.get(i, 0) > row for i in range(column, column + colspan)):
                raise ValueError("Invalid table grid")
            if row + rowspan > len(parser.rows):
                raise ValueError("Row span beyond table")
            cells.append(Cell(row, column, rowspan, colspan, content, header))
            for i in range(column, column + colspan):
                pending[i] = row + rowspan
            column += colspan
    if not pending:
        raise ValueError("Empty table")
    return Table(len(parser.rows), max(pending) + 1, tuple(cells))


def header_rows(table):
    marked = 0
    for row in range(table.rows):
        slots = table.slots_at(row)
        if not any(slots) or any(cell is not None and not cell.header for cell in slots):
            break
        marked += 1
    return marked or 1


def header_signature(table, rows):
    return tuple(
        tuple((re.sub(r"\s+", "", unicodedata.normalize("NFKC", cell.text)), cell.colspan, cell.column)
              if cell else ("", 0, column)
              for column, cell in enumerate(table.slots_at(row)))
        for row in range(rows)
    )


def repeated_header(left, right):
    rows = header_rows(left)
    if header_rows(right) != rows:
        return 0
    signature = header_signature(left, rows)
    if not any(char.isalpha() for row in signature for text, *_ in row for char in text):
        return 0
    return rows if signature == header_signature(right, rows) else 0


def append_table(left, right, drop=0):
    tail = []
    for cell in right.cells:
        if cell.row >= drop:
            tail.append(replace(cell, row=left.rows + cell.row - drop))
        elif cell.row + cell.rowspan > drop:
            # Keep the grid below a removed header without copying the header text.
            tail.append(replace(cell, row=left.rows, rowspan=cell.row + cell.rowspan - drop, html=""))
    return Table(left.rows + right.rows - drop, left.columns, left.cells + tuple(tail))


def merge_cross_page_tables(layouts):
    """Return copied layouts for merged groups, plus one event per page seam.

    A merged head holds the logical table. Continuation blocks and original
    page content remain available for the page-level viewer.
    """
    output = list(layouts)
    pages = {}
    for index, block in enumerate(layouts):
        page = block.get("page_num")
        if isinstance(page, int) and block.get("label") not in PAGE_DECORATION:
            pages.setdefault(page, []).append(index)

    heads = {}
    merged = {}
    events = []
    table_cache = {}
    for page, indices in sorted(pages.items()):
        if page + 1 not in pages:
            continue
        first, second = indices[-1], pages[page + 1][0]
        if any(layouts[index].get("label") != "Table" or "table_continuation_of" in layouts[index]
               or "merged_table_pages" in layouts[index] for index in (first, second)):
            continue
        try:
            for index in (first, second):
                if index not in table_cache:
                    table_cache[index] = read_table(layouts[index].get("content") or "")
            previous, following = table_cache[first], table_cache[second]
        except (TypeError, ValueError):
            continue
        if previous.columns != following.columns:
            continue
        head = heads.get(first, first)
        accumulated = merged.get(head, previous)
        # Compare to the original header too, since intermediate fragments
        # are allowed to omit it altogether.
        drop = repeated_header(table_cache[head], following)
        if drop:
            mode = "repeated_header"
        elif any(cell is None or not cell.text for cell in following.slots_at(0)):
            mode = "appended_rows"
        else:
            continue
        combined = append_table(accumulated, following, drop)
        heads[second] = head
        merged[head] = combined
        group_pages = [*output[head].get("merged_table_pages", [page]), page + 1]
        output[head] = {**layouts[head], "content": combined.render(),
                        "page_content": layouts[head]["content"], "merged_table_pages": group_pages}
        output[second] = {**layouts[second], "table_continuation_of": head}
        events.append({"from_page": page, "to_page": page + 1, "columns": combined.columns,
                       "mode": mode, "removed_header_rows": drop})
    return output, events


class HTMLRows(HTMLParser):
    def __init__(self, markup):
        super().__init__(convert_charrefs=True)
        self.rows = []
        self.row = None
        self.cell = None
        self.width = 1
        self.feed(markup)

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        elif tag in {"td", "th"} and self.row is not None:
            self.cell = []
            span = dict(attrs).get("colspan", "")
            self.width = min(int(span), 64) if span.isdecimal() else 1
        elif tag in {"p", "br", "li"} and self.cell is not None:
            self.cell.append("\n")

    def handle_endtag(self, tag):
        if tag in {"td", "th"} and self.cell is not None:
            self.row.append("".join(self.cell).strip())
            self.row.extend([""] * max(0, self.width - 1))
            self.cell = None
        elif tag == "tr" and self.row is not None:
            self.rows.append(self.row)
            self.row = None

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)
