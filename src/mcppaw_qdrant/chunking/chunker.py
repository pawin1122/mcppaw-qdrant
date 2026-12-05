"""Pure chunking strategies for."""

from __future__ import annotations

import re
from dataclasses import dataclass

from mcppaw_qdrant.domain.constants import MAX_CHUNKS_PER_DOCUMENT
from mcppaw_qdrant.domain.enums import ChunkStrategy
from mcppaw_qdrant.domain.fingerprints import sha256_hex
from mcppaw_qdrant.domain.models import ChunkDraft, ChunkParams
from mcppaw_qdrant.runtime.errors import ChunkingError, InvalidArgumentError

_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.*)$")
_SEPARATOR_CELL_RE = re.compile(r"^:?-{3,}:?$")
_CLOSE_FENCE_RE = re.compile(r"^ {0,3}([`~]{3,})\s*$")
_MAX_OVERLAP_TAIL = 400


@dataclass(frozen=True)
class _Block:
    kind: str
    start: int
    end: int
    heading_path: str


@dataclass
class _Draft:
    start: int
    end: int
    content: str
    synthetic: bool
    heading_path: str
    section: int


@dataclass(frozen=True)
class _Piece:
    start: int
    end: int
    content: str
    synthetic: bool


def _lines(text: str) -> list[tuple[int, int, str]]:
    result: list[tuple[int, int, str]] = []
    start = 0
    while start < len(text):
        newline = text.find("\n", start)
        end = len(text) if newline < 0 else newline + 1
        result.append((start, end, text[start:end]))
        start = end
    return result


def _body(line: str) -> str:
    return line[:-1] if line.endswith("\n") else line


def _is_table_separator(line: str) -> bool:
    body = _body(line).strip()
    if "|" not in body:
        return False
    cells = [cell.strip() for cell in body.strip("|").split("|")]
    cells = [cell for cell in cells if cell]
    return bool(cells) and all(_SEPARATOR_CELL_RE.match(cell) for cell in cells)


def _is_table_start(lines: list[tuple[int, int, str]], index: int) -> bool:
    if index + 1 >= len(lines):
        return False
    return "|" in _body(lines[index][2]) and _is_table_separator(lines[index + 1][2])


def _is_special_start(lines: list[tuple[int, int, str]], index: int) -> bool:
    body = _body(lines[index][2])
    return (
        _FENCE_RE.match(body) is not None
        or _HEADING_RE.match(body) is not None
        or body.strip() == ""
        or _is_table_start(lines, index)
    )


def _scan(text: str) -> list[_Block]:
    lines = _lines(text)
    blocks: list[_Block] = []
    stack: list[tuple[int, str]] = []
    index = 0

    def path() -> str:
        return " > ".join(title for _, title in stack)

    while index < len(lines):
        start, end, line = lines[index]
        body = _body(line)
        fence_match = _FENCE_RE.match(body)
        if fence_match is not None:
            marker = fence_match.group(1)
            fence_char = marker[0]
            fence_length = len(marker)
            close = index + 1
            while close < len(lines):
                close_match = _CLOSE_FENCE_RE.match(_body(lines[close][2]))
                if (
                    close_match is not None
                    and close_match.group(1)[0] == fence_char
                    and len(close_match.group(1)) >= fence_length
                ):
                    break
                close += 1
            block_end = lines[close][1] if close < len(lines) else len(text)
            blocks.append(_Block("fence", start, block_end, path()))
            index = close + 1 if close < len(lines) else len(lines)
            continue

        if _is_table_start(lines, index):
            close = index
            while close < len(lines) and "|" in _body(lines[close][2]):
                close += 1
            blocks.append(_Block("table", start, lines[close - 1][1], path()))
            index = close
            continue

        heading_match = _HEADING_RE.match(body)
        if heading_match is not None:
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            blocks.append(_Block("heading", start, end, path()))
            index += 1
            continue

        if body.strip() == "":
            close = index
            while close < len(lines) and _body(lines[close][2]).strip() == "":
                close += 1
            blocks.append(_Block("blank", start, lines[close - 1][1], path()))
            index = close
            continue

        close = index
        while close < len(lines) and not _is_special_start(lines, close):
            close += 1
        paragraph_end = lines[close - 1][1]
        if close < len(lines) and _body(lines[close][2]).strip() == "":
            blank_close = close
            while (
                blank_close < len(lines)
                and _body(lines[blank_close][2]).strip() == ""
            ):
                blank_close += 1
            paragraph_end = lines[blank_close - 1][1]
            close = blank_close
        blocks.append(_Block("paragraph", start, paragraph_end, path()))
        index = close
    return blocks


def _sections(blocks: list[_Block]) -> list[list[_Block]]:
    sections: list[list[_Block]] = []
    current: list[_Block] = []
    for block in blocks:
        if block.kind == "heading":
            if current:
                sections.append(current)
            current = [block]
        else:
            current.append(block)
    if current:
        sections.append(current)
    return sections


def _emit_current(
    current: list[_Block],
    text: str,
    section: int,
    path: str,
    drafts: list[_Draft],
) -> None:
    if not current:
        return
    start = current[0].start
    end = current[-1].end
    content = text[start:end]
    if content.strip():
        drafts.append(_Draft(start, end, content, False, path, section))


def _split_lines_hard(
    text: str, start: int, end: int, max_size: int
) -> list[_Piece]:
    pieces: list[_Piece] = []
    for line_start, line_end, line in _lines(text[start:end]):
        absolute_start = start + line_start
        absolute_end = start + line_end
        if len(line) <= max_size:
            if line.strip():
                pieces.append(
                    _Piece(absolute_start, absolute_end, line, False)
                )
            continue
        offset = 0
        while offset < len(line):
            take = min(max_size, len(line) - offset)
            content = line[offset : offset + take]
            piece_start = absolute_start + offset
            piece_end = piece_start + take
            if content.strip():
                pieces.append(_Piece(piece_start, piece_end, content, False))
            offset += take
    return pieces


def _split_fence(
    text: str, block: _Block, max_size: int
) -> list[_Piece]:
    pieces: list[_Piece] = []
    current_start: int | None = None
    current_end = 0
    current_len = 0
    for line_start, line_end, line in _lines(text[block.start : block.end]):
        absolute_start = block.start + line_start
        absolute_end = block.start + line_end
        if len(line) > max_size:
            if current_start is not None:
                content = text[current_start:current_end]
                if content.strip():
                    pieces.append(_Piece(current_start, current_end, content, False))
                current_start = None
                current_len = 0
            offset = 0
            while offset < len(line):
                take = min(max_size, len(line) - offset)
                content = line[offset : offset + take]
                piece_start = absolute_start + offset
                piece_end = piece_start + take
                if content.strip():
                    pieces.append(_Piece(piece_start, piece_end, content, False))
                offset += take
            continue
        if current_start is None:
            current_start = absolute_start
            current_end = absolute_end
            current_len = len(line)
        elif current_len + len(line) <= max_size:
            current_end = absolute_end
            current_len += len(line)
        else:
            content = text[current_start:current_end]
            if content.strip():
                pieces.append(_Piece(current_start, current_end, content, False))
            current_start = absolute_start
            current_end = absolute_end
            current_len = len(line)
    if current_start is not None:
        content = text[current_start:current_end]
        if content.strip():
            pieces.append(_Piece(current_start, current_end, content, False))
    return pieces


def _split_table(
    text: str, block: _Block, max_size: int
) -> list[_Piece]:
    lines = _lines(text[block.start : block.end])
    if len(lines) < 2:
        return _split_lines_hard(text, block.start, block.end, max_size)
    header_end = block.start + lines[1][1]
    header_text = text[block.start:header_end]
    if len(header_text) >= max_size:
        return _split_lines_hard(text, block.start, block.end, max_size)

    pieces: list[_Piece] = []
    data_start: int | None = None
    data_end = 0
    data_text = ""
    for line_start, line_end, line in lines[2:]:
        absolute_start = block.start + line_start
        absolute_end = block.start + line_end
        if len(header_text) + len(line) > max_size:
            if data_start is not None:
                pieces.append(
                    _Piece(
                        data_start,
                        data_end,
                        header_text + data_text,
                        True,
                    )
                )
                data_start = None
                data_text = ""
            # A single data line is too large even with the header: split it
            # into header-sized windows, keeping synthetic_prefix semantics.
            available = max_size - len(header_text)
            if available <= 0:
                return _split_lines_hard(text, block.start, block.end, max_size)
            offset = 0
            while offset < len(line):
                take = min(available, len(line) - offset)
                content = line[offset : offset + take]
                piece_start = absolute_start + offset
                piece_end = piece_start + take
                if content.strip():
                    pieces.append(
                        _Piece(piece_start, piece_end, header_text + content, True)
                    )
                offset += take
            continue
        if data_start is None:
            data_start = absolute_start
            data_end = absolute_end
            data_text = line
        elif len(header_text) + len(data_text) + len(line) <= max_size:
            data_end = absolute_end
            data_text += line
        else:
            pieces.append(
                _Piece(data_start, data_end, header_text + data_text, True)
            )
            data_start = absolute_start
            data_end = absolute_end
            data_text = line
    if data_start is not None:
        pieces.append(_Piece(data_start, data_end, header_text + data_text, True))
    return pieces


def _latest_separator(
    text: str, start: int, end: int, separators: tuple[str, ...], minimum: int
) -> tuple[int, str] | None:
    """Return the latest separator whose full span fits in ``[start, end)``."""

    lower = max(0, start, minimum)
    upper = min(len(text), end)
    best: tuple[int, str] | None = None
    for separator in separators:
        position = text.rfind(separator, lower, upper)
        if position < 0 or position + len(separator) > upper:
            continue
        if best is None or position > best[0]:
            best = (position, separator)
    return best


def _split_paragraph(
    text: str, block: _Block, params: ChunkParams
) -> list[_Piece]:
    pieces: list[_Piece] = []
    window = block.start
    while window < block.end:
        limit = min(window + params.max_size, block.end)
        if limit == block.end and limit - window <= params.max_size:
            cut = block.end
        else:
            minimum = window + params.max_size // 2
            match = _latest_separator(
                text, window, limit, params.separators, minimum
            )
            if match is not None:
                position, separator = match
                cut = min(position + len(separator), block.end)
            else:
                cut = limit
            if cut <= window:
                cut = limit
        content = text[window:cut]
        if content.strip():
            pieces.append(_Piece(window, cut, content, False))
        if cut >= block.end:
            break
        window = cut
    return pieces


def _split_oversize(
    text: str, block: _Block, params: ChunkParams
) -> list[_Piece]:
    if block.kind == "fence":
        return _split_fence(text, block, params.max_size)
    if block.kind == "table":
        return _split_table(text, block, params.max_size)
    return _split_paragraph(text, block, params)


def _chunk_section(
    blocks: list[_Block],
    text: str,
    params: ChunkParams,
    section: int,
    path: str,
) -> list[_Draft]:
    drafts: list[_Draft] = []
    current: list[_Block] = []
    current_len = 0

    for block in blocks:
        block_len = block.end - block.start
        if block.kind == "blank":
            if current:
                if current_len + block_len <= params.size:
                    current.append(block)
                    current_len += block_len
                else:
                    _emit_current(current, text, section, path, drafts)
                    current = []
                    current_len = 0
            continue
        if current_len + block_len <= params.size:
            current.append(block)
            current_len += block_len
            continue
        _emit_current(current, text, section, path, drafts)
        current = []
        current_len = 0
        if block_len > params.max_size:
            for piece in _split_oversize(text, block, params):
                drafts.append(
                    _Draft(
                        piece.start,
                        piece.end,
                        piece.content,
                        piece.synthetic,
                        path,
                        section,
                    )
                )
        else:
            current = [block]
            current_len = block_len
    _emit_current(current, text, section, path, drafts)
    return drafts


def _merge_tail(drafts: list[_Draft], params: ChunkParams, text: str) -> list[_Draft]:
    index = 0
    while index + 1 < len(drafts):
        prev = drafts[index]
        nxt = drafts[index + 1]
        if (
            not prev.synthetic
            and not nxt.synthetic
            and prev.section == nxt.section
            and len(nxt.content) < params.min_size
            and len(prev.content) + len(nxt.content) <= params.max_size
            and len(text[prev.start : nxt.end]) <= params.max_size
        ):
            merged = text[prev.start : nxt.end]
            drafts[index] = _Draft(
                prev.start,
                nxt.end,
                merged,
                False,
                prev.heading_path,
                prev.section,
            )
            del drafts[index + 1]
            continue
        index += 1
    return drafts


def _overlap_tail(
    prev: _Draft,
    nxt: _Draft,
    text: str,
    params: ChunkParams,
    atomic: list[_Block],
) -> tuple[int, str] | None:
    if (
        params.overlap == 0
        or prev.synthetic
        or nxt.synthetic
        or prev.section != nxt.section
        or prev.end != nxt.start
    ):
        return None
    tail = prev.content[-params.overlap :]
    best: tuple[int, int] | None = None
    for sep_index, separator in enumerate(params.separators):
        position = tail.find(separator)
        if position >= 0:
            candidate = (position, sep_index)
            if best is None or candidate < best:
                best = candidate
    if best is not None:
        position, sep_index = best
        tail = tail[position + len(params.separators[sep_index]) :]
    start = prev.end - len(tail)
    for block in atomic:
        if block.start <= start < block.end:
            start = block.start
            tail = text[start : prev.end]
            break
    if len(tail) > _MAX_OVERLAP_TAIL:
        return None
    if len(nxt.content) + len(tail) > params.max_size:
        return None
    return start, tail


def _apply_overlap(
    drafts: list[_Draft],
    text: str,
    params: ChunkParams,
    atomic: list[_Block],
) -> list[_Draft]:
    for index in range(1, len(drafts)):
        prev = drafts[index - 1]
        nxt = drafts[index]
        result = _overlap_tail(prev, nxt, text, params, atomic)
        if result is None:
            continue
        start, tail = result
        drafts[index] = _Draft(
            start,
            nxt.end,
            tail + nxt.content,
            nxt.synthetic,
            nxt.heading_path,
            nxt.section,
        )
    return drafts


def _fixed(text: str, params: ChunkParams) -> list[_Draft]:
    drafts: list[_Draft] = []
    start = 0
    while start < len(text):
        end = min(start + params.size, len(text))
        tail_start = end - max(1, params.size * 20 // 100)
        match = _latest_separator(
            text, tail_start, end, params.separators, tail_start
        )
        if match is not None:
            position, separator = match
            end = min(position + len(separator), len(text))
        if end <= start:
            start += 1
            continue
        content = text[start:end]
        if content.strip():
            drafts.append(_Draft(start, end, content, False, "", 0))
        if end >= len(text):
            break
        start = max(start + 1, end - params.overlap)
    return drafts


def chunk(text: str, params: ChunkParams) -> list[ChunkDraft]:
    """Chunk *text* into deterministic, non-empty ChunkDraft records."""

    if not isinstance(text, str):
        raise InvalidArgumentError(reason="invalid_text", field="text")
    if not isinstance(params, ChunkParams):
        raise InvalidArgumentError(reason="invalid_params", field="params")

    strategy = params.strategy
    if strategy is ChunkStrategy.AUTO:
        blocks = _scan(text)
        strategy = (
            ChunkStrategy.MARKDOWN
            if any(block.kind == "heading" for block in blocks)
            else ChunkStrategy.PARAGRAPH
        )
    elif strategy is ChunkStrategy.FIXED:
        fixed_drafts = _fixed(text, params)
        fixed_drafts = _merge_tail(fixed_drafts, params, text)
        return _finalize(fixed_drafts, text, params)
    else:
        blocks = _scan(text)

    drafts: list[_Draft] = []
    if strategy is ChunkStrategy.MARKDOWN:
        sections = _sections(blocks)
        for section_index, section_blocks in enumerate(sections):
            path = section_blocks[0].heading_path if section_blocks else ""
            drafts.extend(
                _chunk_section(
                    section_blocks,
                    text,
                    params,
                    section_index,
                    path,
                )
            )
        atomic = [block for block in blocks if block.kind in {"fence", "table"}]
        drafts = _merge_tail(drafts, params, text)
        drafts = _apply_overlap(drafts, text, params, atomic)
    else:
        paragraph_blocks = [
            _Block(block.kind, block.start, block.end, "") for block in blocks
        ]
        drafts = _chunk_section(paragraph_blocks, text, params, 0, "")
        atomic = [block for block in blocks if block.kind in {"fence", "table"}]
        drafts = _merge_tail(drafts, params, text)
        drafts = _apply_overlap(drafts, text, params, atomic)
    return _finalize(drafts, text, params)


def _finalize(
    drafts: list[_Draft], text: str, params: ChunkParams
) -> list[ChunkDraft]:
    result: list[ChunkDraft] = []
    for draft in drafts:
        content = draft.content
        if not content.strip() or draft.end <= draft.start:
            continue
        if len(content) > params.max_size:
            raise AssertionError("chunk exceeds max_size")
        if not draft.synthetic and text[draft.start : draft.end] != content:
            raise AssertionError("non-synthetic chunk content/offset mismatch")
        if len(result) >= MAX_CHUNKS_PER_DOCUMENT:
            raise ChunkingError(reason="chunk_limit_exceeded")
        result.append(
            ChunkDraft(
                chunk_index=len(result),
                content=content,
                content_hash=sha256_hex(content.encode("utf-8")),
                heading_path=draft.heading_path,
                start_offset=draft.start,
                end_offset=draft.end,
                char_count=draft.end - draft.start,
                synthetic_prefix=draft.synthetic,
            )
        )
    if not result:
        raise ChunkingError(reason="no_chunks")
    if len(result) > MAX_CHUNKS_PER_DOCUMENT:
        raise ChunkingError(reason="chunk_limit_exceeded")
    return result
