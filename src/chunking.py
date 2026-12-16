"""Recursive character text splitter for the retrieval index (Part D task 2).

The splitter tries the separators in order, from paragraphs to single characters. A
piece that is still too long is split again with the next separator. Neighboring
pieces are then joined while the result fits within the maximum length. No chunk is
therefore longer than `chunk_size`.
"""

CHUNK_SIZE = 300
SEPARATORS = ("\n\n", "\n", ". ", " ", "")


def split_text(text, chunk_size=CHUNK_SIZE, separators=SEPARATORS):
    """Split a text into chunks with at most `chunk_size` characters."""
    text = text.strip()
    if len(text) <= chunk_size:
        return [text] if text else []
    separator, *finer = separators
    if separator == "":                     # last resort: cut at the maximum length
        return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
    parts = text.split(separator)
    # The separator stays with the preceding piece, so no text is lost.
    pieces = [p + separator for p in parts[:-1]] + [parts[-1]]
    chunks, current = [], ""
    for piece in pieces:
        if len((current + piece).strip()) <= chunk_size:
            current += piece
            continue
        if current.strip():
            chunks.append(current.strip())
        current = ""
        if len(piece.strip()) <= chunk_size:
            current = piece
        else:
            chunks += split_text(piece, chunk_size, finer)
    if current.strip():
        chunks.append(current.strip())
    return chunks
