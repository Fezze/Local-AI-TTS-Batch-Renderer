from local_tts_renderer.chunking import chunk_section


def test_chunking_snapshot_basic_markdown() -> None:
    text = "Paragraph one. " * 80
    chunks = chunk_section("Intro", text, max_chars=180, start_index=1)
    assert len(chunks) > 3
    assert chunks[0].index == 1
    assert chunks[-1].index == len(chunks)
    assert all(chunk.text.strip() for chunk in chunks)


def test_chunking_preserves_heading() -> None:
    chunks = chunk_section("Heading", "A short paragraph.", max_chars=120, start_index=5)
    assert len(chunks) == 1
    assert chunks[0].heading == "Heading"
    assert chunks[0].index == 5


def test_long_sentence_after_short_sentence_obeys_chunk_limit():
    text = 'Short. This sentence contains many ordinary words ' + 'with spaces ' * 30 + 'here.'
    chunks = chunk_section('Chapter', text, max_chars=40, start_index=5)
    assert ' '.join(c.text for c in chunks) == text
    assert all(0 < len(c.text) <= 40 and not c.continues_word for c in chunks)
    assert [c.index for c in chunks] == list(range(5, 5 + len(chunks)))


def test_single_character_limit_preserves_unbroken_tokens():
    chunks = chunk_section(None, 'ABC de.', max_chars=1, start_index=1)
    assert [(c.text, c.continues_word) for c in chunks] == [
        ('A', False), ('B', True), ('C', True), ('d', False), ('e', True), ('.', True),
    ]
