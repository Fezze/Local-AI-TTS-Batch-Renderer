import json
from pathlib import Path
import zipfile

import pytest

from local_tts_renderer.scheduler_jobs import build_jobs
from local_tts_renderer.scheduler_scan import load_document_for_jobs
from local_tts_renderer.sources import load_source


def make_epub(path, bodies, toc='', epub3=False, order=None):
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('META-INF/container.xml', '<container><rootfiles><rootfile full-path="OPS/book.opf"/></rootfiles></container>')
        items = ''.join(f'<item id="c{i}" href="{name}" media-type="application/xhtml+xml"/>' for i, name in enumerate(bodies))
        nav_item = '<item id="toc" href="nav/toc.xhtml" media-type="application/xhtml+xml" properties="nav"/>' if epub3 else '<item id="toc" href="nav/toc.ncx" media-type="application/x-dtbncx+xml"/>'
        spine = ''.join(f'<itemref idref="c{i}"/>' for i in (order if order is not None else range(len(bodies))))
        z.writestr('OPS/book.opf', f'<package><metadata><title>Book</title></metadata><manifest>{items}{nav_item if toc else ""}</manifest><spine>{spine}</spine></package>')
        if toc:
            z.writestr('OPS/nav/toc.xhtml' if epub3 else 'OPS/nav/toc.ncx', toc)
        for name, body in bodies.items():
            z.writestr('OPS/'+name, body if isinstance(body, bytes) else f'<html xmlns:epub="http://www.idpf.org/2007/ops"><body>{body}</body></html>')
    return load_source(path)


def canonical(doc):
    return [(c.title, ' '.join(c.text.split()), c.group) for c in doc.chapters]


@pytest.mark.parametrize('epub3', [False, True])
def test_toc_fragments_split_same_resource_and_keep_inline_text(tmp_path, epub3):
    if epub3:
        toc = '''<html xmlns:epub="http://www.idpf.org/2007/ops"><body><nav epub:type="page-list"><ol><li><a href="../all.xhtml#b">wrong</a></li></ol></nav>
        <nav epub:type="toc"><ol><li><span>Part</span><ol><li><a href="../all.xhtml#a">Alpha</a></li><li><a href="../all.xhtml#b">Beta</a></li></ol></li></ol></nav></body></html>'''
    else:
        toc = '''<ncx><navMap><navPoint><navLabel><text>Part</text></navLabel>
        <navPoint><navLabel><text>Alpha</text></navLabel><content src="../all.xhtml#a"/></navPoint>
        <navPoint><navLabel><text>Beta</text></navLabel><content src="../all.xhtml#b"/></navPoint>
        </navPoint></navMap></ncx>'''
    doc = make_epub(tmp_path/'book.epub', {'all.xhtml':'<div id="a"><p>First <em>inline</em> sentence.</p></div><a id="b"/><p>Second sentence.</p>'}, toc, epub3)
    assert canonical(doc) == [('Alpha','First inline sentence.','Part'), ('Beta','Second sentence.','Part')]
    assert [node.href for node in doc.navigation[0].children] == ['OPS/all.xhtml#a','OPS/all.xhtml#b']


def test_chapters_independent_of_resource_boundaries(tmp_path):
    first='<h1>One</h1><p>First paragraph.</p>'
    continuation='<p>Second paragraph.</p>'
    second='<h1>Two</h1><p>Third paragraph.</p>'
    whole=make_epub(tmp_path/'whole.epub', {'all.xhtml':first+continuation+second})
    split=make_epub(tmp_path/'split.epub', {'one.xhtml':first,'continuation.xhtml':continuation,'two.xhtml':second})
    assert canonical(whole) == canonical(split) == [('One','One First paragraph. Second paragraph.',None),('Two','Two Third paragraph.',None)]
    assert len(split.chapters)==2


def test_unmarked_files_form_one_logical_section(tmp_path):
    doc=make_epub(tmp_path/'book.epub', {'a.xhtml':'<p>Alpha.</p>','b.xhtml':'<p>Beta.</p>'})
    assert canonical(doc)==[('Book','Alpha. Beta.',None)]
    assert doc.chapters[0].text=='Alpha.\n\nBeta.'


def test_missing_anchor_warns_but_preserves_all_text(tmp_path):
    toc='<ncx><navMap><navPoint><navLabel><text>Missing</text></navLabel><content src="../a.xhtml#missing"/></navPoint></navMap></ncx>'
    with pytest.warns(RuntimeWarning,match='target not found'):
        doc=make_epub(tmp_path/'book.epub',{'a.xhtml':'<h2>Real</h2><p>Body.</p>'},toc)
    assert canonical(doc)==[('Real','Real Body.',None)]


def test_spine_order_wins_over_navigation_order(tmp_path):
    toc='<ncx><navMap><navPoint><navLabel><text>A</text></navLabel><content src="../a.xhtml"/></navPoint><navPoint><navLabel><text>B</text></navLabel><content src="../b.xhtml"/></navPoint></navMap></ncx>'
    doc=make_epub(tmp_path/'book.epub',{'a.xhtml':'<p>Alpha.</p>','b.xhtml':'<p>Beta.</p>'},toc,order=[1,0])
    assert [c.title for c in doc.chapters]==['B','A']
    jobs, _, _ = build_jobs([doc.path], tmp_path / 'out', fresh=False)
    assert [job.output_name for job in jobs] == ['01-B', '02-A']


@pytest.mark.parametrize('stale_version', [2, 3])
def test_legacy_entities_and_adjacent_chapter_headings_survive_batch_import(tmp_path, stale_version):
    source = tmp_path / 'book.epub'
    toc = '''<ncx><navMap><navPoint><navLabel><text>Part</text></navLabel>
    <navPoint><navLabel><text>Chapter One: Arrival</text></navLabel><content src="../one.xhtml"/></navPoint>
    <navPoint><navLabel><text>Chapter Two: Departure</text></navLabel><content src="../two.xhtml"/></navPoint>
    </navPoint></navMap></ncx>'''
    doc = make_epub(source, {
        'one.xhtml': '<h3>Chapter One</h3><div>&nbsp;</div><h3>Arrival</h3>'
                     '<p>They&nbsp;arrived &mdash; at last.</p>',
        'two.xhtml': '<h3>Chapter Two</h3><h3>Departure</h3><p>They left.</p>',
    }, toc)
    expected = [
        ('Chapter One: Arrival', 'Chapter One Arrival They arrived — at last.', 'Part'),
        ('Chapter Two: Departure', 'Chapter Two Departure They left.', 'Part'),
    ]
    assert canonical(doc) == expected

    output = tmp_path / 'out'
    scan_cache = output / '.cache' / 'source-scan'
    load_document_for_jobs(source, scan_cache, False, 0, 0)
    cache_path = next(scan_cache.glob('*.json'))
    stale = json.loads(cache_path.read_text(encoding='utf-8'))
    stale['version'] = stale_version
    stale['document']['chapters'].pop(0)
    cache_path.write_text(json.dumps(stale), encoding='utf-8')

    jobs, skipped, caches = build_jobs([source], output, fresh=False)
    assert not skipped
    assert [(job.chapter_title, Path(job.output_subdir).parts[-1]) for job in jobs] == [
        ('Chapter One: Arrival', '01-Part'),
        ('Chapter Two: Departure', '01-Part'),
    ]
    cached = json.loads(caches[source].read_text(encoding='utf-8'))['document']['chapters']
    assert [(c['title'], ' '.join(c['text'].split()), c['group']) for c in cached] == expected


def test_unreadable_spine_item_reports_its_filename(tmp_path):
    with pytest.raises(ValueError, match=r'Cannot read EPUB spine item OPS/broken\.xhtml'):
        make_epub(tmp_path / 'book.epub', {
            'readable.xhtml': '<p>First chapter.</p>',
            'broken.xhtml': '<p>Unrecognized &unknownEntity; followed by omitted text.</p>',
        })


def test_bodyless_xhtml_stops_batch_before_writing_a_partial_plan(tmp_path):
    path = tmp_path / 'book.epub'
    with pytest.raises(ValueError, match=r'OPS/broken\.xhtml.*missing <body>'):
        make_epub(path, {'good.xhtml': '<p>First.</p>', 'broken.xhtml': b'<html><p>Second.</p></html>'})
    out = tmp_path / 'out'
    with pytest.raises(ValueError, match=r'OPS/broken\.xhtml'):
        build_jobs([path], out, fresh=False)
    assert not list(out.rglob('*.json'))


@pytest.mark.parametrize('marker', ['epub:type="chapter"', 'role="doc-chapter"'])
def test_explicit_chapter_after_part_title_survives_adjacent_headings(tmp_path, marker):
    doc = make_epub(tmp_path / 'book.epub', {'all.xhtml': f'''
        <h1>Part I</h1>
        <section {marker}><h2>Arrival</h2><h3>At dawn</h3><p>First.</p></section>
        <section {marker}><h2>Departure</h2><p>Second.</p></section>'''})
    assert canonical(doc) == [
        ('Part I', 'Part I', None),
        ('Arrival', 'Arrival At dawn First.', None),
        ('Departure', 'Departure Second.', None),
    ]


def test_explicit_chapter_keeps_existing_toc_label_and_group(tmp_path):
    nav = '''<html><body><nav role="doc-toc"><ol><li><span>Part</span><ol>
        <li><a href="../a.xhtml#chapter">Named chapter</a></li>
        </ol></li></ol></nav></body></html>'''
    doc = make_epub(tmp_path / 'book.epub', {'a.xhtml':
        '<div id="chapter"><section role="doc-chapter"><h2>One</h2><p>Text.</p></section></div>'},
        nav, epub3=True)
    assert canonical(doc) == [('Named chapter', 'One Text.', 'Part')]


@pytest.mark.parametrize('epub3', [False, True])
def test_navigation_decodes_legacy_entities_and_reports_unknown_ones(tmp_path, epub3):
    label = 'Chapter&nbsp;one &mdash; Arrival'
    if epub3:
        toc = f'''<html><body><nav role="doc-toc"><ol><li><a href="../a.xhtml">{label}</a></li>
            </ol></nav></body></html>'''
    else:
        toc = f'''<ncx><navMap><navPoint><navLabel><text>{label}</text></navLabel>
            <content src="../a.xhtml"/></navPoint></navMap></ncx>'''
    bodies = {'a.xhtml': '<p>First.</p>'}
    doc = make_epub(tmp_path / 'book.epub', bodies, toc, epub3)
    assert doc.navigation[0].title == doc.chapters[0].title == 'Chapter\u00a0one — Arrival'
    with pytest.raises(ValueError, match=r'OPS/nav/toc\.(ncx|xhtml)'):
        make_epub(tmp_path / 'bad.epub', bodies, toc.replace('&nbsp;', '&unknownEntity;'), epub3)


def test_nested_folders_and_root_chapters_share_spine_numbering(tmp_path):
    toc = '''<html><body><nav role="doc-toc"><ol>
        <li><span>Last</span><ol><li><a href="../d.xhtml">D</a></li></ol></li>
        <li><a href="../c.xhtml">C</a></li>
        <li><span>First</span><ol><li><a href="../b.xhtml">B</a></li>
        <li><a href="../a.xhtml">A</a></li></ol></li>
        </ol></nav></body></html>'''
    path = tmp_path / 'book.epub'
    make_epub(path, {f'{name}.xhtml': f'<p>{name}.</p>' for name in 'abcd'}, toc, epub3=True)
    jobs, _, _ = build_jobs([path], tmp_path / 'out', fresh=False)
    assert [(Path(j.output_subdir).as_posix(), j.output_name) for j in jobs] == [
        ('book/01-First', '01-A'), ('book/01-First', '02-B'),
        ('book', '02-C'), ('book/03-Last', '01-D'),
    ]
