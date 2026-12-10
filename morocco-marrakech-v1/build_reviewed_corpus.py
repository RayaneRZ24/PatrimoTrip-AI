"""Prepare a separate editorial corpus from reviewed claims; never ingest raw articles wholesale."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
REVIEW = ROOT / 'source-reviews'
OUTPUT = ROOT / 'reviewed-rag-v1'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def originals_unchanged():
    """Verify original evidence and the archived pre-integration application originals."""
    checks = read(REVIEW / 'original-files.json')
    for name, expected in checks.items():
        path = (WORKSPACE / name).resolve()
        if not path.is_relative_to(WORKSPACE.resolve()): raise ValueError('Invalid original path: '+name)
        if digest(path) != expected:
            archived = WORKSPACE / 'backups/2026-12-03-before-integration' / name
            if not name.startswith('hybrid-v1/') or not archived.is_file() or digest(archived) != expected:
                raise ValueError('Original evidence changed and no verified archive exists: ' + name)
    return len(checks)


def build():
    original_count = originals_unchanged()
    reviews = read(REVIEW / 'reviews.json')
    registry = read(REVIEW / 'sources.json')
    source_ids = {s['id'] for s in registry['sources']}
    corpus = OUTPUT / 'corpus'
    if (corpus / 'checksums.json').exists():
        for name, expected in read(corpus / 'checksums.json').items():
            path = (corpus / name).resolve()
            if not path.is_relative_to(corpus.resolve()) or digest(path) != expected:
                raise ValueError('Generated file modified; review before rebuilding: ' + name)
    documents, passages, provenance = [], [], []
    seen = set()
    for site in reviews['sites']:
        sid = site['site_id']
        snapshot = read(ROOT / 'text-snapshots' / (sid + '.json'))
        original = snapshot['text']
        if hashlib.sha256(original.encode('utf-8')).hexdigest() != snapshot['text_sha256']:
            raise ValueError('Snapshot text hash mismatch: ' + sid)
        document_id = 'reviewed:' + sid + ':2026-12-03'
        text, sections = '', []
        for claim in site['claims']:
            cid = claim['claim_id']
            if cid in seen:
                raise ValueError('Duplicate claim: ' + cid)
            seen.add(cid)
            excerpt = claim['source_excerpt']
            if original.count(excerpt) != 1:
                raise ValueError('Ambiguous or missing original excerpt: ' + cid)
            if not claim['evidence'] or any(e['source_id'] not in source_ids for e in claim['evidence']):
                raise ValueError('Missing evidence: ' + cid)
            if claim['decision'] not in ('retain', 'retain_qualified'):
                continue
            start = len(text)
            body = claim['editorial_text_fr']
            text += body + '\n\n'
            end = start + len(body)
            section = {'path': [cid, claim['facet']], 'start': start, 'end': end}
            sections.append(section)
            raw_start = original.index(excerpt)
            evidence = {
                'claim_id': cid, 'site_id': sid, 'decision': claim['decision'],
                'original_snapshot': 'text-snapshots/' + sid + '.json',
                'original_text_sha256': snapshot['text_sha256'],
                'original_revision': snapshot['source']['revision_id'],
                'original_citation_url': snapshot['source']['url'],
                'original_excerpt': {'start': raw_start, 'end': raw_start + len(excerpt), 'text': excerpt},
                'interpretation': claim['rationale_fr'], 'external_evidence': claim['evidence'],
                'editorial_text_fr': body,
                'warning': 'Editorial wording; not an exact quotation from Wikipedia or external references.'}
            provenance.append(evidence)
            passages.append({
                'passage_id': document_id + ':' + cid, 'document_id': document_id,
                'site_id': sid, 'claim_id': cid, 'source_type': 'reviewed_editorial',
                'license': 'CC BY-SA 4.0', 'citation_url': '../../source-reviews/reviews.json',
                'section_path': section['path'], 'start': start, 'end': end, 'text': body,
                'requires_qualification': claim['decision'] == 'retain_qualified',
                'evidence_source_ids': [e['source_id'] for e in claim['evidence']]})
        documents.append({
            'document_id': document_id, 'site_id': sid, 'text': text, 'sections': sections,
            'content_sha256': hashlib.sha256(text.encode('utf-8')).hexdigest(),
            'source': {'type': 'reviewed_editorial', 'title': site['title'] + ' — synthèse historique revue',
                       'url': '../../source-reviews/reviews.json', 'license': 'CC BY-SA 4.0',
                       'license_url': 'https://creativecommons.org/licenses/by-sa/4.0/',
                       'attribution': 'Adaptation éditoriale des contributeurs de Wikipédia ; références et modifications dans provenance.json.',
                       'original_source': snapshot['source'], 'review_date': reviews['review_date'],
                       'note': 'A citation to this document quotes the editorial synthesis, not the external original.'}})
    corpus.mkdir(parents=True, exist_ok=True)
    for name, rows in [('documents.jsonl', documents), ('passages.jsonl', passages)]:
        (corpus / name).write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
    save(corpus / 'sites.json', read(ROOT / 'sites.json'))
    inputs = [REVIEW / 'reviews.json', REVIEW / 'sources.json', REVIEW / 'original-files.json',
              REVIEW / 'imported' / 'Q1137533-stockstill-2018.json']
    save(corpus / 'provenance.json', {
        'application_imported': False, 'statement_type': 'editorial_summaries_with_source_links',
        'external_full_text_archived': False, 'original_files_preserved': original_count,
        'application_originals_archive': 'backups/2026-12-03-before-integration',
        'input_sha256': {p.relative_to(ROOT).as_posix(): digest(p) for p in inputs},
        'claims': provenance})
    (corpus / 'ATTRIBUTIONS.md').write_text(
        '# Attribution du corpus revu de Marrakech\n\n'
        'Textes éditoriaux dérivés des trois instantanés Wikipédia : contributeurs de Wikipédia, CC BY-SA 4.0. '
        'Les liens vers les révisions et les attributions originales sont dans documents.jsonl et provenance.json. '
        'Modifications : sélection, réécriture, suppression des affirmations litigieuses et qualification des incertitudes, le 3 décembre 2026.\n\n'
        'Les références externes servent à vérifier les faits. Leur texte intégral et leurs images ne sont pas redistribués ; '
        'aucune licence ouverte ne leur est attribuée. Les petites citations de contrôle sont dans source-reviews/sources.json. '
        'Les synthèses ne sont jamais présentées comme des citations littérales de ces sources.\n\n'
        'Coordonnées et métadonnées structurées : Wikidata, CC0. Les photos ne sont pas incluses dans cet index ; '
        'leurs crédits et licences restent dans les fichiers originaux du pilote.\n', encoding='utf-8')
    names = ('sites.json', 'documents.jsonl', 'passages.jsonl', 'provenance.json', 'ATTRIBUTIONS.md')
    save(corpus / 'checksums.json', {name: digest(corpus / name) for name in names})
    result = {'sites': len(documents), 'passages': len(passages), 'original_files_preserved': original_count,
              'application_imported': False, 'models_run': False}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == '__main__':
    build()
