"""Install the reviewed documentary extension without touching the frozen Paris corpus."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'hybrid-v1'))
import rag_local as rag


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def integrate():
    pilot = ROOT / 'morocco-marrakech-v1'
    original = pilot / 'reviewed-rag-v1/corpus'
    rag.verified_corpus(original)
    target = ROOT / 'hybrid-v1/extensions/marrakech/corpus'
    if (target / 'checksums.json').exists(): rag.verified_corpus(target)
    target.mkdir(parents=True, exist_ok=True)
    registry = {s['id']: s for s in json.loads((pilot / 'source-reviews/sources.json').read_text(encoding='utf-8'))['sources']}
    docs = list(map(json.loads, (original / 'documents.jsonl').read_text(encoding='utf-8').splitlines()))
    passages = list(map(json.loads, (original / 'passages.jsonl').read_text(encoding='utf-8').splitlines()))
    for d in docs:
        d['source']['url'] = ''
        d['source']['review_label'] = 'Synthèse historique revue — formulation éditoriale, distincte des textes originaux'
    claims = {c['claim_id']: c for site in json.loads((pilot / 'source-reviews/reviews.json').read_text(encoding='utf-8'))['sites'] for c in site['claims']}
    for p in passages:
        claim = claims[p['claim_id']]
        p['reviewed_facet'] = claim['facet']
        p['answerability'] = 'unestablished' if p['claim_id'] == 'K05' else 'documented'
        p['citation_url'] = ''
        p['review_sources'] = [{k: registry[e['source_id']][k] for k in ['id', 'title', 'url', 'locator']}
                               for e in claim['evidence'] if registry[e['source_id']]['access'] == 'web_tool_text']
    by_doc = {d['document_id']: d for d in docs}
    for p in passages:
        source = by_doc[p['document_id']]['source']
        source.setdefault('review_sources', [])
        for ref in p['review_sources']:
            if ref not in source['review_sources']: source['review_sources'].append(ref)
    aliases = {'Q1137533': ['koutoubia', 'mosquée koutoubia'], 'Q2465115': ['bahia', 'palais bahia', 'palais de la bahia', 'palais el bahia'],
               'Q1560540': ['médersa ben youssef', 'medersa ben youssef', 'madrasa ben youssef', 'ben youssef']}
    websites = {'Q1137533': [], 'Q2465115': ['https://e-services.minculture.gov.ma/fr/tickets/palais-bahia'],
                'Q1560540': ['https://www.medersabenyoussef.ma/']}
    sites = json.loads((original / 'sites.json').read_text(encoding='utf-8'))
    for site in sites:
        site.update(aliases=aliases[site['site_id']], official_website_candidates=websites[site['site_id']],
                    visual_identification_status='not_enabled_pending_separate_calibration',
                    documentary_review_status='selected_claims_reviewed_with_qualifications',
                    visit_constraints={'opening_hours': None, 'ticket_prices': None, 'status': 'needs_verified_sources'})
    for name, data in [('documents.jsonl', docs), ('passages.jsonl', passages)]:
        (target / name).write_text(''.join(json.dumps(d, ensure_ascii=False) + '\n' for d in data), encoding='utf-8')
    save(target / 'sites.json', sites)
    for name in ['ATTRIBUTIONS.md']:
        (target / name).write_bytes((original / name).read_bytes())
    provenance = json.loads((original/'provenance.json').read_text(encoding='utf-8'))
    provenance.update(application_imported=True, installed_as_documentary_extension=True, automatic_visual_recognition_enabled=False,
                      preparation_corpus_sha256=rag.sha_file(original/'checksums.json'))
    save(target/'provenance.json',provenance)
    save(target / 'checksums.json', {p.name: rag.sha_file(p) for p in target.iterdir() if p.is_file() and p.name != 'checksums.json'})
    print('Documentary extension:', len(sites), 'sites,', len(passages), 'passages. Paris files preserved.')


if __name__ == '__main__': integrate()
