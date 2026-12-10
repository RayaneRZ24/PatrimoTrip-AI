"""Evaluate lexical retrieval only, using the application's BM25 implementation in a temporary index."""
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

from build_reviewed_corpus import ROOT, REVIEW, OUTPUT, digest, originals_unchanged, read, save

sys.path.insert(0, str(ROOT.parent / 'hybrid-v1'))
import hybrid


def evaluate():
    original_count = originals_unchanged()
    corpus_dir = OUTPUT / 'corpus'
    for name, expected in read(corpus_dir / 'provenance.json')['input_sha256'].items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or digest(path) != expected:
            raise ValueError('Review changed; rebuild before evaluating: ' + name)
    cases_path = REVIEW / 'control-questions.json'
    dataset = read(cases_path)
    rows = []
    with tempfile.TemporaryDirectory(prefix='marrakech-qa-', dir=OUTPUT) as temporary:
        folder = Path(temporary)
        shutil.copytree(corpus_dir, folder / 'corpus')
        corpus = hybrid.Corpus(folder)
        claim_passages = {p['claim_id']: p for p in corpus.passages.values()}
        for case in dataset['cases']:
            relevance = set(case['relevant_claim_ids'])
            if any(cid not in claim_passages for cid in relevance):
                raise ValueError('Unknown expected evidence: ' + case['case_id'])
            if any(claim_passages[cid]['site_id'] != case['site_id'] for cid in relevance):
                raise ValueError('Annotation belongs to another site: ' + case['case_id'])
            # Without an explicit site the application must clarify. Do not simulate a model's decision.
            started = time.perf_counter()
            ranking = corpus.bm25(case['question'], limit=10, site_id=case['site_id']) if case['site_id'] else []
            elapsed = time.perf_counter() - started
            selected = [corpus.passages[pid] for pid in ranking]
            if any(p['site_id'] != case['site_id'] for p in selected):
                raise ValueError('Cross-site retrieval: ' + case['case_id'])
            ids = [p['claim_id'] for p in selected]
            for p in selected:
                source_doc = next(d for d in map(json.loads, (corpus_dir / 'documents.jsonl').read_text(encoding='utf-8').splitlines())
                                  if d['document_id'] == p['document_id'])
                if source_doc['text'][p['start']:p['end']] != p['text']:
                    raise ValueError('Quotation mismatch: ' + p['passage_id'])
            scores = None
            if relevance:
                hits = [int(cid in relevance) for cid in ids]
                ideal = sum(1 / math.log2(i + 2) for i in range(min(5, len(relevance))))
                scores = {
                    'recall_at_5': len(set(ids[:5]) & relevance) / len(relevance),
                    'ndcg_at_5': sum(h / math.log2(i + 2) for i, h in enumerate(hits[:5])) / ideal,
                    'mrr_at_10': next((1 / (i + 1) for i, h in enumerate(hits[:10]) if h), 0.0)}
            rows.append({**case, 'retrieved_claim_ids': ids, 'metrics': scores,
                         'retrieval_seconds': elapsed,
                         'retrieved_editorial_passages': [{'claim_id': p['claim_id'], 'text': p['text'],
                                                          'citation_url': p['citation_url'],
                                                          'evidence_source_ids': p['evidence_source_ids']} for p in selected[:5]],
                         'model_answer': None, 'model_status': None,
                         'answer_assessment': 'editorial_target_only_no_model_execution'})
    positive = [r for r in rows if r['metrics'] is not None]
    averages = {key: sum(r['metrics'][key] for r in positive) / len(positive)
                for key in ('recall_at_5', 'ndcg_at_5', 'mrr_at_10')}
    result = {
        'status': 'lexical_control_complete', 'date': '2026-12-03',
        'dataset_role': dataset['dataset_role'], 'control_questions': len(rows),
        'retrieval_annotated_questions': len(positive),
        'unscored_absence_or_clarification_questions': len(rows) - len(positive),
        'metrics': averages, 'method': 'Existing hybrid.Corpus.bm25 with explicit site_id, top 10; no new ranking rules.',
        'sources_exact_span_checks': True, 'original_files_preserved': original_count,
        'original_claim_excerpts_checked_during_build': len(claim_passages),
        'model_generation_evaluated': False, 'abstention_behavior_evaluated': False,
        'dense_or_hybrid_retrieval_evaluated': False, 'application_imported': False,
        'limitations': 'Small development set written from the review, not independent test data. '
                       'Exact spans are editorial statements, not literal external quotations. '
                       'Answer quality, preservation of qualifications and refusals require the local model and human evaluation.',
        'input_sha256': {'control_questions': digest(cases_path), 'corpus_manifest': digest(corpus_dir / 'checksums.json'),
                         'ranking_implementation': digest(ROOT.parent / 'hybrid-v1' / 'hybrid.py')},
        'cases': rows}
    save(OUTPUT / 'results' / 'lexical-control.json', result)
    output = ['# Questions de contrôle du corpus de Marrakech', '',
              'Réponses attendues après revue documentaire. Aucune réponse de modèle n’est présentée ici.', '',
              'Les extraits récupérés et les scores de recherche sont dans lexical-control.json. '
              'La correspondance exacte d’un extrait à sa synthèse ne certifie pas sa vérité historique.', '']
    for row in rows:
        output += ['## ' + row['case_id'] + ' ' + row['question'], '',
                   '**Réponse attendue :** ' + row['expected_answer_fr'], '',
                   '**Statut attendu :** ' + row['expected_status'], '',
                   '**Preuves annotées :** ' + (', '.join(row['relevant_claim_ids']) or 'aucune'), '',
                   '**Résultats BM25 :** ' + (', '.join(row['retrieved_claim_ids'][:5]) or 'aucun'), '']
    (OUTPUT / 'results' / 'control-answers.md').write_text('\n'.join(output), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'cases'}, ensure_ascii=False, indent=2))
    return result


if __name__ == '__main__':
    evaluate()
