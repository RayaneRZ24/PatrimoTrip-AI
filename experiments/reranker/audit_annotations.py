"""Check source spans and split membership for the trained triplets and export the reviewed sample."""
import hashlib
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read(file):
    return json.loads(file.read_text(encoding='utf-8'))


def audit():
    review_path = HERE / 'annotation_review.json'
    triplet_path = HERE / 'results/expanded-v2/training-triplets.json'
    review, triplets = read(review_path), read(triplet_path)['triplets']
    corpus = ROOT / 'hybrid-v1/corpus'
    docs = {d['document_id']: d for d in map(json.loads, (corpus / 'documents.jsonl').read_text(encoding='utf-8').splitlines())}
    spans = {p['passage_id']: p for p in map(json.loads, (corpus / 'passages.jsonl').read_text(encoding='utf-8').splitlines())}
    groups = {split: read(HERE / 'data-expanded' / (split + '.json')) for split in ('train', 'validation', 'test')}
    used_docs, used_sites = set(), set()
    queries = {}
    for group in groups.values():
        passages = {p['passage_id']: p for p in group['candidates']}
        group_docs = set()
        for p in passages.values():
            raw = spans[p['original_passage_id']]
            document = docs[p['document_id']]
            title, text = p['text'].split('\n', 1)
            if (raw['document_id'] != p['document_id'] or raw['site_id'] != p['site_id'] or p['site_id'] not in group['monuments'] or
                raw['text'] != document['text'][raw['start']:raw['end']] or text not in raw['text'] or
                p['license'] != document['source']['license'] or p['citation_url'] != document['source']['url'] or
                title != document['source']['title']):
                raise ValueError('Provenance incohérente : ' + p['passage_id'])
            group_docs.add(p['document_id'])
        if used_docs & group_docs or used_sites & set(group['monuments']):
            raise ValueError('Documents ou monuments partagés entre groupes.')
        used_docs.update(group_docs)
        used_sites.update(group['monuments'])
        for q in group['queries']:
            if not q['positive_ids'] or q['query_id'] in queries:
                raise ValueError('Annotation positive absente ou dupliquée.')
            for pid in q['positive_ids']:
                if q['verified_quote'] not in passages[pid]['text'] or q['site_id'] != passages[pid]['site_id']:
                    raise ValueError('Extrait positif incorrect : ' + q['query_id'])
            queries[q['query_id']] = q
    train = {p['passage_id']: p for p in groups['train']['candidates']}
    train_questions = {q['query_id'] for q in groups['train']['queries']}
    if set(review['positives']) != set(queries) or set(review['negative_review']) != train_questions:
        raise ValueError('La revue ne correspond pas au jeu de questions.')
    reviewed_pairs, counts, triplet_keys = [], Counter(), set()
    for item in triplets:
        qid, positive, negative = (item[k] for k in ('query_id', 'positive_id', 'negative_id'))
        q, p, n = queries[qid], train[positive], train[negative]
        key = (qid, positive, negative)
        if (key in triplet_keys or qid not in train_questions or item['question'] != q['question'] or
            positive not in q['positive_ids'] or p['site_id'] == n['site_id'] or p['document_id'] == n['document_id']):
            raise ValueError('Triplet incohérent : ' + qid)
        triplet_keys.add(key)
        notes = review['negative_review'][qid]
        if counts[qid] < len(notes):
            reviewed_pairs.append({'query_id': qid, 'question': q['question'], 'positive': p, 'negative': n,
                                   'decision': 'negative_confirmed_in_sample', 'reason': notes[counts[qid]]})
        counts[qid] += 1
    out = HERE / 'results/expanded-v2'
    summary = {'positive_questions_reviewed': len(queries), 'partial_positive_ids': review['partial_positive_ids'],
               'triplets_provenance_and_split_checked': len(triplets), 'negative_pairs_reviewed_from_sample': len(reviewed_pairs),
               'negative_pairs_without_semantic_review': len(triplets) - len(reviewed_pairs),
               'triplets_sha256': hashlib.sha256(triplet_path.read_bytes()).hexdigest(),
               'review_sha256': hashlib.sha256(review_path.read_bytes()).hexdigest(),
               'reviewer': 'assistant', 'split_overlap_detected': False, 'reviewed_pairs': reviewed_pairs}
    (out / 'annotation-audit.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k != 'reviewed_pairs'}, indent=2))


if __name__ == '__main__':
    audit()
