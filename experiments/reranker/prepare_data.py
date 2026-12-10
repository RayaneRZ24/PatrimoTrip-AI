"""Small traceable adaptation pilot, grouped by monument; not 800 verified human examples."""
import hashlib
import json
import re
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / 'data'
SPLITS = {'train': ['Q243', 'Q1075988', 'Q64436', 'Q28785', 'Q188977', 'Q189503'],
          'validation': ['Q2981', 'Q187840'], 'test': ['Q188856', 'Q193193']}


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def prepare(output=OUT, expanded=False):
    corpus = ROOT / 'hybrid-v1/corpus'
    passages = {p['passage_id']: p for p in map(json.loads, (corpus/'passages.jsonl').read_text(encoding='utf-8').splitlines())}
    docs = {d['document_id']: d for d in map(json.loads, (corpus/'documents.jsonl').read_text(encoding='utf-8').splitlines())}
    cases = json.loads((ROOT/'hybrid-v1/cases.json').read_text(encoding='utf-8'))['cases']
    report = {'monument_splits': SPLITS, 'label_origin': 'Existing partial evidence annotations, checked for exact source containment',
              'negative_policy': 'Passages about different monuments in the SAME split; lexical mining during training',
              'limitations': 'Small development-derived pilot; not an independent project benchmark and not 800 manually verified triplets.',
              'marrakech_in_training': False, 'splits': {}}
    doc_sets = []
    for split, sites in SPLITS.items():
        candidates, queries = {}, []
        for case in cases:
            if case['expected_site_id'] not in sites or not case['case_id'].startswith(case['expected_site_id']+'-'):
                continue
            ann = case['annotated_quotes'][0]; p = passages[ann['passage_id']]
            quote = ann['quote']; text = p['text']
            if quote not in text: raise ValueError('Positive source mismatch')
            spans = re.split(r'(?<=[.!?])\s+', text)
            unit = next((s for s in spans if quote in s), text)
            # Keep positive proof in the model's input; never cut it arbitrarily.
            if len(unit) > 1400: raise ValueError('Positive too long')
            source = docs[p['document_id']]['source']
            pid = p['document_id'] + ':' + hashlib.sha256(unit.encode()).hexdigest()[:12]
            candidates[pid] = {'passage_id': pid, 'document_id': p['document_id'], 'site_id': p['site_id'],
                               'text': source['title']+'\n'+unit, 'original_passage_id': p['passage_id'],
                               'citation_url': source['url'], 'license': source['license']}
            queries.append({'query_id': case['case_id'], 'site_id': case['expected_site_id'],
                            'question': case['question'], 'positive_ids': [pid], 'verified_quote': quote})
        # A sentence can support more than one annotation; collect all known exact supports.
        for q in queries:
            q['positive_ids'] = sorted(pid for pid, p in candidates.items()
                                       if p['site_id'] == q['site_id'] and q['verified_quote'] in p['text'])
        if expanded and split == 'train':
            heldout_names = ['notre dame', 'garnier', 'pantheon', 'sainte chapelle']
            import sys
            sys.path.insert(0,str(ROOT/'hybrid-v1'))
            import rag_local
            for p in passages.values():
                if p['site_id'] not in sites or len(p['text']) < 150: continue
                if any(name in ' '.join(rag_local.normalized_words(p['text'])) for name in heldout_names): continue
                source = docs[p['document_id']]['source']
                pid = 'negative:' + p['passage_id']
                candidates[pid] = {'passage_id':pid, 'document_id':p['document_id'], 'site_id':p['site_id'],
                                   'text':source['title']+'\n'+p['text'][:650], 'original_passage_id':p['passage_id'],
                                   'citation_url':source['url'], 'license':source['license'], 'negative_only':True}
        result = {'split': split, 'monuments': sites, 'candidates': list(candidates.values()), 'queries': queries}
        save(output/(split+'.json'), result)
        documents = {p['document_id'] for p in candidates.values()}
        doc_sets.append(documents)
        report['splits'][split] = {'questions': len(queries), 'passages': len(candidates), 'documents': sorted(documents)}
    if any(a & b for i,a in enumerate(doc_sets) for b in doc_sets[i+1:]): raise ValueError('Document leakage')
    report['expanded_train_negatives'] = expanded
    report['relevance_limit'] = 'Positive facts retain exact known evidence. Cross-monument negatives are generated and filtered automatically, not independently reviewed pair by pair.'
    save(output/'manifest.json', report)
    print(json.dumps(report, ensure_ascii=True, indent=2), flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--expanded',action='store_true');parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args();prepare(args.output,args.expanded)
