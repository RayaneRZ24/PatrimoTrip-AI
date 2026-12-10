"""CPU-only local partial fine-tuning and three-way reranker comparison."""
import argparse
import hashlib
import json
import math
import os
import random
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
sys.path.insert(0, str(ROOT/'hybrid-v1'))
import rag_local


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def lexical(data):
    db = sqlite3.connect(':memory:')
    db.execute("CREATE VIRTUAL TABLE candidates USING fts5(id UNINDEXED, body, tokenize='unicode61 remove_diacritics 2')")
    for p in data['candidates']: db.execute('INSERT INTO candidates VALUES (?,?)', (p['passage_id'], p['text']))
    rankings = {}
    for q in data['queries']:
        match = ' OR '.join('"'+w+'"' for w in rag_local.keywords(q['question']))
        ids = [row[0] for row in db.execute('SELECT id FROM candidates WHERE candidates MATCH ? ORDER BY bm25(candidates), id', (match,))] if match else []
        rankings[q['query_id']] = ids+[p['passage_id'] for p in data['candidates'] if p['passage_id'] not in ids]
    db.close()
    return rankings


def metrics(rankings, data):
    rows = []
    for q in data['queries']:
        ranks = rankings[q['query_id']]; positive = set(q['positive_ids'])
        flags = [int(pid in positive) for pid in ranks]
        ideal = sum(1/math.log2(i+2) for i in range(min(5,len(positive))))
        rows.append({'query_id': q['query_id'], 'ranking': ranks,
                     'recall_at_5': len(set(ranks[:5]) & positive)/len(positive),
                     'ndcg_at_5': sum(h/math.log2(i+2) for i,h in enumerate(flags[:5]))/ideal,
                     'mrr_at_10': next((1/(i+1) for i,h in enumerate(flags[:10]) if h),0.0)})
    return {'questions': len(rows), **{k:sum(r[k] for r in rows)/len(rows) for k in ['recall_at_5','ndcg_at_5','mrr_at_10']}, 'cases':rows}


def run(args):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    torch.set_num_threads(4); torch.manual_seed(42); random.seed(42)
    directory = Path(__file__).resolve().parent
    data_dir = directory/args.data
    data = {s:json.loads((data_dir/(s+'.json')).read_text(encoding='utf-8')) for s in ['train','validation','test']}
    output = directory/'results'/args.run
    if (output/'report.json').exists(): raise ValueError('Existing run is never overwritten')
    output.mkdir(parents=True, exist_ok=True)
    base = ROOT/'models/mmarco-minilm'
    provenance = json.loads((base/'provenance.json').read_text(encoding='utf-8'))
    for name, expected in provenance['sha256'].items():
        if rag_local.sha_file(base/name) != expected: raise ValueError('Base model changed')
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    # Adapt only the final encoder block and ranking head; all lower layers stay fixed.
    for name, p in model.named_parameters(): p.requires_grad = 'encoder.layer.11.' in name or name.startswith('classifier.')
    trainable = [(name,p) for name,p in model.named_parameters() if p.requires_grad]
    if not trainable: raise ValueError('No trainable parameters selected')
    def parameter_hash():
        sha = hashlib.sha256()
        for name,p in trainable: sha.update(name.encode()); sha.update(p.detach().cpu().numpy().tobytes())
        return sha.hexdigest()
    initial_hash = parameter_hash()
    def scores(pairs):
        model.eval(); result=[]
        with torch.inference_mode():
            for start in range(0,len(pairs),args.batch_size):
                batch=pairs[start:start+args.batch_size]
                encoded=tokenizer([x[0] for x in batch],[x[1] for x in batch],padding=True,truncation=True,max_length=192,return_tensors='pt')
                result.extend(model(**encoded).logits.flatten().tolist())
        return result
    def rank(dataset):
        rankings={}
        for q in dataset['queries']:
            values=scores([(q['question'],p['text']) for p in dataset['candidates']])
            rankings[q['query_id']]=[p['passage_id'] for _,p in sorted(zip(values,dataset['candidates']),key=lambda x:(-x[0],x[1]['passage_id']))]
        return rankings
    started=time.perf_counter()
    baseline={s:{'bm25':metrics(lexical(d),d),'original_reranker':metrics(rank(d),d)} for s,d in data.items() if s!='train'}
    train = data['train']; by_id={p['passage_id']:p for p in train['candidates']}
    lexical_order=lexical(train); triples=[]
    for q in train['queries']:
        # Wrong-site negatives avoid declaring unlabelled same-site paraphrases false.
        site_aliases = {'Q243':['eiffel'],'Q1075988':['louvre'],'Q64436':['arc de triomphe'],
                        'Q28785':['sacre coeur'],'Q188977':['invalides'],'Q189503':['concorde']}
        negatives=[pid for pid in lexical_order[q['query_id']] if by_id[pid]['site_id']!=q['site_id'] and
                   not any(alias in ' '.join(rag_local.normalized_words(by_id[pid]['text'])) for alias in site_aliases[q['site_id']])][:args.negatives]
        for positive in q['positive_ids']:
            for negative in negatives: triples.append({'query_id':q['query_id'],'question':q['question'],
                                                       'positive_id':positive,'negative_id':negative})
    save(output/'training-triplets.json', {'role':'source_anchored_automated_negatives_not_exhaustively_human_verified','triplets':triples})
    optimizer=torch.optim.AdamW([p for _,p in trainable],lr=1e-5,weight_decay=.01)
    history=[]; best=-1; best_epoch=None; checkpoint=output/'adapted'
    for epoch in range(1,args.epochs+1):
        random.shuffle(triples); model.train(); losses=[]
        for start in range(0,len(triples),args.batch_size):
            batch=triples[start:start+args.batch_size]
            questions=[r['question'] for r in batch]*2
            texts=[by_id[r['positive_id']]['text'] for r in batch]+[by_id[r['negative_id']]['text'] for r in batch]
            inputs=tokenizer(questions,texts,padding=True,truncation=True,max_length=192,return_tensors='pt')
            outputs=model(**inputs).logits.flatten(); n=len(batch)
            loss=torch.nn.functional.softplus(outputs[n:]-outputs[:n]).mean()
            if not torch.isfinite(loss): raise ValueError('Nonfinite loss')
            optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_([p for _,p in trainable],1.0); optimizer.step()
            losses.append(loss.item())
            if (start//args.batch_size)%10==0: print(json.dumps({'epoch':epoch,'step':start//args.batch_size,'loss':round(loss.item(),4)}),flush=True)
        validation=metrics(rank(data['validation']),data['validation']); model.train()
        history.append({'epoch':epoch,'mean_loss':sum(losses)/len(losses),'validation':validation})
        if validation['ndcg_at_5']>best:
            best=validation['ndcg_at_5'];best_epoch=epoch
            model.save_pretrained(checkpoint,safe_serialization=True);tokenizer.save_pretrained(checkpoint)
        print('Epoch complete',epoch,'validation nDCG@5',validation['ndcg_at_5'],flush=True)
    final_hash=parameter_hash()
    if final_hash==initial_hash:raise ValueError('No model weights changed')
    del model,optimizer
    model=AutoModelForSequenceClassification.from_pretrained(checkpoint,local_files_only=True,trust_remote_code=False)
    adapted={s:metrics(rank(data[s]),data[s]) for s in ['validation','test']}
    report={'model':provenance,'torch':torch.__version__,'device':'cpu','epochs':args.epochs,
            'training_questions':len(train['queries']),'training_triplets':len(triples),
            'trainable_parameters':sum(p.numel() for _,p in trainable),'trainable_names':[n for n,_ in trainable],
            'training_weight_hash_before':initial_hash,'training_weight_hash_after':final_hash,
            'best_epoch_selected_on_validation_only':best_epoch,'history':history,
            'comparisons':{s:{**baseline[s],'adapted_reranker':adapted[s]} for s in adapted},
            'total_seconds':time.perf_counter()-started,'deployed_in_application':False,
            'limitations':['Small pilot from existing development annotations, not the 800–1500 verified triplets in the course example.',
                           'Monument and original-document splits are disjoint; candidate pools are small and separate by split.',
                           'Partial relevance annotations; retrieval scores do not certify answer truth.'],
            'data_directory':args.data,'dataset_manifest_sha256':rag_local.sha_file(data_dir/'manifest.json')}
    save(output/'report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['history','model','comparisons','trainable_names']},ensure_ascii=True,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True)
    parser.add_argument('--epochs',type=int,default=2);parser.add_argument('--batch-size',type=int,default=4)
    parser.add_argument('--data',default='data');parser.add_argument('--negatives',type=int,default=8)
    run(parser.parse_args())
