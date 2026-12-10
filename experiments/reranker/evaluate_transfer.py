"""Compare frozen and adapted rerankers on Marrakech, never used for training."""
import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
sys.path.insert(0,str(ROOT/'hybrid-v1'))
import heritage_catalog
import rag_local
from train_evaluate import metrics, save


def evaluate(args):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.set_num_threads(4)
    corpus=heritage_catalog.corpus()
    controls=json.loads((ROOT/'morocco-marrakech-v1/source-reviews/control-questions.json').read_text(encoding='utf-8'))
    annotated=[c for c in controls['cases'] if c['relevant_claim_ids']]
    by_claim={p['claim_id']:p for p in corpus.passages.values() if p.get('source_type')=='reviewed_editorial'}
    data={'queries':[{'query_id':c['case_id'],'positive_ids':[by_claim[cid]['passage_id'] for cid in c['relevant_claim_ids']]} for c in annotated]}
    rankings={'bm25':{c['case_id']:corpus.bm25(c['question'],site_id=c['site_id']) for c in annotated}}
    seconds={}
    for method,path in [('original_reranker',ROOT/'models/mmarco-minilm'),('adapted_reranker',ROOT/args.checkpoint)]:
        model=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True,trust_remote_code=False)
        tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
        model.eval();rankings[method]={};started=time.perf_counter()
        for c in annotated:
            ids=list(rankings['bm25'][c['case_id']])
            # Include every reviewed candidate for the same selected monument.
            ids += [p['passage_id'] for p in by_claim.values() if p['site_id']==c['site_id'] and p['passage_id'] not in ids]
            values=[]
            for start in range(0,len(ids),4):
                batch=ids[start:start+4]
                encoded=tokenizer([c['question']]*len(batch),[corpus.passages[p]['text'] for p in batch],
                                  padding=True,truncation=True,max_length=192,return_tensors='pt')
                with torch.inference_mode():values.extend(model(**encoded).logits.flatten().tolist())
            rankings[method][c['case_id']]=[pid for _,pid in sorted(zip(values,ids),key=lambda x:(-x[0],x[1]))]
        seconds[method]=time.perf_counter()-started
        del model,tokenizer;gc.collect()
    report={'dataset':'Marrakech development controls, not used for reranker training; small per-site candidate pools',
            'checkpoint':args.checkpoint,'queries':len(annotated),'device':'cpu',
            'methods':{method:metrics(ranking,data) for method,ranking in rankings.items()},
            'scoring_seconds':seconds,'application_reranker_enabled':False,
            'judgment_limit':'Known relevant paragraphs, not exhaustive semantic answer quality.'}
    save(ROOT/'experiments/reranker/results'/args.run/'marrakech-transfer.json',report)
    print(json.dumps({m:{k:v for k,v in d.items() if k!='cases'} for m,d in report['methods'].items()},indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--checkpoint',required=True);parser.add_argument('--run',required=True)
    evaluate(parser.parse_args())
