"""Verified documentary extensions, leaving the frozen Paris visual catalogue intact."""
import hashlib
import json
import pathlib
import threading

import hybrid
import rag_local as rag
from run_local import ROOT

LOCK = threading.Lock()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def catalogues(root=ROOT):
    root = pathlib.Path(root)
    folders = [root / 'corpus']
    extension = root / 'extensions/marrakech/corpus'
    if extension.is_dir(): folders.append(extension)
    for folder in folders: rag.verified_corpus(folder)
    return folders


def sites(root=ROOT):
    result = []
    for folder in catalogues(root): result.extend(read_json(folder / 'sites.json'))
    if len({s['site_id'] for s in result}) != len(result):
        raise ValueError('Monument dupliqué dans les extensions documentaires.')
    return result


def corpus(root=ROOT):
    root = pathlib.Path(root)
    folders = catalogues(root)
    if len(folders) == 1: return hybrid.Corpus(root)
    inputs = {str(p.relative_to(root)): rag.sha_file(p / 'checksums.json') for p in folders}
    key = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    destination = root / '.app-state/documentary-corpora' / key
    with LOCK:
        target = destination / 'corpus'
        if not (target / 'checksums.json').exists():
            target.mkdir(parents=True, exist_ok=True)
            for name in ['documents.jsonl', 'passages.jsonl']:
                combined = ''.join((folder / name).read_text(encoding='utf-8').rstrip() + '\n' for folder in folders)
                (target / name).write_text(combined, encoding='utf-8')
            (target / 'sites.json').write_text(json.dumps(sites(root), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
            (target / 'inputs.json').write_text(json.dumps(inputs, indent=2) + '\n', encoding='utf-8')
            checks = {name: rag.sha_file(target / name) for name in ['documents.jsonl', 'passages.jsonl', 'sites.json', 'inputs.json']}
            (target / 'checksums.json').write_text(json.dumps(checks, indent=2) + '\n', encoding='utf-8')
        return hybrid.Corpus(destination)
