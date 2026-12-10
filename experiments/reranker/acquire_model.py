"""Acquire a pinned, public multilingual reranker; no user data leaves this computer."""
import hashlib
import json
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO = 'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1'
DEST = ROOT / 'models/mmarco-minilm'


def request(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'PatrimoTripAI-university-local/1.0'}), timeout=60)


def acquire():
    DEST.mkdir(parents=True, exist_ok=True)
    manifest = DEST / 'provenance.json'
    if manifest.exists():
        lock = json.loads(manifest.read_text(encoding='utf-8'))
        for name, expected in lock['sha256'].items():
            if hashlib.sha256((DEST / name).read_bytes()).hexdigest() != expected:
                raise ValueError('Existing model changed: ' + name)
        print('Verified existing reranker', flush=True)
        return
    with request('https://huggingface.co/api/models/' + REPO + '?blobs=true') as r:
        info = json.load(r)
    if info.get('cardData', {}).get('license') != 'apache-2.0':
        raise ValueError('Expected Apache-2.0 license')
    revision = info['sha']
    wanted = {'config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json',
              'special_tokens_map.json', 'sentencepiece.bpe.model', 'README.md', 'LICENSE'}
    files = [f for f in info['siblings'] if f['rfilename'] in wanted]
    if not {'config.json', 'model.safetensors', 'tokenizer.json'}.issubset({f['rfilename'] for f in files}):
        raise ValueError('Required files unavailable')
    checks = {}
    for f in files:
        name = f['rfilename']; target = DEST / name
        if target.exists():
            raise ValueError('Unmanifested destination exists: ' + name)
        url = 'https://huggingface.co/' + REPO + '/resolve/' + revision + '/' + urllib.parse.quote(name)
        temp = target.with_suffix(target.suffix + '.part')
        sha = hashlib.sha256(); count = 0; last = 0
        print('Download', name, flush=True)
        with request(url) as r, temp.open('wb') as stream:
            while block := r.read(1024 * 1024):
                stream.write(block); sha.update(block); count += len(block)
                if count - last >= 64 * 1024 * 1024:
                    print(name, count // 1024**2, 'MiB', flush=True); last = count
                if count > 650 * 1024 * 1024:
                    raise ValueError('File exceeds expected budget')
        expected = f.get('lfs', {}).get('sha256')
        if expected and sha.hexdigest() != expected:
            raise ValueError('Weight hash mismatch')
        if not expected:
            b = temp.read_bytes()
            if hashlib.sha1(b'blob ' + str(len(b)).encode() + b'\0' + b).hexdigest() != f['blobId']:
                raise ValueError('Git blob hash mismatch')
        temp.replace(target); checks[name] = sha.hexdigest()
    manifest.write_text(json.dumps({'repository': REPO, 'revision': revision, 'license': 'apache-2.0',
                                    'sha256': checks, 'remote_code': False, 'inference_and_training': 'local'}, indent=2) + '\n', encoding='utf-8')
    print('Reranker pinned:', revision, flush=True)


if __name__ == '__main__':
    acquire()
