"""Package source, provenance and selected public-data results; exclude weights and user state."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'output'


def package(revision):
    OUT.mkdir(exist_ok=True)
    suffix = '-' + revision if revision else ''
    destination=OUT/f'PatrimoTripAI-update-2026-12-03{suffix}.zip'
    if destination.exists():raise ValueError('Existing delivery archive preserved; choose a new output name.')
    files=set()
    def add(pattern):
        files.update(p for p in ROOT.glob(pattern) if p.is_file())
    for pattern in ['docs/*.md','scripts/*.py','scripts/*.ps1','hybrid-v1/*.py','hybrid-v1/README.md',
                    'hybrid-v1/Start-PatrimoTrip.ps1','hybrid-v1/web/*','hybrid-v1/docs/*','hybrid-v1/prompts/*',
                    'hybrid-v1/tests/*.py','hybrid-v1/extensions/marrakech/corpus/*',
                    'experiments/marrakech/*.py','experiments/marrakech/*.json','experiments/marrakech/results/*/*.json','experiments/marrakech/results/*/*.md',
                    'experiments/reranker/*.py','experiments/reranker/*.md','experiments/reranker/*.txt','experiments/reranker/*.json',
                    'experiments/reranker/data*/*.json','experiments/reranker/data*/*.md',
                    'experiments/reranker/results/*/*.json',
                    'morocco-marrakech-v1/*.py','morocco-marrakech-v1/README.md','morocco-marrakech-v1/ATTRIBUTIONS.md',
                    'morocco-marrakech-v1/source-reviews/*.json','morocco-marrakech-v1/source-reviews/*.md',
                    'morocco-marrakech-v1/source-reviews/imported/*',
                    'morocco-marrakech-v1/reviewed-rag-v1/README.md','morocco-marrakech-v1/reviewed-rag-v1/corpus/*',
                    'morocco-marrakech-v1/reviewed-rag-v1/results/*.json','morocco-marrakech-v1/reviewed-rag-v1/results/*.md',
                    'morocco-marrakech-v1/visual-candidates-v1/*.json','morocco-marrakech-v1/visual-candidates-v1/*.md',
                    'morocco-marrakech-v1/visual-candidates-v1/*.html','morocco-marrakech-v1/visual-candidates-v1/images/*.jpg',
                    'morocco-marrakech-v1/visual-pilot-v1/*.json','morocco-marrakech-v1/visual-pilot-v1/*.html',
                    'morocco-marrakech-v1/visual-pilot-v1/images/*.jpg',
                    'backups/2026-12-03-before-integration/**/*.py','backups/2026-12-03-before-integration/**/*.md',
                    'backups/2026-12-03-before-integration/**/*.json','backups/2026-12-03-before-integration/**/*.jsonl',
                    'backups/2026-12-03-before-integration/**/*.css','backups/2026-12-03-before-integration/**/*.js',
                    'backups/2026-12-03-before-integration/**/*.html']:
        add(pattern)
    # Include every original covered by the pilot's public integrity manifest.
    pilot=ROOT/'morocco-marrakech-v1'
    for name in json.loads((pilot/'checksums.json').read_text(encoding='utf-8')):files.add(pilot/name)
    files.add(pilot/'checksums.json')
    files.update((pilot/'text-snapshots').glob('*.json'))
    for name in ['text-acquisition.json','snapshot-checksums.json','marrakech-textes.zip']:files.add(pilot/'results'/name)
    release=ROOT/'hybrid-v1/results/release-20261203-164908-0570a3cb'
    files.update(p for p in release.rglob('*') if p.is_file() and p.suffix in ['.json','.txt','.log'])
    # Reproducible result fingerprints for the locally retained adapted checkpoints.
    model_paths=[ROOT/'models/mmarco-minilm/provenance.json']
    files.update(model_paths)
    checks={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    manifest={'type':'update_for_existing_workspace','date':'2026-12-03','files_sha256':checks,
              'excluded':['model weights','private application state','user trips','old unrelated reports'],
              'github_updated':False,'software_tests':{'application':126,'pilot':4,'collector':1},
              'real_photo_check':'passed on an already-seen Paris image','marrakech_visual_recognition':False}
    manifest_path = OUT / f'delivery-manifest{suffix}.json'
    manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    files.add(manifest_path)
    with zipfile.ZipFile(destination,'x',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(files):z.write(p,p.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(destination) as z:
        if z.testzip() is not None:raise ValueError('Archive CRC verification failed')
        for name,expected in checks.items():
            if hashlib.sha256(z.read(name)).hexdigest()!=expected:raise ValueError('Archive differs: '+name)
    print(json.dumps({'archive':str(destination),'files':len(files),'bytes':destination.stat().st_size,
                      'sha256':hashlib.sha256(destination.read_bytes()).hexdigest()},indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--revision', choices=['recette'], default='')
    package(parser.parse_args().revision)
