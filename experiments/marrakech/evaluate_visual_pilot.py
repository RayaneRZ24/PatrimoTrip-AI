"""Calibrate and verify the Marrakech descriptor experiment independently of the Paris policy."""
import argparse
import html
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / 'hybrid-v1'
DATA = ROOT / 'morocco-marrakech-v1/visual-pilot-v1'
sys.path.insert(0, str(APP))

import evaluate_abstention as abstention
import visual_refs as visual
from run_local import save

SITES = {'Q1137533': 'Mosquée Koutoubia', 'Q2465115': 'Palais de la Bahia', 'Q1560540': 'Médersa Ben Youssef'}


def dataset():
    acquired = json.loads((DATA / 'acquisition.json').read_text(encoding='utf-8'))
    selection = json.loads(Path(__file__).with_name('visual_selection.json').read_text(encoding='utf-8'))
    review = json.loads(Path(__file__).with_name('visual_review.json').read_text(encoding='utf-8'))
    expected = {x['id']: x for x in selection}
    splits = defaultdict(list)
    authors = {}
    fingerprints = set()
    source_pages = set()
    for row, path in visual.checked_assets(DATA, acquired['photos']):
        key = row['id']
        if key not in expected or key not in review['images'] or any(row[k] != v for k, v in expected.pop(key).items()):
            raise ValueError('Image absente de la sélection ou de la revue : ' + key)
        split, author, original, page = (row[k] for k in ['split', 'author_group', 'source_sha1', 'source_page'])
        if author in authors and authors[author] != split or original in fingerprints or page in source_pages:
            raise ValueError('Fuite entre ensembles ou source répétée : ' + key)
        authors[author] = split
        fingerprints.add(original)
        source_pages.add(page)
        splits[split].append(({**row, 'asset_id': key, 'expected_site_id': row['site_id'],
                               'kind': 'outside' if row['site_id'] == 'unknown' else 'known',
                               'review_note': review['images'][key]}, path))
    counts = {s: dict(Counter(r['site_id'] for r, _ in rows)) for s, rows in splits.items()}
    if (not acquired['complete'] or expected or counts != {
        'references': dict.fromkeys(SITES, 3), 'calibration': {**dict.fromkeys(SITES, 1), 'unknown': 3},
        'heldout': {**dict.fromkeys(SITES, 2), 'unknown': 3},
    }):
        raise ValueError('Les groupes de photos du pilote sont incomplets.')
    return dict(splits)


def gallery(splits, results):
    cards = []
    for split, title in [('references', 'Références'), ('calibration', 'Calibration'), ('heldout', 'Test')]:
        cards.append(f'<h2>{title}</h2><section>')
        for row, _ in sorted(splits[split], key=lambda pair: pair[0]['id']):
            key = row['id']
            name = SITES.get(row['site_id'], row.get('subject', 'Hors catalogue'))
            r = results.get(key)
            result = '' if not r else ('Proposition · ' + SITES[r['proposed_site_id']] if r['decision'] == 'propose' else 'Abstention')
            esc = html.escape
            cards.append(f'<figure><a href="{esc(row["image"], quote=True)}"><img loading="lazy" src="{esc(row["image"], quote=True)}" alt="{esc(name, quote=True)}"></a>'
                         f'<figcaption><strong>{esc(name)}</strong><br>{esc(row["review_note"])}<br>{esc(result)}<br>'
                         f'{esc(row["author"])} · <a href="{esc(row["license_url"], quote=True)}">{esc(row["license"])}</a> · '
                         f'<a href="{esc(row["source_page"], quote=True)}">Commons</a><br>{esc(row["change"])}</figcaption></figure>')
        cards.append('</section>')
    page = ('<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>Photos de contrôle de Marrakech</title><style>body{max-width:1120px;margin:32px auto;padding:0 16px;'
            'font:16px system-ui;color:#183027;background:#f6f4ee}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px}'
            'figure{margin:0;background:white;border:1px solid #dbded7;border-radius:8px;overflow:hidden}img{width:100%;height:220px;'
            'object-fit:contain;background:#ebe9e0}figcaption{padding:10px;line-height:1.5}a{color:#175844}</style>'
            '<h1>Photos de contrôle de Marrakech</h1><p>Clique sur une image pour ouvrir le JPEG. Les résultats affichés '
            'proviennent de DINOv2. Sur les vues de détail, le contexte peut être insuffisant pour identifier un lieu.</p>' + ''.join(cards))
    (DATA / 'index.html').write_text(page, encoding='utf-8')


def evaluate(output):
    output.mkdir(parents=True, exist_ok=False)
    splits = dataset()
    save(output / 'dataset.json', {key: [row for row, _ in rows] for key, rows in splits.items()})
    folder = APP / 'models/dinov2-small-onnx'
    encoder = visual.Encoder(folder, visual.fetch_model(folder))
    result = abstention.run_protocol(encoder, splits['references'], splits, output / 'vectors', output)
    result.update(dataset_sha256=visual.sha(output / 'dataset.json'), implementation_sha256=visual.sha(Path(__file__)),
                  scope='DINOv2 uniquement, choix explicite de Marrakech, petit pilote non représentatif.',
                  outside_subject_overlap=['Palais El Badi', 'Mosquée de la Kasbah'],
                  application_admission='evaluation_only')
    save(output / 'summary.json', result)
    scored = {}
    for split in ('calibration', 'heldout'):
        for row in json.loads((output / (split + '-results.json')).read_text(encoding='utf-8')):
            scored[row['asset_id']] = row
    if not (DATA / 'index.html').exists():
        gallery(splits, scored)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


def classify(image, run):
    from photo_local import load_image
    load_image(image)
    splits = dataset()
    folder = APP / 'models/dinov2-small-onnx'
    encoder = visual.Encoder(folder, visual.fetch_model(folder))
    report = json.loads((run / 'summary.json').read_text(encoding='utf-8'))
    if visual.sha(run / 'policy.json') != report['policy_sha256'] or visual.sha(run / 'dataset.json') != report['dataset_sha256']:
        raise ValueError('Rapport ou seuils modifiés.')
    frozen = json.loads((run / 'dataset.json').read_text(encoding='utf-8'))
    if frozen['references'] != [r for r, _ in splits['references']]:
        raise ValueError('Les références diffèrent des références évaluées.')
    policy = json.loads((run / 'policy.json').read_text(encoding='utf-8'))
    if policy['descriptor_namespace'] != encoder.namespace:
        raise ValueError('Le modèle visuel diffère de celui évalué.')
    bank = []
    for row, path in splits['references']:
        vector, _ = visual.cached_encode(encoder, path, run / 'vectors')
        bank.append({'site_id': row['site_id'], 'sha256': row['sha256'], 'vector': vector})
    rank = visual.rank_vector(encoder.encode(image), bank)
    feat = abstention.features({'top3_candidates': rank})
    decision = abstention.decide(feat, policy['rule'])
    print(json.dumps({**decision, 'monument': SITES.get(decision['proposed_site_id']),
                      'scores': [{'monument': SITES[r['site_id']], 'similarité': r['cosine_similarity']} for r in rank],
                      'note': 'Calcul expérimental par DINOv2. La décision utilise les seuils du pilote.'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--image', type=Path)
    args = parser.parse_args()
    if args.image:
        classify(args.image, args.run)
    else:
        evaluate(args.run)
