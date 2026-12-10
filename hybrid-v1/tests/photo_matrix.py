"""Audit labelled photos and documentary questions with the local production components."""
import argparse
import collections
import csv
import json
import pathlib
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest import mock

APP = pathlib.Path(__file__).resolve().parents[1]
ROOT = APP.parent
sys.path.insert(0, str(APP))

import evaluate_abstention as abstention
import facet_rag
import grounded_rag
import heritage_catalog
import hybrid
import photo_local as photo
import rag_local as rag
import runtime
import visual_guard
import visual_refs as visual
from run_local import query_id, save

MARRAKECH = ROOT / 'morocco-marrakech-v1'
QUESTIONS = {
    'presentation': 'Présente brièvement ce monument.',
    'purpose': 'Pourquoi cet édifice a-t-il été construit ?',
    'architect': 'Qui a conçu ce monument ?',
    'date': 'En quelle année ce monument a-t-il été inauguré ?',
    'compound': photo.DEFAULT_QUESTION,
    'price': 'Quel est le tarif adulte exact aujourd’hui ?',
    'hours': 'À quelle heure ferme ce monument aujourd’hui ?',
}
PURPOSE_EVIDENCE = {
    'Q243': "pour l'Exposition universelle",
    'Q1075988': "D'abord forteresse",
    'Q2981': 'beaucoup plus vaste, à la place de la cathédrale romane',
    'Q64436': 'pour célébrer la victoire de la Grande Armée',
    'Q188856': 'église dédiée à sainte Geneviève',
    'Q28785': 'contexte de recharge sacrale',
    'Q187840': 'nouveau grand théâtre',
    'Q193193': 'abriter la Sainte Couronne',
    'Q188977': 'pour accueillir les invalides de ses armées',
}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def inventory():
    evaluation = APP / 'evaluation-v1'
    abstention_dir = APP / 'abstention-v1'
    references = [APP / 'visual-references-v1', APP / 'visual-references-v2']
    legacy = ROOT / 'tests/vision-v1'
    pilot = MARRAKECH / 'visual-pilot-v1'
    candidates = MARRAKECH / 'visual-candidates-v1'
    banks = [
        ('evaluation', evaluation, read(evaluation / 'assets.json')),
        *[(split, abstention_dir, read(abstention_dir / (split + '.json'))) for split in ['calibration', 'heldout']],
        ('legacy', legacy, read(legacy / 'cases.json')['cases']),
        *[(f'reference-{i}', path, read(path / 'references.json')['references']) for i, path in enumerate(references, 1)],
        ('marrakech-pilot', pilot, read(pilot / 'acquisition.json')['photos']),
        ('marrakech-candidates', candidates, read(candidates / 'manifest.json')['photos']),
        ('marrakech-catalogue', MARRAKECH, [dict(site['image'], image=f"images/{site['site_id']}.jpg", site_id=site['site_id'])
                                         for site in read(APP / 'extensions/marrakech/corpus/sites.json')]),
    ]
    images = {}
    for group, folder, entries in banks:
        for entry in entries:
            path = folder / entry['image']
            digest = visual.sha(path)
            if digest != entry.get('sha256', digest):
                raise ValueError(f'Empreinte différente du manifeste pour {path}')
            site = entry.get('expected_site_id', entry.get('site_id')) or 'unknown'
            item = images.setdefault(digest, {'path': path.relative_to(ROOT).as_posix(), 'site_id': site, 'groups': []})
            if item['site_id'] != site:
                raise ValueError(f'Étiquettes contradictoires pour {path}')
            item['groups'].append({'group': group, 'id': entry.get('asset_id', entry.get('case_id', entry.get('id', path.stem))),
                                   'kind': entry.get('kind', entry.get('category', entry.get('split')))})
    return images


def descriptor_worker(output):
    model_dir = APP / 'models/dinov2-small-onnx'
    encoder = visual.Encoder(model_dir, visual.fetch_model(model_dir))
    policy = visual_guard.load_policy()
    if encoder.namespace != policy['descriptor_namespace']:
        raise ValueError('Le descripteur ne correspond pas à la politique en production.')
    sources, _ = visual.expanded_bank(APP / 'visual-references-v1', APP / 'visual-references-v2', APP / 'evaluation-v1')
    cache = APP / 'models/visual-descriptor-cache'
    bank = [{'site_id': row['site_id'], 'sha256': row['sha256'], 'vector': visual.cached_encode(encoder, path, cache)[0]}
            for row, path in sources]
    sites = {entry['site_id'] for entry in bank}
    result = {}
    for digest, entry in read(output / 'images.json').items():
        path = ROOT / entry['path']
        try:
            _, metadata = photo.load_image(path)
        except ValueError as error:
            result[digest] = {'input_error': str(error)}
            continue
        if metadata['sha256'] != digest:
            raise ValueError(f'Photo modifiée depuis l’inventaire : {path}')
        vector, _ = visual.cached_encode(encoder, path, cache)
        ranking = visual.rank_vector(vector, bank)[:3]
        features = abstention.features({'top3_candidates': ranking})
        record = {'version': visual_guard.VERSION, 'status': 'complete', 'identity_confirmed': False,
                  'image_sha256': digest, 'policy_sha256': visual_guard.POLICY_SHA256,
                  'descriptor_namespace': encoder.namespace, 'reference_manifests_sha256': policy['reference_manifests_sha256'],
                  'features': features, 'top3_candidates': ranking, **abstention.decide(features, policy['rule'])}
        result[digest] = visual_guard.validate_record(record, digest, sites)
    save(output / 'descriptor.json', result)


def questions(sites):
    for sid, site in sites.items():
        for key, question in QUESTIONS.items():
            expected = 'insufficient_sources' if key in {'price', 'hours'} else 'answered' if key == 'presentation' else None
            known = []
            if key == 'purpose' and sid in PURPOSE_EVIDENCE:
                expected = 'answered'
                known = [{'quote': PURPOSE_EVIDENCE[sid]}]
            yield {'id': f'{sid}-{key}', 'site_id': sid, 'question': question, 'expected': expected, 'known_evidence': known}
    evaluation = APP / 'evaluation-v1'
    assets = {entry['asset_id']: entry for entry in read(evaluation / 'assets.json')}
    for case in read(evaluation / 'manifest.json')['cases']:
        sid = assets[case['asset_id']]['expected_site_id']
        if sid in sites:
            yield {'id': 'paris-' + case['case_id'], 'site_id': sid, 'question': case['question'], 'expected': case.get('expected_answer_status'),
                   'known_evidence': case['known_evidence'], 'asset_id': case['asset_id']}
    for case in read(APP / 'retrieval-v2/cases.json')['cases']:
        yield {'id': 'retrieval-' + case['case_id'], 'site_id': case['site_id'], 'question': case['question'],
               'expected': case['expected_status'], 'expected_facets': case['facets']}
    for case in read(MARRAKECH / 'source-reviews/control-questions.json')['cases']:
        yield {'id': 'marrakech-' + case['case_id'], 'site_id': case['site_id'], 'question': case['question'], 'expected': case['expected_status'],
               'relevant_claim_ids': case['relevant_claim_ids']}


def plans(rows, corpora, sites):
    groups = collections.defaultdict(dict)
    for row in rows:
        sid, question = row['site_id'], row['question']
        if sid not in sites:
            continue
        corpus_key = 'paris' if sites[sid]['city'] == 'Paris' else 'integrated'
        name = sites[sid]['name']
        scoped = f'À propos du monument « {name} » : {question}'
        plan = facet_rag.plan_question(question, name)
        entry = {'plan': plan, 'name': name, 'scoped': scoped, 'corpus': corpus_key}
        row.update(entry)
        corpus = corpora[corpus_key]
        group = groups[corpus_key]
        for p in corpus.passages.values():
            if p['site_id'] == sid:
                group[('document', p['passage_id'])] = hybrid.document_input(p, corpus.sources[p['document_id']])
        for query in [scoped, *facet_rag.extra_queries(plan)]:
            group[('query', query_id(query))] = hybrid.query_input(query)
    return groups


def embeddings(groups, corpora, manager):
    path, metadata = runtime.download_embedding(APP / 'models')
    caches = {}
    encoder = None
    for key, items in groups.items():
        cache = hybrid.VectorCache(APP / 'vectors.sqlite3', photo.embedding_cache_key(metadata, corpora[key]))
        caches[key] = cache
        missing = [(role, item_id, text) for (role, item_id), text in items.items() if cache.get(role, item_id, text) is None]
        print(f'Embeddings {key} : {len(missing)} à calculer sur {len(items)}.', flush=True)
        if missing and encoder is None:
            try:
                url = manager.start('embedding', path)
            except runtime.ModelStartupError:
                url = manager.start('embedding', path, embedding_cpu=True)
            encoder = hybrid.Embeddings(url)
        for index, (role, item_id, text) in enumerate(missing, 1):
            cache.encode(encoder, role, item_id, text)
            if index % 100 == 0:
                print(f'Embeddings {key} : {index}/{len(missing)}.', flush=True)
    manager.stop()
    return caches


def documentary(rows, corpora, caches, manager, output):
    client = rag.LocalModel(manager.start('generation', generation_vision=False))
    path = output / 'documentary.json'
    results = read(path) if path.exists() else {}
    for index, row in enumerate(rows, 1):
        identifier, sid = row['id'], row['site_id']
        entry = {**{key: row[key] for key in ('site_id', 'question', 'expected')}, 'generation_format': grounded_rag.VERSION}
        if 'plan' not in row:
            from conversation import resolve
            _, resolved = resolve(row['question'], None, {s['site_id']: s for s in heritage_catalog.sites(APP)})
            entry['status'] = resolved['status'] if resolved else 'unexpected_context'
        else:
            try:
                key = row['corpus']
                evidence, _ = grounded_rag.retrieve(corpora[key], sid, row['name'], row['scoped'], row['plan'], caches[key])
                answer = grounded_rag.ask(row['scoped'], row['plan'], evidence, client)
                entry.update(status=answer.get('answer', {}).get('status', 'answer_rejected'),
                             answer=answer.get('answer'), exact_quotes=answer.get('exact_quotes_verified', False),
                             facets=answer.get('facet_statuses'), validation_error=answer.get('validation_error'),
                             claims=answer.get('review_claims'), model_called=answer.get('model_called'))
                if answer.get('out_of_scope_sentences_discarded'):
                    entry['out_of_scope_sentences_discarded'] = answer['out_of_scope_sentences_discarded']
                if row.get('known_evidence'):
                    entry['annotated_evidence_cited'] = any(
                        quote['quote'].casefold() in claim['text'].casefold()
                        for claim in entry['claims'] or [] for quote in row['known_evidence'])
                if row.get('expected_facets'):
                    observed = entry['facets'] or {}
                    entry['annotated_facets_matched'] = all(
                        observed.get(facet['facet_id']) == facet['expected_status'] and (
                            not facet['known_evidence'] or any(
                                claim['facet_id'] == facet['facet_id'] and quote['quote'].casefold() in claim['text'].casefold()
                                for claim in entry['claims'] or [] for quote in facet['known_evidence']))
                        for facet in row['expected_facets'])
                if row.get('relevant_claim_ids'):
                    entry['annotated_evidence_cited'] = any(
                        e['passage_id'].rsplit(':', 1)[-1] in row['relevant_claim_ids']
                        for e in evidence if e['citation_id'] in (entry['answer'] or {}).get('citations', []))
                entry['cited_sources'] = [e for e in evidence if e['citation_id'] in (entry['answer'] or {}).get('citations', [])]
            except Exception as error:
                entry.update(status='error', error=str(error))
        results[identifier] = entry
        save(path, results)
        print(f'Documentaire {index}/{len(rows)} : {identifier} → {entry["status"]}.', flush=True)
    manager.stop()


def vision(images, descriptors, sites, manager, output):
    results = {}
    jobs = [digest for digest, desc in descriptors.items() if desc.get('decision') == 'propose']
    client = rag.LocalModel(manager.start('generation', generation_vision=True)) if jobs else None
    completed = 0
    for digest, image in images.items():
        desc = descriptors[digest]
        item = {'site_id': image['site_id'], 'descriptor_site': desc.get('proposed_site_id')}
        if 'input_error' in desc:
            item.update(status='invalid_input', error=desc['input_error'])
        elif desc['decision'] != 'propose':
            item.update(status='abstain')
        else:
            folder = output / 'vision' / digest[:16]
            folder.mkdir(parents=True, exist_ok=True)
            try:
                data, metadata = photo.load_image(ROOT / image['path'])
                predicted = photo.identify(client, data, metadata, sites, folder)
                matched = predicted['status'] == 'identified' and predicted['site_id'] == item['descriptor_site']
                item.update(status='propose' if matched else 'abstain', qwen_site=predicted['site_id'],
                            qwen_status=predicted['status'], proposed_site=predicted['site_id'] if matched else None)
            except Exception as error:
                item.update(status='error', error=str(error))
            completed += 1
            print(f'Vision Qwen {completed}/{len(jobs)} : {image["path"]} → {item["status"]}.', flush=True)
        results[digest] = item
        save(output / 'visual.json', results)
    manager.stop()


def assemble(output):
    images = read(output / 'images.json')
    descriptors = read(output / 'descriptor.json')
    visual_results = read(output / 'visual.json')
    documents = read(output / 'documentary.json')
    sites = {site['site_id']: site for site in heritage_catalog.sites(APP)}
    paris = {site_id for site_id, site in sites.items() if site['city'] == 'Paris'}
    by_site = collections.defaultdict(dict)
    for case, result in documents.items():
        if result['site_id'] in sites:
            by_site[result['site_id']][case] = result
    by_asset = collections.defaultdict(dict)
    for case in read(APP / 'evaluation-v1/manifest.json')['cases']:
        by_asset[case['asset_id']][f'paris-{case["case_id"]}'] = {'question': case['question']}

    visual_counts = collections.defaultdict(collections.Counter)
    documentary_issues = []
    technical_issues = []
    for digest, result in visual_results.items():
        expected, proposed = images[digest]['site_id'], result.get('proposed_site')
        if result['status'] in {'invalid_input', 'error'}:
            outcome = result['status']
        elif proposed:
            outcome = 'correct_proposal' if expected == proposed else 'wrong_proposal'
        else:
            outcome = 'abstention_on_paris' if expected in paris else 'expected_abstention_outside_paris'
        visual_counts['all'][outcome] += 1
        for group in images[digest]['groups']:
            visual_counts[group['group']][outcome] += 1
    for case, result in documents.items():
        expected, actual = result['expected'], result['status']
        if actual in {'error', 'answer_rejected'} and expected != 'needs_clarification':
            technical_issues.append(case)
        if ((expected and expected != 'qualified' and expected != actual) or
                (expected == 'qualified' and actual not in {'answered', 'insufficient_sources'}) or
                (expected != 'insufficient_sources' and result.get('annotated_evidence_cited') is False) or
                result.get('annotated_facets_matched') is False):
            documentary_issues.append(case)

    class ReplayStages:
        def start(self, *args, **kwargs):
            return 'http://127.0.0.1:8080'

        def stop(self):
            pass

    replay = ReplayStages()
    phase = SimpleNamespace(phase=None)
    counts = collections.Counter()
    issues = []
    case_site = None
    site_case = None
    result_row = None

    def replay_identity(*args):
        if result_row['status'] == 'error':
            raise ValueError(result_row['error'])
        return {'site_id': result_row.get('qwen_site') or 'unknown', 'status': result_row.get('qwen_status', 'uncertain'),
                'observations': [], 'hypothesis': 'Décision Qwen enregistrée pendant cet audit.'}

    def replay_retrieve(corpus, site_id, name, scoped, plan, cache):
        if site_id != case_site or plan['question'] != site_case['question']:
            raise AssertionError('Le site ou la question change après identification.')
        return site_case.get('cited_sources', []), {}

    def replay_document(*args, **kwargs):
        return {'answer': site_case.get('answer'), 'model_called': site_case.get('model_called', False),
                'reference_checks_passed': site_case.get('exact_quotes', False), 'exact_quotes_verified': site_case.get('exact_quotes', False),
                'facet_statuses': site_case.get('facets') or {},
                'all_facets_answered': bool(site_case.get('facets')) and all(x == 'answered' for x in site_case['facets'].values())}

    columns = ['photo', 'photo_site', 'mode', 'selected_site', 'question_id', 'question', 'identification', 'documentary_status', 'check']
    with (output / 'combinations.csv').open('w', encoding='utf-8-sig', newline='') as stream, \
            mock.patch.object(photo, 'identify', new=replay_identity), \
            mock.patch.object(photo, 'prepare_vectors', new=lambda *args, **kwargs: None), \
            mock.patch.object(photo, 'save', new=lambda *args: None), \
            mock.patch.object(grounded_rag, 'retrieve', new=replay_retrieve), \
            mock.patch.object(photo, 'documentary_answer', new=replay_document):
        writer = csv.writer(stream, delimiter=';')
        writer.writerow(columns)
        for digest, image in images.items():
            result_row = visual_results[digest]
            descriptor = descriptors[digest]
            input_valid = result_row['status'] != 'invalid_input'
            if input_valid:
                data, metadata = photo.load_image(ROOT / image['path'])
            else:
                data, metadata = None, None
            automatic_site = result_row.get('proposed_site')
            auto_cases = {key: {'question': text} for key, text in QUESTIONS.items()}
            for entry in image['groups']:
                if entry['group'] == 'evaluation':
                    auto_cases.update(by_asset[entry['id']])
            if automatic_site:
                auto_cases = {(f'{automatic_site}-{case}' if case in QUESTIONS else case): doc for case, doc in auto_cases.items()}
            for mode, chosen, cases in [('auto', None, auto_cases), *[('manual', sid, docs) for sid, docs in by_site.items()]]:
                for case, doc in cases.items():
                    case_site = chosen or automatic_site
                    site_case = by_site.get(case_site, {}).get(case, doc)
                    identification, status, check = '', '', 'ok'
                    if not input_valid:
                        check = 'rejected_input'
                    elif result_row['status'] == 'error' and mode == 'auto':
                        check = 'visual_error'
                    elif case_site and 'status' not in site_case:
                        check = 'missing_documentary_replay'
                    else:
                        try:
                            result = photo.pipeline(None, sites, data, metadata, doc['question'], replay, output, phase,
                                                    confirmed_site=chosen, visual_gate=lambda *_: descriptor)
                            identification = result['identification']['site_id']
                            status = result.get('answer_status') or result['status']
                            if identification != (case_site or 'unknown') or result['identity_verified']:
                                raise AssertionError('Identité incohérente avec les décisions contrôlées.')
                            if case_site and (result['answer'] != site_case.get('answer') or
                                              status != ('answer_rejected' if site_case['status'] == 'error' else site_case['status'])):
                                raise AssertionError('La réponse rejouée ne correspond pas au contrôle documentaire.')
                            if not case_site and (result['status'] != 'needs_clarification' or result.get('answer')):
                                raise AssertionError('Une abstention laisse passer une réponse documentaire.')
                            if chosen and result['identity_origin'] != 'user_provided':
                                raise AssertionError('La provenance manuelle a été perdue.')
                        except (AssertionError, KeyError, TypeError, ValueError) as error:
                            check = 'combination_error'
                            issues.append({'picture': image['path'], 'mode': mode, 'case': case, 'error': str(error)})
                    counts[f'{mode}:{check}'] += 1
                    writer.writerow([image['path'], image['site_id'], mode, chosen or '', case, doc['question'], identification, status, check])
    report = {'photos': len(images), 'visual': visual_counts, 'documentary': {
        'cases': len(documents), 'statuses': dict(collections.Counter(d['status'] for d in documents.values())),
        'technical_issues': technical_issues, 'annotated_or_expected_mismatches': documentary_issues},
        'combinations_total': sum(counts.values()), 'combinations': dict(counts), 'combination_errors': issues}
    save(output / 'summary.json', report)
    print(json.dumps({**report, 'visual': report['visual']['all']}, ensure_ascii=False, indent=2), flush=True)


def main(output, documentary_filter=None):
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    if documentary_filter is None:
        images = inventory()
        save(output / 'images.json', images)
        print(f'{len(images)} photos distinctes recensées.', flush=True)
        visual_python = APP / '.visual-venv' / ('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python')
        subprocess.run([str(visual_python), str(pathlib.Path(__file__).resolve()), str(output), '--descriptor-worker'], check=True)
        descriptors = read(output / 'descriptor.json')
        print(f'Descripteurs calculés. {sum(r.get("decision") == "propose" for r in descriptors.values())} photos admises à la vérification Qwen.', flush=True)
    sites = {s['site_id']: s for s in heritage_catalog.sites(APP)}
    corpora = {'paris': hybrid.Corpus(APP), 'integrated': heritage_catalog.corpus(APP)}
    rows = list(questions(sites))
    if documentary_filter == ['affected']:
        previous = read(output / 'documentary.json')
        prior = output / 'documentary-before-fixes.json'
        if not prior.exists():
            save(prior, previous)
        rows = [row for row in rows if (
            row['id'] not in previous or previous[row['id']]['status'] in {'error', 'answer_rejected'} or
            (row['site_id'] in sites and any(
                facet['kind'] in {'purpose', 'designer'} or (facet['kind'] == 'date' and 'inaugur' in facet_rag.normalized(facet['question']))
                for facet in facet_rag.plan_question(row['question'], sites[row['site_id']]['name'])['facets'])))]
    elif documentary_filter is not None:
        import fnmatch
        rows = [row for row in rows if any(fnmatch.fnmatchcase(row['id'], pattern) for pattern in documentary_filter)]
        if not rows:
            raise ValueError('Aucune question ne correspond au filtre demandé.')
    groups = plans(rows, corpora, sites)
    models = ROOT / 'models/qwen3.5-4b'
    manager = runtime.Models(models / 'Qwen3.5-4B-Q4_K_M.gguf', models / 'mmproj-F16.gguf', output, False)
    try:
        manager.prepare_ports()
        caches = embeddings(groups, corpora, manager)
        documentary(rows, corpora, caches, manager, output)
        if documentary_filter is None:
            vision(images, descriptors, sites, manager, output)
    finally:
        manager.stop()
        report_name = ('execution.json' if documentary_filter is None else
                       'documentary-recheck.json' if documentary_filter == ['affected'] else 'documentary-targeted.json')
        save(output / report_name, {'seconds': round(time.perf_counter() - started, 2), 'model_events': manager.events,
                                    'sites': len(sites), 'documentary_planned': len(rows),
                                    'photos_planned': len(images) if documentary_filter is None else 0,
                                    'grounding_version': grounded_rag.VERSION, 'visual_policy': visual_guard.POLICY_SHA256})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=pathlib.Path)
    parser.add_argument('--descriptor-worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--assemble', action='store_true', help='Replay all combinations after independent visual and documentary inference.')
    parser.add_argument('--documentary', nargs='+', metavar='CASE', help='Recheck documentary cases matching these case IDs or patterns.')
    args = parser.parse_args()
    target = args.output.resolve()
    if args.descriptor_worker:
        descriptor_worker(target)
    elif args.assemble:
        assemble(target)
    else:
        main(target, args.documentary)
