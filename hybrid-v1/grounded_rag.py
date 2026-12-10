"""Extractive, span-verified answers: model selects source sentences, never rewrites facts."""
import json
import re
import time

import facet_rag
import hybrid
import rag_local as rag
import prompt_versions
from run_local import query_id

VERSION = 'verified_source_spans_v7_reviewed_coexistence'
DESIGN_SECTIONS = re.compile(r'^(?:histoire|historique|presentation generale|conception|construction)')
COEXISTENCE = re.compile(r'\bcoexist\w*|\b(?:demoli\w*|detruit\w*)\b.{0,40}\b(?:avant|apres|immediatement)\b')


class IneligibleCitation(ValueError):
    pass


def retrieve(corpus, site_id, site_name, question, plan, cache):
    if plan['compound']:
        evidence, trace = facet_rag.retrieve(corpus, site_id, site_name, plan, cache)
        ranking = trace['merged_ranking']
    else:
        vector = cache.get('query', query_id(question), hybrid.query_input(question))
        if vector is None: raise ValueError('Encodage de question absent.')
        allowed = {pid for pid, p in corpus.passages.items() if p['site_id'] == site_id}
        dense = [pid for pid, _ in cache.rank(vector, allowed)]
        ranking = hybrid.reciprocal_rank_fusion([corpus.bm25(question, site_id=site_id), dense])
        trace = {'hybrid_rrf': ranking[:20]}
    anchors = []
    if any(f['kind'] in ['generic', 'designer', 'purpose'] for f in plan['facets']):
        anchors = [pid for pid, p in corpus.passages.items() if p['site_id'] == site_id and
                   p['start'] == 0 and p['source_type'] == 'wikipedia' and p['section_path'] == ['Introduction']][:1]
    evidence_ranking = prioritize(corpus, site_id, plan, list(dict.fromkeys(anchors+ranking)))
    selected = corpus.context(evidence_ranking, max_per_document=3, balanced_sentences=True)
    if any(p['site_id'] != site_id for p in selected): raise ValueError('Source rattachée à un autre site.')
    return selected, {**trace, 'grounding_version': VERSION, 'entity_introduction_anchor': anchors}


def sentence_units(evidence):
    units = []
    for e in evidence:
        text = e['text']; start = 0
        if e.get('source_type') == 'reviewed_editorial':
            # A reviewed paragraph is atomic: its qualifications must travel with the claim.
            units.append({'unit_id': e['citation_id']+'.1', 'citation_id': e['citation_id'],
                          'text': text, 'start': 0, 'end': len(text), 'title': e['source']['title'],
                          'section': e['section_path'], 'source_type': 'reviewed_editorial',
                          'site_id': e.get('site_id'), 'reviewed_facet': e.get('reviewed_facet'),
                          'answerability': e.get('answerability', 'documented')})
            continue
        boundaries = [m.end() for m in re.finditer(r'\n|[.!?…](?:[»”"\)\]]+)?(?=\s|$)', text)]
        if not boundaries or boundaries[-1] < len(text): boundaries.append(len(text))
        for end in boundaries:
            while start < end and text[start].isspace(): start += 1
            fragment = text[start:end]
            if len(fragment) >= 25:
                units.append({'unit_id': e['citation_id']+'.'+str(sum(u['citation_id'] == e['citation_id'] for u in units)+1),
                              'citation_id': e['citation_id'], 'text': fragment, 'start': start, 'end': end,
                              'title': e['source']['title'], 'section': e['section_path'], 'source_type': e.get('source_type'), 'site_id': e.get('site_id')})
            start = end
    return units


def new_building_competition(section):
    return any(re.search(r'\bconcours pour un(?:e)? nouv(?:el|eau|elle)\b', facet_rag.normalized(title))
               for title in section)


def competition_purpose(text):
    return re.search(r'^(?:la construction|l edification) d (?:un|une) .+\bpour (?:la construction|remplacer|abriter|accueillir)\b', text)


def replacement_purpose(text):
    return re.search(r'\bla construction d (?:un|une) (?:sanctuaire|edifice|batiment|salle|eglise|cathedrale)\b'
                     r'.{0,120}\bplus vast\w*.{0,60}\ba la place de\b', text)


def design_statement(text):
    direct = re.search(r'\b(?:concu(?:e|es|s)? par|conception de l architecte|pour la conception du monument .*architecte|'
                       r'architecte.{0,80}\b(?:gagne|remporte) le concours de la construction)\b', text)
    return bool(direct or ('sous la direction de' in text and re.search(r'\b(?:construit\w*|construction|edifi\w*)\b', text)))


def prioritize(corpus, site_id, plan, ranking):
    """Reserve context slots for explicit evidence matching the question's facets."""
    anchors = []
    question = facet_rag.normalized(plan.get('question', ''))
    requested = set()
    for facet in plan['facets']:
        requested.update({'designer': ['architect', 'period_patron'], 'purpose': ['purpose'],
                          'date': ['period', 'period_patron', 'completion']}.get(facet['kind'], []))
    if re.search(r'origine|porte son nom|fondateur|a t il construit', question): requested.update(['origin', 'period_patron'])
    if re.search(r'chambre|capacite|combien d.etudiant', question): requested.add('capacity')
    if re.search(r'coexist|demoli|detruit', question): requested.add('coexistence')
    if re.search(r'difference entre|roles? respectifs?', question): requested.update(['architect', 'patron', 'period'])
    review_candidates = list(dict.fromkeys(list(ranking) + [pid for pid, p in corpus.passages.items()
                        if p['site_id'] == site_id and p.get('source_type') == 'reviewed_editorial']))
    for pid in review_candidates:
        p = corpus.passages[pid]
        if p['site_id'] == site_id and p.get('source_type') == 'reviewed_editorial' and p.get('reviewed_facet') in requested:
            anchors.append(pid)
    if any(f['kind'] == 'designer' for f in plan['facets']):
        anchors = [pid for pid, p in corpus.passages.items() if p['site_id'] == site_id and
                   p['source_type'] == 'merimee' and 'Auteur_de_l_edifice:' in p['text']]
        for pid, p in corpus.passages.items():
            if (p['site_id'] == site_id and p['source_type'] == 'wikipedia' and
                    re.search(r'\b(?:concu(?:e|es|s)? par|pour la conception du monument|concours de la construction)\b', facet_rag.normalized(p['text'])) and
                    any(DESIGN_SECTIONS.match(facet_rag.normalized(s)) for s in p['section_path'])):
                if any(design_statement(facet_rag.normalized(u['text'])) for u in sentence_units(corpus.context([pid]))):
                    anchors.append(pid)
                    break
    if 'purpose' in requested:
        purpose_terms = r'\b(?:command\w*|constr\w*|edifi\w*)\b.{0,120}\bpour (?:celebrer|commemorer|accueillir|abriter|honorer)\b'
        for pid, p in corpus.passages.items():
            if p['site_id'] != site_id:
                continue
            explicit_notice = p['source_type'] == 'datatourisme' and re.search(purpose_terms, facet_rag.normalized(p['text']))
            if explicit_notice:
                anchors.append(pid)
            elif p['source_type'] == 'wikipedia' and (
                    new_building_competition(p['section_path']) or replacement_purpose(facet_rag.normalized(p['text']))):
                units = sentence_units(corpus.context([pid]))
                if any(competition_purpose(facet_rag.normalized(u['text'])) or replacement_purpose(facet_rag.normalized(u['text'])) for u in units):
                    anchors.append(pid)
    return list(dict.fromkeys(anchors+ranking))


def eligible(facet, units):
    # Conservative scope checks, not a general semantic entailment guarantee.
    # Do not lift an anaphoric sentence about a sub-project out of its paragraph.
    def independent(u):
        text = facet_rag.normalized(u['text'])
        return not re.match(r"(?:le projet|ce projet|cette limite|la technique|il |elle |celui |celle |ce dernier|cette derniere)", text)
    candidates = [u for u in units if independent(u)]
    kind = facet.get('kind', facet_rag.facet_kind(facet['question']))
    question = facet_rag.normalized(facet['question'])
    original_design = bool(re.search(r'architect|concu|conception|dessin', question))
    if kind == 'date' and 'inaugur' in question:
        candidates = [u for u in candidates if re.search(r'\binaugur\w*\b', facet_rag.normalized(u['text']))]
    reviewed = [u for u in candidates if u.get('source_type') == 'reviewed_editorial']
    if reviewed:
        matching = {'designer': {'architect'} if original_design else {'architect', 'period_patron', 'origin', 'patron'},
                    'purpose': {'purpose'}, 'event': {'purpose', 'period', 'period_patron'},
                    'date': {'period', 'period_patron', 'completion', 'patron'}}
        if kind in ('price', 'hours'): return []
        if kind == 'generic' and COEXISTENCE.search(question):
            coexistence = [u for u in reviewed if u.get('reviewed_facet') == 'coexistence']
            if coexistence: return coexistence
        if kind in matching:
            return [u for u in reviewed if u.get('reviewed_facet') in matching[kind]]
        return reviewed
    if kind == 'designer':
        restoring = bool(re.search(r'restaur|reconstr|fleche', question))
        direct = []
        for u in candidates:
            t = facet_rag.normalized(u['text'])
            role_field = u.get('source_type') == 'merimee' and t.startswith('auteur de l edifice')
            if role_field:
                # These records sometimes list only nineteenth-century restorers.
                # A bare author field can mix construction and restoration campaigns.
                # Without an explicit role in prose it cannot prove original design.
                if restoring and 'restaur' in t and 'architecte' in t: direct.append(u)
                continue
            if restoring:
                if re.search(r'restaur|reconstr', t) and re.search(r'architecte|direction|confie', t): direct.append(u)
            elif original_design:
                sections = [facet_rag.normalized(s) for s in u['section']]
                historical = u['section'] == ['Introduction'] or u.get('source_type') == 'datatourisme' or any(
                    DESIGN_SECTIONS.match(s) for s in sections)
                if (historical and design_statement(t) and not any(re.search(r'restaur|modernis', s) for s in sections) and
                        not re.search(r'restaur|sculptur|statue|decore|decoration|acheve|menee a bien', t)):
                    direct.append(u)
            elif (u['section'] == ['Introduction'] or u.get('source_type') == 'datatourisme' or
                  any(re.search(r'construction|conception', facet_rag.normalized(s)) for s in u['section'])):
                if re.search(r'restaur|commandit|eveque|sculptur|statue|decoration|concours', t): continue
                if re.search(r'architecte|concu par|concue par|sous la direction de|signe |construit.{0,40} par ', t): direct.append(u)
        # Prefer a sentence about the original building over a multi-role notice.
        prose = [u for u in direct if not facet_rag.normalized(u['text']).startswith('auteur de l edifice')]
        return prose or direct
    if kind in ['purpose', 'event', 'commemoration']:
        matches = []
        keywords = r'pour |destin|dedie|fonction|usage|exposition|celebr|commemor'
        if kind == 'purpose':
            keywords += r'|lieu de culte|d abord forteresse|a la vocation|volonte de construire|afin d (?:abriter|accueillir)\b'
        for u in candidates:
            text = facet_rag.normalized(u['text'])
            historical_section = any(re.search(r'origine|construction|destination|fonction', facet_rag.normalized(s)) for s in u['section'])
            if kind == 'purpose':
                if u.get('source_type') == 'wikipedia' and (
                        (new_building_competition(u['section']) and competition_purpose(text)) or replacement_purpose(text)):
                    matches.append(u)
                    continue
                # End dates, causal connectors and demolition motives do not state the purpose of the building.
                text = re.sub(r'\bpour (?:se terminer|s achever|ces raisons|cette raison)\b', '', text)
                if re.search(r'\b(?:demol\w*|detru\w*|ras\w*)\b.{0,100}\bpour faire place\b', text):
                    continue
            if (u['section'] == ['Introduction'] or u.get('source_type') == 'datatourisme' or historical_section) and re.search(keywords, text):
                matches.append(u)
        return matches
    if re.search(r'présente|présentation|décris|décrire|résume', facet['question'], re.I):
        return [u for u in candidates if u['section'] == ['Introduction'] or u.get('source_type') == 'datatourisme']
    return candidates


def render(draft, plan, evidence, units):
    if not isinstance(draft, dict) or set(draft) != {'answers'} or not isinstance(draft['answers'], list):
        raise ValueError('Sélection de preuves invalide.')
    allowed = {u['unit_id']: u for u in units}; refs = {e['citation_id']: e for e in evidence}
    expected = {f['facet_id'] for f in plan['facets']}; parts = {}; claims = []; citations = []; paragraphs = []
    max_units = 3 if any(u.get('source_type') == 'reviewed_editorial' for u in units) else 1
    for part in draft['answers']:
        if not isinstance(part, dict) or set(part) != {'facet_id', 'status', 'sentence_ids'}:
            raise ValueError('Une sous-réponse contient du texte factuel libre ou des champs invalides.')
        key = part['facet_id']; status = part['status']; ids = part['sentence_ids']
        if (key not in expected or key in parts or status not in ['answered', 'insufficient_sources', 'needs_clarification'] or
                not isinstance(ids, list) or len(ids) > max_units or any(not isinstance(i, str) or i not in allowed for i in ids) or
                len(set(ids)) != len(ids) or (status == 'answered') != bool(ids)):
            raise ValueError('Sélection absente, dupliquée ou inconnue.')
        parts[key] = dict(part)
    if set(parts) != expected: raise ValueError('Sous-question manquante.')
    for facet in plan['facets']:
        part = parts[facet['facet_id']]
        allowed_for_facet = {u['unit_id'] for u in eligible(facet, units)}
        if any(i not in allowed_for_facet for i in part['sentence_ids']):
            raise IneligibleCitation('Cet extrait ne répond pas à l’aspect demandé ou concerne un autre rôle ou projet.')
        if part['status'] != 'answered':
            missing = ('Les extraits disponibles ne permettent pas de répondre à cette partie de la question.'
                       if plan['compound'] else 'Les extraits disponibles ne permettent pas de répondre à la question.')
            if facet['kind'] == 'designer':
                missing = 'Les extraits disponibles ne permettent pas d’identifier avec certitude l’architecte demandé. Un commanditaire ou un restaurateur ne doit pas être présenté comme l’architecte d’origine.'
            paragraphs.append(missing)
        for unit_id in part['sentence_ids']:
            u = allowed[unit_id]; e = refs[u['citation_id']]
            if e['text'][u['start']:u['end']] != u['text']:
                raise ValueError('Citation modifiée par rapport au passage source.')
            paragraphs.append('« '+u['text']+' » ['+u['citation_id']+']')
            if u['citation_id'] not in citations: citations.append(u['citation_id'])
            claims.append({'text': u['text'], 'citations': [u['citation_id']], 'facet_id': facet['facet_id'],
                           'quote_verified': True, 'source_span': {'start': u['start'], 'end': u['end']}})
            if u.get('answerability') == 'unestablished':
                part['status'] = 'insufficient_sources'
    status = 'answered' if citations and any(p['status'] == 'answered' for p in parts.values()) else 'needs_clarification' if any(p['status'] == 'needs_clarification' for p in parts.values()) else 'insufficient_sources'
    answer = rag.validate_answer({'status': status, 'answer': '\n'.join(dict.fromkeys(paragraphs)), 'citations': citations}, evidence)
    return answer, {k: p['status'] for k, p in parts.items()}, claims


def ask(question, plan, evidence, client=None, *, client_factory=None):
    started = time.perf_counter(); units = sentence_units(evidence)
    selection_prompt, prompt_hash = prompt_versions.source_selection()
    result = {'question': question, 'evidence': evidence, 'plan': plan, 'generation_format': VERSION,
              'prompt_version': 'source_selection_v3', 'prompt_sha256': prompt_hash,
              'semantic_support_review': 'Exact quoted spans verified; relevance and source correctness still require review.'}
    forced = [f for f in plan['facets'] if f['kind'] in ['price', 'hours'] and re.search(r"aujourd|actuel|maintenant|ce jour", f['question'], re.I)]
    pending = []
    selected = {'answers': []}
    for facet in plan['facets']:
        candidates = [] if facet in forced else eligible(facet, units)
        reviewed = (len(candidates) == 1 and candidates[0].get('reviewed_facet') == 'coexistence'
                    and COEXISTENCE.search(facet_rag.normalized(facet['question'])))
        if candidates and not reviewed:
            pending.append(facet)
            continue
        selected['answers'].append({'facet_id': facet['facet_id'],
                                    'status': 'answered' if reviewed else 'insufficient_sources',
                                    'sentence_ids': [candidates[0]['unit_id']] if reviewed else []})
    result['model_called'] = bool(pending)
    try:
        if pending:
            scoped_ids = {u['unit_id'] for f in pending for u in eligible(f, units)}
            ids = [u['unit_id'] for u in units if u['unit_id'] in scoped_ids]
            part = {'type': 'object', 'properties': {'facet_id': {'type': 'string', 'enum': [f['facet_id'] for f in pending]},
                    'status': {'type': 'string', 'enum': ['answered', 'insufficient_sources', 'needs_clarification']},
                    'sentence_ids': {'type': 'array', 'items': {'type': 'string', 'enum': ids},
                                     'maxItems': 3 if any(u.get('source_type') == 'reviewed_editorial' for u in units) else 1}},
                    'required': ['facet_id', 'status', 'sentence_ids'], 'additionalProperties': False}
            schema = {'type': 'object', 'properties': {'answers': {'type': 'array', 'items': part, 'minItems': len(pending), 'maxItems': len(pending)}},
                      'required': ['answers'], 'additionalProperties': False}
            sources = [{'citation_id': e['citation_id'], 'title': e['source']['title'], 'section': e['section_path'],
                        'sentences': [{'unit_id': u['unit_id'], 'text': u['text']} for u in units if u['citation_id'] == e['citation_id'] and u['unit_id'] in scoped_ids]}
                       for e in evidence if any(u['citation_id'] == e['citation_id'] and u['unit_id'] in scoped_ids for u in units)]
            if client is None:
                client = client_factory()
            model = client.request('/v1/models')['data'][0]['id']
            reply = client.request('/v1/chat/completions', {'model': model, 'messages': [
                {'role': 'system', 'content': selection_prompt},
                {'role': 'user', 'content': json.dumps({'question': question, 'aspects': [{'facet_id': f['facet_id'], 'question': f['question'], 'allowed_sentence_ids': [u['unit_id'] for u in eligible(f, units)]} for f in pending], 'sources': sources}, ensure_ascii=False)}],
                'temperature': 0, 'seed': 42, 'max_tokens': 384, 'stream': False, 'cache_prompt': False,
                'chat_template_kwargs': {'enable_thinking': False},
                'response_format': {'type': 'json_schema', 'json_schema': {'name': 'source_sentence_selection', 'strict': True, 'schema': schema}}})
            choice = reply['choices'][0]; result.update(raw_response=choice['message']['content'], usage=reply.get('usage'), timings=reply.get('timings'))
            if choice.get('finish_reason') == 'length': raise ValueError('Sélection de citations tronquée.')
            value = json.loads(result['raw_response'])
            # Validate the response shape before joining deterministic missing-current entries.
            if not isinstance(value, dict) or set(value) != {'answers'} or not isinstance(value['answers'], list): raise ValueError('Sélection invalide.')
            selected['answers'].extend(value['answers'])
        try:
            answer, statuses, claims = render(selected, plan, evidence, units)
        except IneligibleCitation:
            # Preserve valid facets only after the response has passed structural validation.
            allowed = {f['facet_id']: {u['unit_id'] for u in eligible(f, units)} for f in plan['facets']}
            ignored = {}
            for part in selected['answers']:
                key = part['facet_id']
                rejected = [i for i in part['sentence_ids'] if i not in allowed[key]]
                if rejected:
                    ignored[key] = rejected
                    part['sentence_ids'] = [i for i in part['sentence_ids'] if i in allowed[key]]
                    if not part['sentence_ids']: part['status'] = 'insufficient_sources'
            result['out_of_scope_sentences_discarded'] = ignored
            answer, statuses, claims = render(selected, plan, evidence, units)
        result.update(answer=answer, facet_statuses=statuses, review_claims=claims, reference_checks_passed=True,
                      all_facets_answered=all(s == 'answered' for s in statuses.values()), exact_quotes_verified=True)
    except (ValueError, KeyError, TypeError) as error:
        result.update(reference_checks_passed=False, validation_error=str(error), exact_quotes_verified=False)
    result['total_seconds'] = time.perf_counter()-started
    return result
