import copy
import json
import pathlib
import tempfile
import unittest
from unittest import mock

import conversation
import facet_rag
import grounded_rag
import heritage_catalog
import mcp_server
import trip_approval
import trip_tools
import visual_guard
import agent_local


class MultiCityTests(unittest.TestCase):
    def test_clear_history_question_reads_sources_after_model_clarification(self):
        sites={s['site_id']:s for s in trip_tools.catalog()}
        client=mock.Mock()
        client.request.side_effect=[{'data':[{'id':'fixture'}]}, {'choices':[{'finish_reason':'stop','message':{'content':json.dumps({
            'action':'clarify','site_id':'Q2465115','duration_minutes':240,'max_stops':4,'visit_minutes':30})}}]}]
        with mock.patch.object(agent_local.mcp_client,'call_tool',return_value={'evidence':[]}) as tool:
            result=agent_local.run_agent('Quel architecte a conçu les agrandissements ?', 'Q2465115',sites,client)
            tool.assert_called_once_with('heritage_evidence',{'site_id':'Q2465115','question':'Quel architecte a conçu les agrandissements ?'})
            self.assertIn('routing_override',result)
            self.assertEqual(result['agent_action']['action'],'answer_heritage')
    def test_aliases_and_catalogue_keep_visual_policy_frozen(self):
        sites = {s['site_id']: s for s in trip_tools.catalog()}
        self.assertEqual(len(sites), 13)
        for question, expected in [('Qui a construit la Bahia ?', 'Q2465115'),
                                   ('Histoire de la Koutoubia', 'Q1137533'),
                                   ('À quoi servait la médersa Ben Youssef ?', 'Q1560540')]:
            site, error = conversation.resolve(question, None, sites)
            self.assertIsNone(error); self.assertEqual(site, expected)
        self.assertEqual(visual_guard.load_policy()['version'], visual_guard.VERSION)

    def test_walk_filters_default_city_and_rejects_explicit_cross_city(self):
        for anchor, city in [('Q243', 'Paris'), ('Q2465115', 'Marrakech')]:
            trip = trip_tools.plan(anchor, duration_minutes=240)
            self.assertEqual(trip['city'], city)
            catalog = {s['site_id']:s for s in trip_tools.catalog()}
            self.assertTrue(all(catalog[s['site_id']]['city'] == city for s in trip['stops']))
            self.assertLess(trip['walking_km_estimate'], 20)
        with self.assertRaises(ValueError): trip_tools.plan('Q243', site_ids=['Q243','Q2465115'])

    def test_reviewed_paragraph_keeps_qualification_and_real_references(self):
        corpus = heritage_catalog.corpus()
        p = next(p for p in corpus.passages.values() if p.get('claim_id') == 'B05')
        evidence = corpus.context([p['passage_id']])
        units = grounded_rag.sentence_units(evidence)
        self.assertEqual(len(units), 1)
        self.assertIn('reste non établie', units[0]['text'])
        self.assertEqual(units[0]['text'], p['text'])
        self.assertFalse(evidence[0]['source']['url'])
        self.assertTrue(all(ref['url'].startswith('https://') for ref in evidence[0]['review_sources']))
        self.assertEqual(facet_rag.facet_kind('Combien de chambres ?'), 'generic')

    def test_mcp_evidence_is_restricted_to_the_requested_marrakech_site(self):
        service = mcp_server.ToolService()
        result = service.call('heritage_evidence', {'site_id':'Q1560540','question':'Pourquoi a-t-elle été construite ?'})
        self.assertTrue(result['evidence'])
        self.assertTrue(all(e['site_id']=='Q1560540' for e in result['evidence']))
        self.assertEqual(result['evidence'][0]['reviewed_facet'], 'purpose')

    def test_mcp_approval_binds_exact_content_session_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = pathlib.Path(directory)
            trip = trip_tools.plan('Q2465115', 120, 2)
            token = trip_approval.issue(trip, 'test-user', 'request-1', folder/'approval')
            service = mcp_server.ToolService(directory)
            args = {'trip':trip,'confirmed':True,'approval_token':token,'requester_id':'test-user'}
            first = service.call('save_trip', args); second = service.call('save_trip', args)
            self.assertEqual(first, second)
            self.assertEqual(len(list(folder.glob('*.json'))), 1)
            altered = copy.deepcopy(args); altered['trip']['title'] = 'Changed after approval'
            with self.assertRaises(ValueError): service.call('save_trip', altered)
            with self.assertRaises(ValueError): service.call('save_trip', {**args,'requester_id':'someone-else'})
            with self.assertRaises(ValueError): service.call('save_trip', {'trip':trip,'confirmed':True})
            self.assertEqual(len(list(folder.glob('*.json'))), 1)

    def test_expired_or_forged_approvals_do_not_authorize_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            token = trip_approval.issue({'stops':[]}, 'user', 'req', directory, now=0)
            with self.assertRaises(ValueError): trip_approval.verify(token, {'stops':[]}, 'user', directory, now=601)
            with self.assertRaises(ValueError): trip_approval.verify(token+'forged', {'stops':[]}, 'user', directory, now=1)


if __name__ == '__main__': unittest.main()
