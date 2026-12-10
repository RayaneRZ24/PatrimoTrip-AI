import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from urllib.error import HTTPError

import collect_visual_candidates as collect


class RateLimitTests(unittest.TestCase):
    def test_rate_limit_stops_all_remaining_image_requests(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);pilot=root/'pilot';(pilot/'sources').mkdir(parents=True)
            sites=[{'site_id':s,'image':{'author_html':'seed author','sha1':'seed'}} for s in ['Q1','Q2','Q3']]
            (pilot/'sites.json').write_text(json.dumps(sites),encoding='utf-8')
            entities={s['site_id']:{'claims':{'P373':[{'mainsnak':{'datavalue':{'value':'Test category'}}}]}} for s in sites}
            (pilot/'sources/wikidata.json').write_text(json.dumps({'entities':entities}),encoding='utf-8')
            pages={str(i):{'title':'File:test'+str(i)+'.jpg','imageinfo':[{
                'url':'https://example.invalid/test.jpg?source=metadata','descriptionurl':'https://example.invalid/File:test.jpg',
                'width':1000,'height':1000,'size':1000,'sha1':'0'*40,
                'extmetadata':{'LicenseShortName':{'value':'CC BY-SA 4.0'},'Artist':{'value':'different author'}}}]} for i in range(20)}
            fetch=mock.Mock(side_effect=[io.BytesIO(json.dumps({'query':{'pages':pages}}).encode()),
                HTTPError('https://example.invalid/test.jpg',429,'Rate limited',{'Retry-After':'60'},None)])
            with mock.patch.object(collect,'PILOT',pilot),mock.patch.object(collect,'OUT',root/'out'),mock.patch.object(collect,'fetch',fetch):
                collect.collect()
            result=json.loads((root/'out/manifest.json').read_text(encoding='utf-8'))
            self.assertTrue(result['rate_limited']);self.assertEqual(fetch.call_count,2)
            self.assertEqual(result['photos'],[])


if __name__=='__main__':unittest.main()
