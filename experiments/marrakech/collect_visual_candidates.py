"""Collect licensed Commons view candidates; keep identity review and calibration pending."""
import hashlib
import html
import json
import re
import time
import urllib.parse
import urllib.request
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT/'morocco-marrakech-v1'
OUT = PILOT/'visual-candidates-v1'
API = 'https://commons.wikimedia.org/w/api.php'


def fetch(url):
    return urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'PatrimoTripAI-university-corpus/1.0 (local research prototype)'}),timeout=45)


def author_key(value):
    return re.sub(r'\s+',' ',html.unescape(re.sub('<[^>]+>','',value))).strip().casefold()


def collect():
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=OUT/'manifest.json'
    if manifest.exists():
        previous=json.loads(manifest.read_text(encoding='utf-8'))
        if previous['photos']:raise ValueError('Existing acquisition preserved; do not overwrite its selection.')
        archived=OUT/'manifest-empty-attempt.json'
        if archived.exists():raise ValueError('Previous empty attempt already archived')
        manifest.rename(archived)
    entities=json.loads((PILOT/'sources/wikidata.json').read_text(encoding='utf-8'))['entities']
    sites=json.loads((PILOT/'sites.json').read_text(encoding='utf-8'))
    rows=[];failures=[];rate_limited=False
    for site in sites:
        sid=site['site_id'];category=entities[sid]['claims']['P373'][0]['mainsnak']['datavalue']['value']
        params={'action':'query','format':'json','generator':'categorymembers','gcmtitle':'Category:'+category,
                'gcmtype':'file','gcmlimit':50,'prop':'imageinfo','iiprop':'url|size|sha1|timestamp|extmetadata'}
        try:
            cached=OUT/(sid+'-commons-response.json')
            if cached.exists():raw=cached.read_bytes()
            else:
                with fetch(API+'?'+urllib.parse.urlencode(params)) as response: raw=response.read(5000000)
                cached.write_bytes(raw)
            pages=json.loads(raw).get('query',{}).get('pages',{})
            # Include direct child categories when the parent contains too few photographs.
            if len(pages)<20:
                sub_params={'action':'query','format':'json','list':'categorymembers','cmtitle':'Category:'+category,'cmtype':'subcat','cmlimit':20}
                with fetch(API+'?'+urllib.parse.urlencode(sub_params)) as response:sub_raw=response.read(3000000)
                (OUT/(sid+'-subcategories-response.json')).write_bytes(sub_raw)
                for index,sub in enumerate(json.loads(sub_raw).get('query',{}).get('categorymembers',[])[:8]):
                    sub_query={**params,'gcmtitle':sub['title']}
                    with fetch(API+'?'+urllib.parse.urlencode(sub_query)) as response:child_raw=response.read(5000000)
                    (OUT/(sid+f'-child-{index}-response.json')).write_bytes(child_raw)
                    pages.update(json.loads(child_raw).get('query',{}).get('pages',{}))
                    time.sleep(1)
            excluded_authors={author_key(site['image']['author_html'])}
            excluded_hashes={site['image']['sha1']}
            accepted=0
            for page in sorted(pages.values(),key=lambda p:p['title']):
                info=page.get('imageinfo',[{}])[0];meta=info.get('extmetadata',{})
                license=meta.get('LicenseShortName',{}).get('value','')
                author=meta.get('Artist',{}).get('value','');key=author_key(author)
                if (not re.match(r'^CC (?:BY(?:-SA)? [234](?:\.\d)?|0)',license) and license not in ['CC0','Public domain']):continue
                if (not urllib.parse.urlsplit(info.get('url','')).path.lower().endswith(('.jpg','.jpeg')) or not key or key in excluded_authors or
                        info.get('size',0)>18*1024**2 or min(info.get('width',0),info.get('height',0))<500 or
                        info.get('sha1') in excluded_hashes):continue
                try:
                    with fetch(info['url']) as response: photo=response.read(18*1024**2+1)
                    if not photo.startswith(b'\xff\xd8') or len(photo)>18*1024**2:continue
                    sha1=hashlib.sha1(photo).hexdigest()
                    expected=info['sha1']
                    if len(expected)!=40:expected=f'{int(expected,36):040x}'
                    if sha1!=expected:raise ValueError('Image hash mismatch')
                    sha256=hashlib.sha256(photo).hexdigest();path=OUT/'images'/(sid+'-'+sha256[:12]+'.jpg')
                    path.parent.mkdir(parents=True,exist_ok=True)
                    if path.exists() and path.read_bytes()!=photo:raise ValueError('Existing image differs')
                    path.write_bytes(photo)
                    partition='reference_candidate' if accepted<2 else 'calibration_candidate' if accepted==2 else 'heldout_candidate'
                    rows.append({'site_id':sid,'title':page['title'],'image':path.relative_to(OUT).as_posix(),
                                 'source_page':info['descriptionurl'],'original_url':info['url'],
                                 'source_timestamp':info['timestamp'],'sha1':sha1,'sha256':sha256,'bytes':len(photo),
                                 'width':info['width'],'height':info['height'],'license':license,
                                 'license_url':meta.get('LicenseUrl',{}).get('value',''),
                                 'author_html':author,'author_key':key,'partition':partition,
                                 'identity_review':'pending_visual_inspection','acquired_on':'2026-12-03'})
                    excluded_authors.add(key);excluded_hashes.add(sha1);accepted+=1
                    print(sid,partition,page['title'],flush=True)
                    time.sleep(1)
                    if accepted==5:break
                except urllib.error.HTTPError as error:
                    failures.append({'site_id':sid,'image':page['title'],'error':str(error),
                                     'retry_after':error.headers.get('Retry-After')})
                    if error.code in (429,503):
                        rate_limited=True
                        break  # Stop globally; never keep requesting images after rate limiting.
                    time.sleep(2)
                except Exception as error:
                    failures.append({'site_id':sid,'image':page['title'],'error':str(error)})
                    time.sleep(2)
            if accepted<5:failures.append({'site_id':sid,'error':'Insufficient distinct-author candidates in the first category page','accepted':accepted})
            if rate_limited:break
        except urllib.error.HTTPError as error:
            failures.append({'site_id':sid,'error':str(error),'retry_after':error.headers.get('Retry-After')})
            if error.code in (429,503):
                rate_limited=True
                break
        except Exception as error:failures.append({'site_id':sid,'error':str(error)})
    manifest.write_text(json.dumps({'version':'visual_candidates_v1','application_enabled':False,
                                    'selection_policy':'2 new references, 1 calibration, 2 heldout per site; distinct credited author groups; original seed kept separately',
                                    'photos':rows,'failures':failures,'rate_limited':rate_limited,'identity_review_complete':False},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Visual candidates',len(rows),'failures',len(failures),flush=True)


if __name__=='__main__':collect()
