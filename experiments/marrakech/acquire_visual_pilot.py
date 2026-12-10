"""Acquire a fixed list of standard-size Commons previews and retain their attribution."""
import hashlib
import html
import io
import json
import re
import time
import urllib.error
import urllib.parse
from pathlib import Path

from PIL import Image, ImageOps

from collect_visual_candidates import API, PILOT, author_key, fetch

HERE = Path(__file__).resolve().parent
OUT = PILOT / 'visual-pilot-v1'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def request_metadata(titles):
    params = {'action': 'query', 'format': 'json', 'titles': '|'.join(titles),
              'prop': 'imageinfo', 'iiprop': 'url|size|sha1|timestamp|extmetadata', 'iiurlwidth': 960}
    with fetch(API + '?' + urllib.parse.urlencode(params)) as reply:
        return json.load(reply)


def acquire():
    (OUT / 'images').mkdir(parents=True, exist_ok=True)
    selection = read(HERE / 'visual_selection.json')
    seeds = {s['image']['file']: s['image'] for s in read(PILOT / 'sites.json')}
    seeds.update({'visual-candidates-v1/' + s['image']: s for s in read(PILOT / 'visual-candidates-v1/manifest.json')['photos']})
    manifest = OUT / 'acquisition.json'
    rows = read(manifest)['photos'] if manifest.exists() else []
    used = {s['id'] for s in rows}
    failures = []
    stopped = False
    try:
        metadata_path = OUT / 'commons-metadata.json'
        if not metadata_path.exists():
            save(metadata_path, request_metadata([s['title'] for s in selection if 'title' in s]))
        metadata = read(metadata_path)
        if metadata.get('error'):
            raise ValueError(metadata['error'])
        pages = {p['title']: p for p in metadata['query']['pages'].values()}
        aliases = {a['from']: a['to'] for a in metadata['query'].get('normalized', [])}
        for entry in selection:
            if entry['id'] in used:
                continue
            try:
                if 'seed' in entry:
                    info = seeds[entry['seed']]
                    source = (PILOT / entry['seed']).read_bytes()
                    if hashlib.sha256(source).hexdigest() != info['sha256']:
                        raise ValueError('Seed image has changed')
                    credit = {k: info[k] for k in ('source_page', 'license', 'license_url', 'author_html')}
                    credit['source_sha1'] = info['sha1']
                    credit['download_url'] = info['original_url']
                    with Image.open(io.BytesIO(source)) as original:
                        preview = ImageOps.exif_transpose(original).convert('RGB')
                        preview.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
                        buffer = io.BytesIO()
                        preview.save(buffer, 'JPEG', quality=90)
                    data = buffer.getvalue()
                    change = 'Copie JPEG redimensionnée à partir de l’original vérifié'
                else:
                    title = aliases.get(entry['title'], entry['title'])
                    info = pages[title]['imageinfo'][0]
                    meta = info['extmetadata']
                    credit = {'source_page': info['descriptionurl'], 'source_sha1': info['sha1'],
                              'license': meta['LicenseShortName']['value'], 'license_url': meta['LicenseUrl']['value'],
                              'author_html': meta['Artist']['value'], 'download_url': info['thumburl'],
                              'source_timestamp': info['timestamp']}
                    if urllib.parse.urlsplit(info['thumburl']).hostname not in {'upload.wikimedia.org', 'thumb.wikimedia.org'}:
                        raise ValueError('Unexpected image host')
                    with fetch(info['thumburl']) as reply:
                        data = reply.read(3 * 1024 * 1024 + 1)
                    time.sleep(1.5)
                    change = 'Aperçu redimensionné fourni par Wikimedia Commons'
                if not re.fullmatch(r'CC BY(?:-SA)? [234]\.\d', credit['license']):
                    raise ValueError('Unsupported license')
                if not credit['license_url'].startswith(('https://creativecommons.org/', 'http://creativecommons.org/')):
                    raise ValueError('License URL missing')
                if len(data) > 3 * 1024 * 1024 or not data.startswith(b'\xff\xd8'):
                    raise ValueError('Expected a bounded JPEG')
                with Image.open(io.BytesIO(data)) as photo:
                    width, height = photo.size
                    photo.verify()
                if width * height > 4_000_000:
                    raise ValueError('Photo is too large for the application')
                name = 'images/' + entry['id'] + '.jpg'
                target = OUT / name
                if target.exists() and target.read_bytes() != data:
                    raise ValueError('Existing photo differs')
                target.write_bytes(data)
                author = html.unescape(re.sub('<[^>]+>', '', credit.pop('author_html'))).strip()
                if not author:
                    raise ValueError('Author missing')
                rows.append({**entry, **credit, 'author': author, 'author_group': author_key(author), 'image': name,
                             'sha256': hashlib.sha256(data).hexdigest(), 'width': width, 'height': height, 'change': change})
                print(entry['id'], width, height, flush=True)
                save(manifest, {'photos': rows, 'failures': failures, 'complete': False})
            except urllib.error.HTTPError as error:
                failures.append({'id': entry['id'], 'error': str(error), 'retry_after': error.headers.get('Retry-After')})
                if error.code in (429, 503):
                    stopped = True
                    break
            except (KeyError, OSError, ValueError) as error:
                failures.append({'id': entry['id'], 'error': str(error)})
    except urllib.error.HTTPError as error:
        failures.append({'id': 'metadata', 'error': str(error), 'retry_after': error.headers.get('Retry-After')})
        stopped = error.code in (429, 503)
    finally:
        save(manifest, {'photos': rows, 'failures': failures, 'complete': len(rows) == len(selection), 'rate_limited': stopped})
    print(f'{len(rows)}/{len(selection)} photos, {len(failures)} erreurs', flush=True)


if __name__ == '__main__':
    acquire()
