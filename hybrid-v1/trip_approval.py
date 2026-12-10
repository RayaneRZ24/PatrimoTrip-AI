"""Local approval capabilities bound to an exact draft, session, expiry and request ID."""
import base64
import hashlib
import hmac
import json
import pathlib
import secrets
import time

from run_local import ROOT


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def secret(folder=None):
    path = pathlib.Path(folder or ROOT / '.app-state/approval') / 'secret.key'
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open('xb') as stream: stream.write(secrets.token_bytes(32))
    except FileExistsError:
        pass
    value = path.read_bytes()
    if len(value) != 32: raise ValueError('Clé d’approbation locale invalide.')
    return value


def issue(trip, requester, request_id, folder=None, now=None):
    # Trusted HTTP handler only. No MCP tool exposes approval issuance to the model.
    payload = {'content': hashlib.sha256(canonical(trip)).hexdigest(), 'requester': requester,
               'request_id': request_id, 'expires': int(time.time() if now is None else now) + 600}
    data = canonical(payload)
    return base64.urlsafe_b64encode(data).decode().rstrip('=') + '.' + hmac.new(secret(folder), data, hashlib.sha256).hexdigest()


def verify(token, trip, requester, folder=None, now=None):
    if not isinstance(token, str) or len(token) > 2000 or not isinstance(requester, str) or len(requester) > 128:
        raise ValueError('Approbation explicite requise.')
    try:
        encoded, signature = token.split('.')
        data = base64.urlsafe_b64decode(encoded + '=' * (-len(encoded) % 4))
        expected = hmac.new(secret(folder), data, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(signature, expected): raise ValueError('Signature invalide.')
        payload = json.loads(data)
        if (set(payload) != {'content', 'requester', 'request_id', 'expires'} or
                payload['requester'] != requester or payload['content'] != hashlib.sha256(canonical(trip)).hexdigest() or
                payload['expires'] < (time.time() if now is None else now) or
                not isinstance(payload['request_id'], str) or not 1 <= len(payload['request_id']) <= 128):
            raise ValueError('Approbation périmée ou contenu modifié.')
        return hashlib.sha256((requester + ':' + payload['request_id']).encode()).hexdigest()[:32]
    except (ValueError, TypeError, KeyError) as error:
        raise ValueError('Le parcours exact doit être approuvé à nouveau.') from error
