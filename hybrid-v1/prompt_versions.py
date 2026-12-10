"""Load a versioned local prompt and expose its digest for experiment traces."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def source_selection():
    path = ROOT / 'prompts/source_selection_v3.txt'
    text = path.read_text(encoding='utf-8')
    return text, hashlib.sha256(text.encode('utf-8')).hexdigest()
