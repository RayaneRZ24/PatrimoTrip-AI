$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $taskRoot
python -m unittest discover -s hybrid-v1 -v
if ($LASTEXITCODE -ne 0) { throw 'Les tests de l’application ont échoué.' }
python -m unittest discover -s morocco-marrakech-v1 -v
if ($LASTEXITCODE -ne 0) { throw 'Les tests du pilote ont échoué.' }
python -m unittest discover -s experiments\marrakech -p 'test*.py' -v
if ($LASTEXITCODE -ne 0) { throw 'Le contrôle du collecteur visuel a échoué.' }
python morocco-marrakech-v1\build_reviewed_corpus.py
if ($LASTEXITCODE -ne 0) { throw 'La préparation documentaire a échoué.' }
python morocco-marrakech-v1\evaluate_reviewed_corpus.py
if ($LASTEXITCODE -ne 0) { throw 'Le contrôle lexical a échoué.' }
python experiments\reranker\audit_annotations.py
if ($LASTEXITCODE -ne 0) { throw 'L’audit des annotations a échoué.' }
