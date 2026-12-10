"""Render the recorded real agent answer in the actual UI; no new inference is simulated as real."""
import argparse
import json
import pathlib
import sys
import threading
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
import app_local
from playwright.sync_api import sync_playwright

ROOT=app_local.ROOT
parser=argparse.ArgumentParser();parser.add_argument('--browser-path',required=True);args=parser.parse_args()
record=json.loads((ROOT.parent/'experiments/marrakech/results/agent-final-v4/extra-checks.json').read_text(encoding='utf-8'))
result=next(r['result'] for r in record if r['check_id']=='agent_bahia')
assert result['status']=='answered' and result['answer']['citations']
output=ROOT/'.app-state/ui-check';output.mkdir(parents=True,exist_ok=True)
server=app_local.create_server(0)
server.application.jobs['recorded-bahia']={'status':'done','result':result}
thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
try:
 with sync_playwright() as playwright:
  browser=playwright.chromium.launch(executable_path=args.browser_path,headless=True)
  page=browser.new_page(viewport={'width':1440,'height':1050})
  base='http://127.0.0.1:'+str(server.server_port)
  page.goto(base);page.locator('.catalog-card').first.wait_for()
  page.route('**/api/chat',lambda route:route.fulfill(status=202,content_type='application/json',body=json.dumps({'job_id':'recorded-bahia'})))
  page.locator('[data-view="assistant"]').click();page.locator('#chat-site').select_option('Q2465115')
  page.locator('#chat-question').fill(result['question']);page.locator('#chat-form button.primary').click()
  page.locator('#chat-result h2').filter(has_text='Bahia').wait_for()
  page.locator('#chat-result .source summary').first.click()
  assert 'Synthèse historique revue' in page.locator('#chat-result').inner_text()
  assert page.locator('#chat-result .source a[href^="https://"]').count()>=2
  assert page.locator('#chat-result .source a[href="https://whc.unesco.org/document/223851#page=16"]').count()==1
  page.screenshot(path=str(output/'marrakech-answer.png'),full_page=True)
  pdf=page.request.get(base+'/api/monument-report?id=recorded-bahia&format=pdf')
  assert pdf.status==200 and pdf.body().startswith(b'%PDF')
  (output/'marrakech-report.pdf').write_bytes(pdf.body())
  report=browser.new_page();report.goto(base+'/api/monument-report?id=recorded-bahia')
  assert 'El Mekki' in report.locator('body').inner_text()
  assert report.get_by_text('Nature du passage [S1]',exact=True).count()==1
  report.screenshot(path=str(output/'marrakech-report.png'),full_page=True)
  print(json.dumps({'source':'recorded real Qwen agent answer','ui':'passed','editorial_provenance':'passed',
                    'external_references':'passed','marrakech_html_and_pdf':'passed'}))
  browser.close()
finally:
 server.application.close();server.shutdown();server.server_close();thread.join(2)
