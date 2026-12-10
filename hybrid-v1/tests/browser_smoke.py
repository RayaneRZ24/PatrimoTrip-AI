# Developer browser test: UI inference is simulated; planning/save/export use real MCP.
import sys,pathlib,threading,json,re,argparse
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
import app_local,hybrid,grounded_rag,facet_rag
from playwright.sync_api import expect, sync_playwright
ROOT=app_local.ROOT; P=ROOT/'.app-state/ui-check'; P.mkdir(parents=True,exist_ok=True)
parser=argparse.ArgumentParser();parser.add_argument('--browser-path');args=parser.parse_args()
server=app_local.create_server(0);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();url='http://127.0.0.1:'+str(server.server_port);saved_id=None
try:
 with sync_playwright() as p:
  browser=p.chromium.launch(executable_path=args.browser_path,headless=True,args=['--no-sandbox','--disable-dev-shm-usage'])
  page=browser.new_page(viewport={'width':1440,'height':1050},device_scale_factor=1)
  errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
  page.goto(url);page.locator('.catalog-card').first.wait_for();assert page.locator('.catalog-card').count()==13
  assert page.get_by_role('radio',name='Proposer un monument à Paris').is_checked()
  assert not page.locator('#photo-site').is_visible() and page.locator('#photo-site').is_disabled()
  page.screenshot(path=str(P/'desktop.png'),full_page=True)
  page.locator('[data-view="walk"]').click();page.locator('#walk-form button.primary').click();page.locator('#walk-result .route-step').first.wait_for()
  count=page.locator('#walk-result .route-step').count();assert count>=2
  with page.expect_response(lambda r:'/api/trips/save' in r.url) as response:page.get_by_role('button',name='Confirmer et enregistrer ce parcours',exact=True).click()
  saved=response.value.json();saved_id=saved['trip_id'];assert saved['status']=='saved'
  page.get_by_text('Parcours enregistré',exact=True).wait_for();page.locator('.saved-card').first.wait_for();assert page.locator('.saved-card').count()>=1
  page.screenshot(path=str(P/'itinerary.png'),full_page=True)
  page.locator('#walk-anchor').select_option('Q2465115')
  assert page.locator('#site-checks input:not(:disabled)').count()==3
  with page.expect_response(lambda r: '/api/plan' in r.url) as planned: page.locator('#walk-form button.primary').click()
  assert planned.value.status == 200
  page.wait_for_function("document.querySelector('#walk-result input')?.value.includes('Marrakech')")
  assert page.locator('#walk-result .route-step').count()==3
  assert 'Marrakech' in page.locator('#walk-result input').input_value()
  page.screenshot(path=str(P/'marrakech-walk.png'),full_page=True)
  page.locator('#walk-anchor').select_option('Q243')
  downloaded=page.request.get(url+'/api/trip-export?id='+saved_id);assert downloaded.status==200 and downloaded.json()['trip_id']==saved_id
  corpus=hybrid.Corpus(ROOT);pid=next(pid for pid,e in corpus.passages.items() if e['site_id']=='Q243' and e['start']==0 and e['source_type']=='wikipedia');evidence=corpus.context([pid]);u=grounded_rag.sentence_units(evidence)[0]
  results={};n=[0]
  def fake_submit(route):
   body=route.request.post_data_json;n[0]+=1;key='synthetic-'+str(n[0]);assert body.get('image_base64')
   assert body['site_id']==('Q243' if n[0]>=3 else '')
   if n[0]==2: result={'status':'needs_clarification','message':'Précisez le lieu ou fournissez une autre photo.'}
   else:
    result={'status':'proposed_identification_with_answer','site_name':'tour Eiffel','identification':{'site_id':'Q243'},'identity_origin':'user_provided' if n[0]==3 else 'reference_and_qwen_proposal_not_verified','answer':{'status':'answered','answer':'« '+u['text']+' » [S1]','citations':['S1']},'evidence':evidence}
    if n[0]==3:
     result.update(status='proposed_identification_insufficient_sources',all_facets_answered=False,
                   answer={'status':'insufficient_sources','answer':'Les extraits disponibles ne permettent pas de répondre à la question.','citations':[]})
   result['question']=body.get('question','');server.application.jobs[key]={'status':'done','result':result};results[key]=result;route.fulfill(status=202,content_type='application/json',body=json.dumps({'job_id':key}))
  page.route('**/api/photo',fake_submit)
  pending = {'synthetic-4'}
  def fake_job(route):
   key=route.request.url.rsplit('/',1)[-1]
   payload={'status':'running','phase':'Test de progression'} if key in pending else {'status':'done','result':results[key]}
   route.fulfill(content_type='application/json',body=json.dumps(payload))
  page.route('**/api/jobs/synthetic-*',fake_job)
  page.locator('[data-view="explore"]').click();page.locator('#photo-file').set_input_files(str(ROOT/'evaluation-v1/images/a01.jpg'));page.locator('#photo-form button.primary').click();page.locator('#photo-result h2').filter(has_text='Tour Eiffel').wait_for()
  assert page.get_by_role('heading',name='Sources citées').is_visible()
  assert page.locator('#photo-result .source:not([open])').count()==1
  assert not page.locator('#photo-result .source p').first.is_visible()
  page.locator('#photo-result .source summary').click();assert page.locator('#photo-result .source p').first.inner_text()==evidence[0]['text']
  page.screenshot(path=str(P/'photo-result.png'),full_page=True)
  assert page.locator('#photo-result').get_by_text('Télécharger le rapport',exact=True).count()==0
  with page.expect_download() as download:page.get_by_role('link',name='Télécharger la fiche PDF',exact=True).click()
  pdf=download.value;assert pdf.suggested_filename.endswith('.pdf');assert pathlib.Path(pdf.path()).read_bytes().startswith(b'%PDF-1.4')
  with page.expect_popup() as popup:page.get_by_role('link',name='Consulter la fiche monument',exact=True).click()
  fiche=popup.value;fiche.wait_for_load_state();assert fiche.locator('h1').text_content()=='Tour Eiffel';assert fiche.get_by_text('Réponse documentaire',exact=True).count()==1;fiche.screenshot(path=str(P/'visitor-report.png'),full_page=True);fiche.close()
  page.get_by_role('button',name='Poser une question sur ce lieu',exact=True).click()
  assert page.locator('#chat-site').input_value()=='recent:Q243';assert 'reste à confirmer' in page.locator('#chat-context-hint').text_content()
  chats=[]
  def fake_chat(route):
   body=route.request.post_data_json;chats.append(body)
   result={'site_id':'Q243','site_name':'tour Eiffel','context_is_visual_proposal':body.get('context_is_visual_proposal'),'answer':{'status':'answered','answer':'« '+u['text']+' » [S1]','citations':['S1']},'evidence':evidence}
   key='synthetic-chat';results[key]=result;server.application.jobs[key]={'status':'done','result':result}
   route.fulfill(status=202,content_type='application/json',body=json.dumps({'job_id':key}))
  page.route('**/api/chat',fake_chat)
  page.locator('#chat-question').fill('Qui a conçu ce monument ?');page.locator('#chat-form button.primary').click();page.locator('#chat-result h2').filter(has_text='Tour Eiffel').wait_for()
  assert chats[-1]['site_id']=='Q243' and chats[-1]['context_is_visual_proposal'] is True
  assert page.locator('#chat-result .badge').first.text_content()=='Monument proposé'
  page.locator('#forget-context').click();assert page.locator('#chat-site').input_value()=='';assert page.locator('#chat-site option[data-recent]').count()==0
  assert 'Écrivez le nom' in page.locator('#chat-context-hint').text_content()
  page.unroute('**/api/chat',fake_chat)
  page.locator('#chat-form button.primary').click()
  chat_result=page.locator('#chat-result')
  chat_result.get_by_role('heading',name='Précisez le monument').wait_for()
  assert chat_result.locator('a[href^="/api/monument-report"]').count()==0
  assert chat_result.locator('.diagnostic:not([open])').count()==1
  chat_result.locator('.diagnostic summary').click()
  diagnostic_url=chat_result.get_by_role('link',name='Télécharger le diagnostic technique (ZIP)').get_attribute('href')
  diagnostic=page.request.get(url+diagnostic_url)
  assert diagnostic.ok and diagnostic.body().startswith(b'PK')
  chat_result.get_by_role('button',name='Choisir un monument').click()
  assert page.locator('#chat-site').evaluate('(select) => document.activeElement === select')
  page.locator('#chat-site').select_option('Q188856');assert 'Panthéon' in page.locator('#chat-context-hint').text_content()
  page.locator('[data-view="explore"]').click()
  page.get_by_role('radio',name='Je connais le monument').check()
  photo_site=page.locator('#photo-site')
  assert photo_site.is_visible() and photo_site.evaluate('(select) => select.validity.valueMissing')
  assert photo_site.locator('optgroup[label="Paris"] option').count()==10
  assert photo_site.locator('optgroup[label="Marrakech"] option').count()==3
  photo_site.select_option('Q2465115')
  page.get_by_role('radio',name='Proposer un monument à Paris').check()
  page.locator('#photo-form button.primary').click()
  photo_result=page.locator('#photo-result')
  photo_result.get_by_role('heading',name='Précisez le monument').wait_for()
  assert photo_result.locator('a[href^="/api/monument-report"]').count()==0
  photo_result.get_by_role('button',name='Choisir un monument').click()
  assert page.get_by_role('radio',name='Je connais le monument').is_checked()
  assert photo_site.evaluate('(select) => document.activeElement === select')
  photo_site.select_option('Q243');page.locator('#photo-form button.primary').click()
  page.get_by_text('Identité fournie par vous',exact=True).wait_for()
  assert photo_result.locator('.badge.caution').all_text_contents()==['Information non établie dans le corpus']
  photo_result.get_by_role('button',name='Reformuler ma question').click()
  assert page.locator('#photo-question').evaluate('(input) => input === document.activeElement')
  page.locator('#photo-question').fill('Que montre la photo ?')
  assert 'Relancez' in photo_result.inner_text()
  assert photo_result.locator('a[href^="/api/monument-report"]').count()==0
  page.locator('#photo-form button.primary').click()
  expect(page.locator('#photo-form .analysis-progress')).to_have_text('Test de progression')
  page.locator('#photo-question').fill('Quelle est sa fonction ?')
  pending.clear()
  expect(page.locator('#photo-form button[type="submit"]')).to_be_enabled()
  assert 'Relancez' in photo_result.inner_text()
  assert photo_result.locator('h2').count()==0
  page.set_viewport_size({'width':390,'height':844});assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
  page.locator('#photo-form').screenshot(path=str(P/'mobile-photo.png'))
  page.locator('[data-view="walk"]').click();assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
  page.screenshot(path=str(P/'mobile.png'),full_page=True)
  assert not errors,errors
  print(json.dumps({'catalog_cards':13,'planned_stops':count,'marrakech_walk':'3 local stops, city filtering and title passed','save_and_export':'real MCP roundtrip passed','photo_ui':'accepted, abstained and explicit confirmation tested with simulated inference','visitor_report':'real HTML and PDF endpoints passed','context':'explicit reuse, uncertainty, manual override and reset passed; chat inference simulated','mobile_overflow':False,'page_errors':errors},ensure_ascii=False))
  browser.close()
finally:
 server.application.close();server.shutdown();server.server_close();thread.join(2)
 if saved_id:(ROOT/'.app-state/trips'/(saved_id+'.json')).unlink(missing_ok=True)
