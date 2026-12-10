"""Exercise the app with real local inference and the photographs of the manual checklist."""
import argparse
import json
import pathlib
import sys
import threading

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import app_local

ROOT = app_local.ROOT
PILOT = ROOT.parent / 'morocco-marrakech-v1/visual-pilot-v1'


def run(browser_path, output):
    server = app_local.create_server(0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f'http://127.0.0.1:{server.server_port}'
    output.mkdir(parents=True, exist_ok=False)
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=browser_path, headless=True)
            page = browser.new_page(viewport={'width': 1350, 'height': 1040})
            errors = []
            page.on('pageerror', lambda error: errors.append(str(error)))
            page.goto(url)
            page.locator('.catalog-card').first.wait_for()
            assert page.locator('.catalog-card').count() == 13
            page.get_by_role('radio', name='Je connais le monument').check()
            page.locator('#photo-file').set_input_files(str(PILOT / 'images/b-t2.jpg'))
            page.locator('#photo-site').select_option('Q2465115')
            page.locator('#photo-question').fill('Quel architecte a travaillé sur les agrandissements commandés par Ba Ahmed ?')
            with page.expect_request(lambda request: request.url.endswith('/api/photo')) as request:
                page.locator('#photo-form button.primary').click()
            assert request.value.post_data_json['site_id'] == 'Q2465115'
            photo_result = page.locator('#photo-result')
            photo_result.locator('.answer, .error').first.wait_for(timeout=240_000)
            assert not photo_result.locator('.error').count(), photo_result.inner_text()
            answer = page.locator('#photo-result .answer').inner_text()
            assert 'El Mekki' in answer and 'Ba Ahmed' in answer, answer
            assert page.locator('#photo-result').get_by_text('Identité fournie par vous', exact=True).count() == 1
            assert page.locator('#photo-result').get_by_text('La réponse décrit le monument proposé.', exact=False).count() == 0
            page.locator('#photo-result .source summary').first.click()
            assert page.locator('#photo-result .source a[href^="https://"]').count() >= 2
            page.locator('.split').first.screenshot(path=str(output / 'bahia-photo.png'))
            with page.expect_download() as pdf:
                page.get_by_role('link', name='Télécharger la fiche PDF').click()
            assert pathlib.Path(pdf.value.path()).read_bytes().startswith(b'%PDF')
            page.locator('[data-view="assistant"]').click()
            page.locator('#chat-question').fill('Qui a construit ce monument ?')
            page.locator('#chat-form button.primary').click()
            page.locator('#chat-result').get_by_text('De quel monument parlez-vous ?', exact=False).wait_for(timeout=30_000)
            page.locator('[data-view="walk"]').click()
            page.locator('#walk-anchor').select_option('Q2465115')
            assert page.locator('#site-checks input:not(:disabled)').count() == 3
            page.locator('#walk-form button.primary').click()
            page.locator('#walk-result .route-step').first.wait_for()
            assert page.locator('#walk-result .route-step').count() == 3
            assert not errors, errors
            report = {'real_model': True, 'manual_photo_identity': 'passed', 'bahia_answer': answer,
                      'auditable_sources_and_pdf': 'passed', 'clarification_without_context': 'passed',
                      'marrakech_walk': 'passed', 'browser_errors': errors}
            (output / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
            print(json.dumps(report, ensure_ascii=True), flush=True)
            browser.close()
    finally:
        server.application.close()
        server.shutdown()
        server.server_close()
        thread.join(2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--browser-path', required=True)
    parser.add_argument('--output', type=pathlib.Path, required=True)
    args = parser.parse_args()
    run(args.browser_path, args.output)
