import copy
import json
from pathlib import Path
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request,urlopen
import pytest
from compute_scheduler.monitor.server import make_server
from compute_scheduler.monitor.history import History
from compute_scheduler.monitor.timeline import build


@pytest.fixture
def server(tmp_path):
    server=make_server(tmp_path/'unused.json',tmp_path/'state',True,0)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    yield f'http://127.0.0.1:{server.server_port}'
    server.shutdown();server.server_close();thread.join()


def request(url,path,body=None,token=None,origin=None):
    headers={}
    if body is not None:headers.update({'Content-Type':'application/json','Origin':origin or url})
    if token:headers['X-Compute-Scheduler-Token']=token
    data=None if body is None else json.dumps(body).encode()
    with urlopen(Request(url+path,data=data,headers=headers),timeout=5) as r:
        return r.status,json.load(r)


def test_demo_http_all_tabs_and_synthetic_data(server):
    _,s=request(server,'/api/snapshot')
    assert s['demo'] and len(s['machines'])==4 and s['timeline']
    with urlopen(server) as r:html=r.read().decode()
    for tab in ('overview','timeline','rules'):assert f'id="{tab}"' in html
    assert request(server,'/api/history')[1]==[]


def test_policy_edit_rollback_token_replay_redline(server):
    _,data=request(server,'/api/policy');p=data['policy'];edited=copy.deepcopy(p)
    edited['machines']['desktop']['mode']='aggressive'
    token=request(server,'/api/token')[1]['token']
    _,applied=request(server,'/api/policy/apply',{'policy':edited},token)
    assert applied['policy']['revision']==1
    with pytest.raises(HTTPError):request(server,'/api/policy/apply',{'policy':edited},token)
    token=request(server,'/api/token')[1]['token']
    restored=request(server,'/api/policy/rollback',{},token)[1]
    assert restored['policy']['machines']==p['machines']
    bad=copy.deepcopy(restored['policy']);bad['hard_limits']['desktop']['cpu']=100
    token=request(server,'/api/token')[1]['token']
    with pytest.raises(HTTPError):request(server,'/api/policy/apply',{'policy':bad},token)


def test_cross_origin_and_host_rejected(server):
    token=request(server,'/api/token')[1]['token']
    with pytest.raises(HTTPError):request(server,'/api/policy/rollback',{},token,'http://malicious.example')
    req=Request(server+'/api/token',headers={'Host':'malicious.example'})
    with pytest.raises(HTTPError):urlopen(req)


def test_history_retention_and_missing_coverage(tmp_path,cfg):
    h=History(tmp_path/'history.sqlite3',retention_days=1)
    old=dict(ts=1,machines={},jobs={});h.add(old)
    fresh=dict(ts=100000,machines={},jobs={});h.add(fresh)
    assert h.read(start=1)==[fresh]
    sample=dict(ts=100,machines={'desktop':dict(gpus={'0':dict(total_gib=24,used_gib=0)})},jobs={})
    later=copy.deepcopy(sample);later['ts']=1000
    timeline,_=build(cfg,{},[sample,later],1000)
    assert timeline[0]['kind']=='unknown'


def test_demo_preview_cache_and_policy_are_isolated(tmp_path,cfg):
    from compute_scheduler.monitor.server import App
    from compute_scheduler.storage import atomic
    path=tmp_path/'policy.json';atomic(path,cfg);original=path.read_bytes()
    first=App(path,tmp_path/'live',True);second=App(path,tmp_path/'preview',True)
    edited=copy.deepcopy(first.policy);edited['machines']['desktop']['mode']='aggressive'
    first.edit(first.token(),edited)
    first.snapshot();second.snapshot()
    assert first.policy['revision']==1 and second.policy['revision']==0
    assert first.cached is not second.cached
    assert path.read_bytes()==original
    assert not (tmp_path/'live').exists() and not (tmp_path/'preview').exists()


def test_browser_tabs_language_theme_policy_and_stable_dom(server,tmp_path):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True,args=['--no-sandbox','--disable-dev-shm-usage','--disable-gpu'])
        page=browser.new_page(viewport={'width':1440,'height':1000})
        errors=[];page.on('pageerror',lambda err:errors.append(str(err)))
        page.goto(server);page.wait_for_selector('#machines .gpu')
        page.evaluate('window.firstGpu=document.querySelector(".gpu")')
        page.evaluate('refresh()');page.wait_for_timeout(300)
        assert page.evaluate('window.firstGpu===document.querySelector(".gpu")')
        for tab in ('overview','timeline','rules'):
            page.locator(f'[data-tab="{tab}"]').click()
            if tab=='rules':page.wait_for_selector('#policy-machines .card')
            assert page.locator('#'+tab).is_visible()
        page.locator('[aria-label="desktop mode"]').select_option('aggressive')
        page.on('dialog',lambda dialog:dialog.accept())
        page.locator('#apply').click();page.wait_for_function('() => policy.revision === 1')
        page.locator('#rollback').click();page.wait_for_function('() => policy.revision === 2')
        page.locator('[aria-label="desktop cpu"]').fill('8')
        page.locator('[aria-label="desktop cpu"]').dispatch_event('change')
        page.locator('[aria-label="normal yield_mem_frac"]').fill('.8')
        page.locator('[aria-label="normal yield_mem_frac"]').dispatch_event('change')
        page.locator('#apply').click();page.wait_for_function('() => policy.revision === 3')
        assert page.evaluate('policy.machines.desktop.cpu') == 8
        assert page.evaluate('policy.modes.normal.yield_mem_frac') == .8
        page.locator('[data-tab="timeline"]').click()
        page.wait_for_selector('.machine-group')
        assert page.locator('.lane-label').filter(has_text='/ CPU').count() == 4
        assert '4 GPU' not in page.locator('.machine-group').first.locator('summary').inner_text()
        page.locator('.machine-group').first.evaluate('(el)=>el.open=false')
        page.evaluate('refresh()');page.wait_for_timeout(200)
        assert not page.locator('.machine-group').first.evaluate('(el)=>el.open')
        page.locator('.machine-group').first.evaluate('(el)=>el.open=true')
        page.evaluate('window.persisted=[...document.querySelectorAll(".card,.gpu,.bar,.lane,.machine-group,#jobs tr")]')
        page.evaluate('async()=>{for(let i=0;i<10;i++)await refresh()}')
        assert page.evaluate('window.persisted.every(el=>el.isConnected)')
        page.locator('#lang').click();assert page.locator('[data-tab="overview"]').inner_text()=='总览'
        page.locator('#theme').click();assert page.locator('body').evaluate('(el)=>el.classList.contains("dark")')
        page.set_viewport_size({'width':390,'height':844})
        for tab in ('overview','timeline','rules'):
            page.locator(f'[data-tab="{tab}"]').click()
            assert page.evaluate('document.documentElement.scrollWidth<=window.innerWidth')
            sizes=page.evaluate('Array.from(new Set(Array.from(document.querySelectorAll("body *"),el=>getComputedStyle(el).fontSize)))')
            assert set(sizes) <= {'12px','14px','18px','24px'}, sizes
        assert not errors,errors
        browser.close()
