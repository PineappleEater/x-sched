"""Programs that run on the Colab machine, as text: unpack the files, build the environment, run the job, and pack its results."""

REMOTE = '/content/xk'

RUNNER = r'''
import hashlib,json,os,signal,subprocess,sys,tarfile,time
from pathlib import Path
d=Path(__D__);w=d/'work';m=json.loads((d/'manifest.json').read_text())
raw=d/'in.tar'
with raw.open('wb') as out:
 for i in range(m['parts']):
  p=d/('in.part%03d'%i);out.write(p.read_bytes());p.unlink()
assert hashlib.sha256(raw.read_bytes()).hexdigest()==m['tar_sha256'],'input-tar-sha-mismatch'
w.mkdir(parents=True,exist_ok=True)
with tarfile.open(raw) as t:t.extractall(w,filter='data')
raw.unlink()
for f in m['files']:
 assert hashlib.sha256((w/f['path']).read_bytes()).hexdigest()==f['sha256'],'input-sha-mismatch:'+f['path']
sup=d/'sup.py';sup.write_text(__SUP__)
subprocess.Popen([sys.executable,str(sup)],cwd=w,stdin=subprocess.DEVNULL,stdout=open(d/'sup.log','ab'),stderr=subprocess.STDOUT,start_new_session=True)
print('XK_STARTED')
'''
SUP = r'''
import hashlib,json,os,re,shutil,signal,subprocess,tarfile,threading,time
from pathlib import Path
d=Path(__D__);w=d/'work';m=json.loads((d/'manifest.json').read_text())
rt=d/'rt';rt.mkdir(exist_ok=True)
if m.get('sitecustomize'):(rt/'sitecustomize.py').write_text(m['sitecustomize'])
env=dict(os.environ,**m['env'],XP_WORK=str(w),XP_DATA=str(w/'data'),XP_PY='python3',JOB_PROGRESS=str(d/'progress.json'),
 XK_CHECKPOINT_FILE=str(d/'checkpoint.json'),CUDA_VISIBLE_DEVICES='0',PYTHONUNBUFFERED='1',
 PYTHONPATH=str(rt)+':'+str(w)+(':'+os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else ''))
where={k:str(w/v) for k,v in m['stage'].items()}      # the data in # needs=, with the same variables as on other nodes
if where:env.update({'XK_STAGE_'+re.sub('[^A-Za-z0-9]+','_',k).strip('_').upper():v for k,v in where.items()},XK_STAGE_PATHS=json.dumps(where))
_gpu={};_cp=[0,0]
def _host():
 a=[int(x) for x in open('/proc/stat').readline().split()[1:]];i,t=a[3]+a[4],sum(a);di,dt=i-_cp[0],t-_cp[1];first=_cp[1]==0;_cp[0],_cp[1]=i,t
 mi={l.split(':')[0]:int(l.split()[1]) for l in open('/proc/meminfo')}
 return dict(cpu_pct=None if first or dt<=0 else round(100*(1-di/dt),1),cpu_n=os.cpu_count(),
             ram_used_gib=(mi['MemTotal']-mi['MemAvailable'])/2**20,ram_total_gib=mi['MemTotal']/2**20)
def _sample_gpu():
 while True:
  try:_gpu.update(_host())
  except Exception:pass
  try:
   r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
   u,g,tot=[float(x) for x in r.stdout.splitlines()[0].split(',')]
   _gpu.update(util_pct=u,memory_used_gib=g/1024,total_memory_gib=tot/1024)
   gp=d.parent/'_gpu.tmp';gp.write_text(json.dumps(dict(ts=time.time(),**_gpu)));gp.replace(d.parent/'_gpu.json')
  except Exception:pass
  try:Path('/content/.keepalive').touch()
  except Exception:pass
  time.sleep(8)
threading.Thread(target=_sample_gpu,daemon=True).start()
def st(**k):
 q=d/'status.tmp';q.write_text(json.dumps({**_gpu,**(dict(ts=time.time(),**k))}));q.replace(d/'status.json')
dr=m.get('drive') or []
tk=d/'drive.token';tok=tk.read_text().strip() if tk.exists() else None
cancelled=(d/'cancel').exists
def go_on():                   # KILL may come before there is a job to stop
 if cancelled():tk.unlink(missing_ok=True);st(state='done',rc=143,t0=time.time(),end=time.time(),result=dict(error='cancelled'));raise SystemExit(1)
if dr:
 import concurrent.futures as cf,requests
 t1=time.time();done=[0]
 C=Path('/content/xk/_cache');C.mkdir(parents=True,exist_ok=True)
 def get(it):
  # Cache files by sha256 in _cache so stacked jobs on the same VM reuse them without extra disk
  if cancelled():return
  q=w/it['path'];q.parent.mkdir(parents=True,exist_ok=True);c=C/it['sha256'];err=None
  if not c.exists():
   for k in range(4):
    try:
     r=requests.get('https://www.googleapis.com/drive/v3/files/%s?alt=media&supportsAllDrives=true'%it['id'],headers={'Authorization':'Bearer '+tok},stream=True,timeout=120)
     r.raise_for_status();h=hashlib.sha256();tmp=str(c)+'.part%d'%os.getpid()
     with open(tmp,'wb') as f:
      for c_ in r.iter_content(8<<20):f.write(c_);h.update(c_)
     if h.hexdigest()!=it['sha256']:raise ValueError('drive-sha-mismatch:'+it['path'])
     os.replace(tmp,c);done[0]+=it['bytes'];err=None;break
    except Exception as e:
     err=e;time.sleep(5*(k+1))
   if err:raise err
  if q.is_symlink() or q.exists():q.unlink()
  try:os.link(c,q)              # Hardlink avoids duplicate storage while appearing as a regular file inside the job workspace
  except OSError:shutil.copy2(c,q)
 try:
  st(state='staging',files=len(dr),bytes=sum(x['bytes'] for x in dr))
  with cf.ThreadPoolExecutor(8) as ex:list(ex.map(get,dr))
  for it in dr:
   go_on()
   if not it.get('unpack'):continue
   q=w/it['path'];u=C/'u'/it['sha256'];st(state='unpacking',file=it['path'])
   (C/'u').mkdir(exist_ok=True);lk,ok=Path(str(u)+'.lock'),Path(str(u)+'.done')
   while not ok.exists():          # Unpack once per VM: first job acquires the lock dir, others wait
    try:
     lk.mkdir()
    except FileExistsError:
     go_on();time.sleep(5);continue
    try:
     if not ok.exists():
      u.mkdir(parents=True,exist_ok=True)
      subprocess.run(['tar']+(['--use-compress-program=zstd'] if it['unpack']=='zstd' else [])+['-xf',str(C/it['sha256']),'-C',str(u)],check=True)
      ok.touch()
    finally:
     lk.rmdir()
   top=[u/q.name] if [e.name for e in u.iterdir()]==[q.name] and (u/q.name).is_dir() else [u]     # the archive may have its own directory of that name
   q.unlink();q.mkdir()
   subprocess.run(['cp','-al',str(top[0])+'/.',str(q)+'/'],check=True)   # Hardlink the unpacked tree into the workspace
  (d/'staged.json').write_text(json.dumps(dict(files=len(dr),bytes=done[0],seconds=round(time.time()-t1,1))))
 except Exception as e:
  tk.unlink(missing_ok=True);st(state='done',rc=1,t0=time.time(),end=time.time(),result=dict(error='drive staging: '+type(e).__name__+': '+str(e)[:200]));raise SystemExit(1)
exec(__ENVFN__)
exec(__COLLECT__)
_up=None
ev=m.get('envspec')
if ev:
 # Restore or build # env=<tag> into /content/envs/<tag> (reusing .env_ok or Drive cache)
 st(state='env',tag=ev['tag'])
 try:
  py,einfo=xk_env(ev,tok,d)
  env['XP_PY']=py;(d/'env.json').write_text(json.dumps(einfo))
  if einfo.get('how')=='built' and ev.get('folder') and tok:
   _up=threading.Thread(target=xk_env_upload,args=(ev,tok,d),daemon=True);_up.start()
 except Exception as e:
  tk.unlink(missing_ok=True);st(state='done',rc=79,t0=time.time(),end=time.time(),result=dict(error='env: '+type(e).__name__+': '+str(e)[:400]));raise SystemExit(1)
go_on();tk.unlink(missing_ok=True)
pre_dirs=xk_dirs(w)
t0=time.time()
env['MPLBACKEND']='Agg'   # Override Colab's inline matplotlib backend so headless scripts do not fail on import
p=subprocess.Popen(['bash','job.sh'],cwd=w,env=env,stdin=subprocess.DEVNULL,stdout=open(d/'job.log','ab'),stderr=subprocess.STDOUT,start_new_session=True)
(d/'job.pid').write_text(str(p.pid))
if cancelled():os.killpg(p.pid,signal.SIGTERM)
while p.poll() is None:
 u=g=tot=None
 try:
  r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
  u,g,tot=[float(x) for x in r.stdout.splitlines()[0].split(',')]
 except Exception:pass
 st(state='running',pid=p.pid,t0=t0,util_pct=u,memory_used_gib=None if g is None else g/1024,total_memory_gib=None if tot is None else tot/1024)
 Path('/content/.keepalive').touch();time.sleep(10)
rc=p.returncode;res=None;t_end=time.time()
try:
 import signal as _sig
 os.killpg(p.pid,_sig.SIGTERM)
 _kt=time.monotonic()+5.0
 while time.monotonic()<_kt:
  try:os.killpg(p.pid,0)
  except ProcessLookupError:break
  time.sleep(0.2)
 try:os.killpg(p.pid,_sig.SIGKILL)
 except ProcessLookupError:pass
except Exception:pass
try:
 _arc='result.tar.gz'
 if m['outputs']:            # Declared # outputs=: support glob patterns without discarding partial outputs
  matched=[];miss=[]
  for o in m['outputs']:
   if any(ch in o for ch in '*?['):
    hits=sorted(q for q in w.glob(o) if q.exists())
    if hits:matched.extend((str(q.relative_to(w)),q) for q in hits)
    else:miss.append(o)
   else:
    q=w/o
    if q.exists():matched.append((o,q))
    else:miss.append(o)
  if matched:
   seen=set();roots=[]
   with tarfile.open(d/_arc,'w:gz',compresslevel=1) as t:
    for arc,q in matched:
     if arc not in seen:seen.add(arc);t.add(q,arcname=arc);roots.append(arc)
  elif rc==0:
   files,roots=xk_collect(w,t0,{f['path'] for f in m['files']},m['result_max'],pre_dirs)
   with tarfile.open(d/_arc,'w:gz',compresslevel=1) as t:
    for r in files:t.add(w/r,arcname=r,recursive=False)
  else:
   raise FileNotFoundError('missing outputs: '+','.join(miss[:5]))
 else:                       # Undeclared outputs: auto-collect files created or modified after t0
  files,roots=xk_collect(w,t0,{f['path'] for f in m['files']},m['result_max'],pre_dirs)
  with tarfile.open(d/_arc,'w:gz',compresslevel=1) as t:
   for r in files:t.add(w/r,arcname=r,recursive=False)
 b=(d/_arc).read_bytes();res=dict(sha256=hashlib.sha256(b).hexdigest(),bytes=len(b),archive=_arc,collected=roots[:500])
 if len(b)>m['result_max']:raise ValueError('result too large')
except Exception as e:
 res=dict(error=type(e).__name__+': '+str(e)[:300])
if _up is not None:
 st(state='env-upload',rc=rc,t0=t0,end=t_end);_up.join(900)     # Wait up to 15 min for newly built env cache upload to Drive
st(state='done',rc=rc,t0=t0,end=t_end,result=res)
'''
# VM-side helpers embedded into SUP (also exec'd directly in unit tests)
COLLECT = r"""
def xk_dirs(w):
 import os
 out=set()
 for dp,ds,fs in os.walk(w):
  r=os.path.relpath(dp,w)
  if r=='.':ds[:]=[x for x in ds if x not in ('data','_xkenv')];continue
  out.add(r)
 return out
def xk_collect(w,t0,inputs,cap,pre_dirs):
 import os
 SKIPD={'__pycache__','.cache','.ipynb_checkpoints','.pytest_cache'}
 out,tot=[],0
 for dp,ds,fs in os.walk(w):
  rd=os.path.relpath(dp,w);rd='' if rd=='.' else rd
  if not rd:ds[:]=[x for x in ds if x not in ('data','_xkenv')]
  ds[:]=[x for x in ds if x not in SKIPD]
  for f in fs:
   r=rd+'/'+f if rd else f
   if r in inputs or f.endswith('.tmp') or r=='job.sh':continue
   q=os.path.join(dp,f)
   if os.path.islink(q):continue
   s=os.stat(q)
   if s.st_mtime<=t0:continue
   tot+=s.st_size;out.append(r)
 if tot>cap:raise ValueError('auto-collected outputs %d bytes > result_max %d (declare # outputs= or write less)'%(tot,cap))
 roots=set()
 for r in out:
  ps=r.split('/');root=r
  for i in range(1,len(ps)):
   pre='/'.join(ps[:i])
   if pre not in pre_dirs:root=pre;break
  roots.add(root)
 return sorted(out),sorted(roots)
"""
ENVFN = r"""
def xk_env(ev,tok,d):
 import hashlib,os,shutil,subprocess,sys,time
 from pathlib import Path
 tag,lsha=ev['tag'],ev['lock_sha'];root=Path('/content/envs');E=root/tag;root.mkdir(parents=True,exist_ok=True)
 def ok():
  try:return ('lock_sha256='+lsha) in (E/'.env_ok').read_text().split('\n')
  except OSError:return False
 t1=time.time();info=dict(tag=tag,lock_sha=lsha,how='session' if ok() else '')
 spec=Path('/content/xk/_envspec');spec.mkdir(parents=True,exist_ok=True)
 shutil.copytree(d/'work'/'_xkenv',spec,dirs_exist_ok=True)
 ix=spec/tag/'index.txt'
 if ix.exists():            # Prefer official PyPI first inside Google's network (same lockfile versions)
  lines=ix.read_text().splitlines();ix.write_text('\n'.join(['index-url https://pypi.org/simple']+[x for x in lines if x.strip()!='index-url https://pypi.org/simple'])+'\n')
 c=ev.get('cache')
 if not ok() and c and tok:
  lk=root/('.'+tag+'.restore');
  while True:
   try:lk.mkdir();break
   except FileExistsError:time.sleep(5)
  try:
   if not ok():
    import requests
    cd=Path('/content/xk/_envcache');cd.mkdir(parents=True,exist_ok=True);q=cd/c['sha256']
    if not q.exists():
     r=requests.get('https://www.googleapis.com/drive/v3/files/%s?alt=media&supportsAllDrives=true'%c['id'],headers={'Authorization':'Bearer '+tok},stream=True,timeout=120)
     r.raise_for_status();h=hashlib.sha256();tmp=str(q)+'.part'
     with open(tmp,'wb') as f:
      for b in r.iter_content(8<<20):f.write(b);h.update(b)
     if h.hexdigest()!=c['sha256']:raise ValueError('env cache sha256 mismatch')
     os.replace(tmp,q)
    t2=time.time();subprocess.run(['tar','-I','zstd -d -T0','-xf',str(q),'-C',str(root)],check=True)
    info.update(how='drive-cache',restore_s=round(time.time()-t2,1),cache_bytes=c.get('bytes'))
  finally:
   lk.rmdir()
 mk=Path('/content/xk/.uv_ok')
 if not mk.exists():        # build_env.sh requires uv >= 0.8 for 'uv python install --no-bin'
  subprocess.run([sys.executable,'-m','pip','install','-q','-U','uv>=0.8'],check=False,capture_output=True)
  if shutil.which('uv'):mk.write_text('ok')
 ve=dict(os.environ,XP_MACHINE='colab',MPLBACKEND='Agg',ENV_MIN_FREE_GB='10',ENV_PROBE_GPU='0',CUDA_VISIBLE_DEVICES='0')
 ve.pop('XP_PY',None)
 if shutil.which('uv'):ve['UV']=shutil.which('uv')
 if info['how']=='drive-cache':ve['ENV_FORCE_PROBE']='1'      # Re-run verification probe on this GPU after cache restore
 fresh=not ok()
 with open(d/'env.log','ab') as lg:
  r=subprocess.run(['bash',str(spec/'build_env.sh'),tag,str(root)],env=ve,stdout=subprocess.PIPE,stderr=lg,text=True,timeout=5400)
 out=[x for x in (r.stdout or '').splitlines() if x.startswith(('ENV_OK','ENV_FAIL','ENV_UNSUPPORTED','ENV_PROBE'))]
 if r.returncode or not out or not out[-1].startswith('ENV_OK '):
  tail=(d/'env.log').read_text(errors='replace')[-600:].replace('\n',' | ')
  raise RuntimeError('build_env.sh rc=%s %s; log tail: %s'%(r.returncode,(out[-1] if out else 'no ENV_ line'),tail))
 if fresh and info['how']!='drive-cache':info['how']='built'
 pr=[x for x in out if x.startswith('ENV_PROBE')]
 info.update(seconds=round(time.time()-t1,1),probe=pr[-1][:400] if pr else '')
 return str(E/'bin'/'python'),info
def xk_env_upload(ev,tok,d):
 import json,os,shutil,subprocess,time
 from pathlib import Path
 t1=time.time();root=Path('/content/envs');tag=ev['tag']
 try:
  if not shutil.which('zstd'):raise RuntimeError('no zstd')
  out=Path('/content/xk/_envcache')/('up-'+ev['name']);out.parent.mkdir(parents=True,exist_ok=True)
  subprocess.run('tar -C %s -cf - %s .envpack/python | zstd -T0 -3 -q -f -o %s'%(root,tag,out),shell=True,check=True)
  import requests
  size=out.stat().st_size
  r=requests.post('https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&supportsAllDrives=true',
   headers={'Authorization':'Bearer '+tok,'Content-Type':'application/json; charset=UTF-8','X-Upload-Content-Type':'application/octet-stream','X-Upload-Content-Length':str(size)},
   data=json.dumps(dict(name=ev['name'],parents=[ev['folder']])),timeout=60)
  r.raise_for_status();url=r.headers['Location'];pos=0
  with open(out,'rb') as f:
   while pos<size:
    b=f.read(64<<20);end=pos+len(b)-1
    rr=requests.put(url,headers={'Content-Range':'bytes %d-%d/%d'%(pos,end,size)},data=b,timeout=900)
    if rr.status_code not in (200,201,308):raise RuntimeError('upload http %d'%rr.status_code)
    pos=end+1
  out.unlink()
  (d/'env_upload.json').write_text(json.dumps(dict(ok=True,bytes=size,seconds=round(time.time()-t1,1))))
 except Exception as e:
  (d/'env_upload.json').write_text(json.dumps(dict(ok=False,error=type(e).__name__+': '+str(e)[:200],seconds=round(time.time()-t1,1))))
"""
KILL = r'''
import os,signal
from pathlib import Path
d=Path(__D__);(d/'cancel').touch();p=d/'job.pid'
if p.exists():
 try:os.killpg(int(p.read_text()),signal.SIGTERM)
 except ProcessLookupError:pass
'''
