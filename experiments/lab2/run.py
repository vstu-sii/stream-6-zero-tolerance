import json,time,uuid,platform,hashlib,csv
from pathlib import Path
from datetime import datetime,timezone
import sympy,mpmath
from verifier import verify
ROOT=Path(__file__).resolve().parent
REPO=ROOT.parent.parent
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,o):p.write_text(json.dumps(o,ensure_ascii=False,indent=2),encoding='utf-8')
def audit_hashes(repo, hashes):
 return {name: ('missing' if not (repo/name).is_file() else
                'unchanged' if hashlib.sha256((repo/name).read_bytes()).hexdigest()==digest else 'changed')
         for name,digest in hashes.items()}

def check_required(repo, hashes):
 audit=audit_hashes(repo,hashes)
 failures=[name for name,state in audit.items() if state!='unchanged']
 if failures:raise RuntimeError('Experimental files differ or are missing: '+', '.join(failures))
 return audit

def preflight():
 historical=load(ROOT/'protected_hashes.json')
 # The immutable v2 manifest pins inputs independently of later documentation edits.
 baseline=load(ROOT/'runs/20261104T223634Z_ed1cd9/manifest.json')
 required={name:digest for name,digest in historical.items()
           if name.startswith('experiments/lab1/') and not name.endswith('.md')}
 for name in ['inputs.json','references.json','boundary_inputs.json','boundary_references.json','source_cases.json','requirements.txt']:
  required['experiments/lab2/'+name]=baseline['files'][name]
 check_required(REPO,required)
 versions={'sympy':sympy.__version__,'mpmath':mpmath.__version__}
 for name,version in versions.items():
  if version!=baseline[name]:raise RuntimeError('Required '+name+' version: '+baseline[name])
 if platform.python_version_tuple()[:2]!=tuple(baseline['python'].split('.')[:2]):
  raise RuntimeError('Required Python major/minor: '+baseline['python'])
 return {'required_files':audit_hashes(REPO,required),
         'historical_audit':audit_hashes(REPO,historical),
         'historical_audit_policy':'Informational; documentation changes do not block execution',
         'required_versions':versions}

def run():
 integrity=preflight()
 folder=ROOT/'runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:6]);folder.mkdir(parents=True)
 records=[]
 for group,file,ref in [('lab1','inputs.json','references.json'),('boundary','boundary_inputs.json','boundary_references.json')]:
  refs=load(ROOT/ref)
  for item in load(ROOT/file):
   start=time.perf_counter()
   try:result=verify(item['data']);error=None
   except Exception as exc:result={'status':'unverified','first_error_step':None,'coverage':0,'steps':[]};error=type(exc).__name__+': '+str(exc)
   elapsed=time.perf_counter()-start;expected=refs[item['id']]
   records.append(dict(group=group,id=item['id'],result=result,seconds=elapsed,error=error,expected=expected,status_matches=result['status']==expected['status'],first_step_matches=result['first_error_step']==expected['first_error_step']))
   save(folder/'results.json',records)
 baseline=load(REPO/'experiments/lab1/results/evaluated.json');summary={}
 for v in 'ABC':
  rows=[r for r in baseline if r['variant']==v]
  summary[v]={'n':len(rows),'false_alarms':sum(r['predicted_type']!='none' for r in rows if r['expected_type']=='none'),'arithmetic_classified':sum(r['error_type_correct'] for r in rows if r['expected_type']=='arithmetic'),'first_step_correct':sum(r['first_error_correct'] for r in rows),'seconds':sum(r['wall_seconds'] for r in rows)}
 save(folder/'baseline_summary.json',summary)
 save(folder/'manifest.json',{'python':platform.python_version(),'sympy':sympy.__version__,'mpmath':mpmath.__version__,'platform':platform.platform(),'llm_calls':0,'protected_files_unchanged':all(v=='unchanged' for v in integrity['historical_audit'].values()),'integrity':integrity,'timing':'single sequential execution per case, excludes import, manual transcription and file IO','files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.iterdir() if p.is_file()},'baseline_files':{str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [REPO/'experiments/lab1/results/evaluated.json',REPO/'experiments/lab1/evaluation.json',REPO/'experiments/lab1/results/comparison.csv']}})
 print(folder.name)
 for row in records:print(row['id'],row['result']['status'],row['result']['first_error_step'],row['result'].get('error_type'),row['result']['coverage'],round(row['seconds']*1000,3))
 return folder
if __name__=='__main__':run()
