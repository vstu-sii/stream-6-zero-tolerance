import unittest,json
from pathlib import Path
from verifier import verify,expression,Unsupported,equal
class VerificationTests(unittest.TestCase):
 def test_boundary_contracts(self):
  r=Path(__file__).parent;refs=json.loads((r/'boundary_references.json').read_text())
  for c in json.loads((r/'boundary_inputs.json').read_text()):
   with self.subTest(case=c['id']):
    result=verify(c['data'])
    for key,value in refs[c['id']].items():self.assertEqual(result[key],value)
 def test_generated_derivatives(self):
  for k in range(1,8):
   self.assertEqual(verify({'final_claim':True,'steps':[{'claims':[{'op':'derivative','function':f'{k}*x**2+3*x','result':f'{2*k}*x+3'}]}]})['status'],'verified_correct')
 def test_parser_rejects_execution(self):
  for text in ['x.__class__','f(x)','[x for x in [1]]','2**10000','1/0','True']:
   with self.subTest(text=text):
    with self.assertRaises((Unsupported,SyntaxError)):expression(text)
 def test_domain_preservation(self):
  with self.assertRaises(Unsupported):equal('x/x','1')
  self.assertTrue(equal('x/x','1',exclude=['0'])[0])
class RegressionTests(unittest.TestCase):
 def test_unrelated_equalities(self):
  r=verify({'final_claim':True,'steps':[{'step':10,'claims':[{'op':'equal','left':'1','right':'1'}]},{'step':20,'claims':[{'op':'equal','left':'2*x','right':'3*x'}]}]})
  self.assertEqual(r['status'],'verified_error')
  self.assertEqual(r['first_error_step'],20)
  self.assertIsNone(r['error_type'])
  self.assertEqual([s['step'] for s in r['steps']],[10,20])
 def test_claims_are_not_solution(self):
  r=verify({'final_claim':True,'steps':[{'claims':[{'op':'equal','left':'1','right':'1'}]}]})
  self.assertEqual(r['status'],'verified_correct')
  self.assertEqual(r['verification_scope'],'submitted_claims')
  self.assertEqual(r['solution_status'],'unverified')
  self.assertNotIn('Решение подтверждено',r['student_message'])
 def test_explicit_basis(self):
  for basis,left,expected in [([1,1],'2*x','arithmetic'),([1,1],'3*x',None),([9,1],'2*x',None),(None,'2*x',None)]:
   eq={'op':'equal','left':left,'right':'4*x'}
   if basis is not None:eq['basis']=basis
   r=verify({'steps':[{'claims':[{'op':'derivative','function':'x**2','result':'2*x'}]},{'claims':[eq]}]})
   self.assertEqual(r['error_type'],expected)
 def test_invalid_step_numbers(self):
  for nums in [[2,2],[3,1],[0,1]]:
   with self.assertRaises(Unsupported):verify({'steps':[{'step':n,'claims':[]} for n in nums]})
class IntegrityTests(unittest.TestCase):
 def test_data_changes_block_but_document_changes_are_audited(self):
  import tempfile,hashlib
  from run import audit_hashes,check_required
  with tempfile.TemporaryDirectory(dir=Path(__file__).parent/'__pycache__') as folder:
   root=Path(folder);data=root/'inputs.json';doc=root/'notes.md'
   data.write_bytes(b'{}');doc.write_bytes(b'old')
   required={'inputs.json':hashlib.sha256(data.read_bytes()).hexdigest()}
   historical={**required,'notes.md':hashlib.sha256(doc.read_bytes()).hexdigest()}
   doc.write_bytes(b'edited')
   self.assertEqual(check_required(root,required)['inputs.json'],'unchanged')
   self.assertEqual(audit_hashes(root,historical)['notes.md'],'changed')
   data.write_bytes(b'[]')
   with self.assertRaises(RuntimeError):check_required(root,required)
   data.unlink()
   with self.assertRaises(RuntimeError):check_required(root,required)
 def test_repository_preflight(self):
  from run import preflight
  result=preflight()
  self.assertTrue(all(v=='unchanged' for v in result['required_files'].values()))
if __name__=='__main__':unittest.main()
