import ast
import sympy as S
X=S.Symbol('x',real=True)
class Unsupported(ValueError): pass

def expression(text):
    if not isinstance(text,str) or len(text)>300: raise Unsupported('expression length/type')
    tree=ast.parse(text,mode='eval')
    if sum(isinstance(n,ast.Pow) for n in ast.walk(tree))>2: raise Unsupported('power complexity')
    if len(list(ast.walk(tree)))>100: raise Unsupported('expression complexity')
    excluded=set()
    def build(n):
        if isinstance(n,ast.Constant) and type(n.value) is int and abs(n.value)<=10000:return S.Integer(n.value)
        if isinstance(n,ast.Name) and n.id=='x':return X
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.USub,ast.UAdd)):
            a=build(n.operand);return -a if isinstance(n.op,ast.USub) else a
        if isinstance(n,ast.BinOp):
            a,b=build(n.left),build(n.right)
            if isinstance(n.op,ast.Add):return a+b
            if isinstance(n.op,ast.Sub):return a-b
            if isinstance(n.op,ast.Mult):return a*b
            if isinstance(n.op,ast.Div):
                restrict(b);return a/b
            if isinstance(n.op,ast.Pow) and b.is_Integer and -3<=b<=6:
                if b<0:restrict(a)
                return a**b
        raise Unsupported('only bounded rational arithmetic and x supported')
    def restrict(v):
        roots=S.solveset(v,X,domain=S.S.Reals)
        if not isinstance(roots,S.FiniteSet) and roots!=S.EmptySet:raise Unsupported('undefined or unsupported denominator')
        excluded.update(roots)
    value=build(tree.body)
    if value.has(S.zoo,S.nan,S.oo,-S.oo):raise Unsupported('undefined expression')
    return value,excluded

def equal(a,b,exclude=()):
    a,da=expression(a);b,db=expression(b)
    declared={expression(str(v))[0] for v in exclude}
    if (da|declared)!=(db|declared):raise Unsupported('domains differ; missing exclusions')
    delta=S.cancel(a-b)
    return delta==0, 'rational identity' if delta==0 else 'nonzero rational difference: '+str(delta)

def matrix(a):
    if not isinstance(a,list) or not a or len(a)>4 or any(not isinstance(r,list) or len(r)!=len(a[0]) for r in a) or not 1<=len(a[0])<=4:raise Unsupported('matrix shape')
    vals=[[expression(str(v)) for v in row] for row in a]
    if any(v.free_symbols or d for row in vals for v,d in row):raise Unsupported('numeric matrices only')
    return S.Matrix([[v for v,d in row] for row in vals])

def claim(c):
    op=c['op']
    if op=='equal':return equal(c['left'],c['right'],c.get('exclude',[]))
    if op=='derivative':
        f,domain=expression(c['function']);r,rd=expression(c['result'])
        if domain!=rd:raise Unsupported('derivative domain mismatch')
        delta=S.cancel(S.diff(f,X)-r);return delta==0,'symbolic derivative difference: '+str(delta)
    if op=='zero_form':
        a,_=expression(c['numerator']);b,_=expression(c['denominator']);point,_=expression(c['point'])
        if point.free_symbols:raise Unsupported('nonconstant point')
        ok=a.subs(X,point)==0 and b.subs(X,point)==0
        return bool(ok),'direct substitution into numerator and denominator'
    if op=='limit':
        f,_=expression(c['function']);point,_=expression(c['point']);r,rd=expression(c['result'])
        if point.free_symbols or r.free_symbols or rd:raise Unsupported('constant finite limit required')
        l=S.limit(f,X,point,dir='-');right=S.limit(f,X,point,dir='+')
        if l!=right or l.is_finite is not True:raise Unsupported('two-sided finite limit unavailable')
        return l==r,'two-sided rational limit difference: '+str(l-r)
    if op in ('product','row','cell'):
        a,b=matrix(c['a']),matrix(c['b'])
        if a.cols!=b.rows:raise Unsupported('incompatible matrix dimensions')
        actual=a*b
        if op=='product':given=matrix(c['result']);target=actual
        elif op=='row':
            i=c['row']
            if type(i) is not int or not 1<=i<=a.rows:raise Unsupported('row index')
            target=actual[i-1:i,:];given=matrix([c['result']])
        else:
            i,j=c['cell']
            if not(1<=i<=a.rows and 1<=j<=b.cols):raise Unsupported('cell index')
            target=S.Matrix([[actual[i-1,j-1]]]);given=matrix([[c['result']]])
        if given.shape!=target.shape:return False,'result dimensions differ'
        return given==target,'exact matrix product comparison'
    raise Unsupported('unsupported natural-language rule or operation')

def verify(data):
    # No IDs, references or expected verdicts are accepted by this interface.
    steps=data['steps'];out=[];prior=True;first=None;errors=[];category=None;verified_operations={}
    numbers=[step.get('step',pos) for pos,step in enumerate(steps,1)]
    if any(type(n) is not int or n<1 for n in numbers) or numbers!=sorted(set(numbers)):
        raise Unsupported('step numbers must be positive, unique and increasing')
    for i,step in zip(numbers,steps):
        results=[]
        for claim_number,c in enumerate(step['claims'],1):
            try:
                ok,reason=claim(c)
                basis=c.get('basis',[])
                basis_result=verified_operations.get(tuple(basis)) if isinstance(basis,list) and len(basis)==2 and all(type(v) is int for v in basis) else None
                arithmetic_basis=bool(c['op']=='equal' and basis_result is not None and c['left']==basis_result)
                if ok and c['op'] in ('derivative','limit','cell'):
                    verified_operations[(i,claim_number)]=c['result']
                results.append({'status':'verified_correct' if ok else 'verified_error','reason':reason,'op':c['op'],'arithmetic_basis':arithmetic_basis})
            except (Unsupported,S.PolynomialError,NotImplementedError,ValueError,TypeError,KeyError,SyntaxError) as e:
                results.append({'status':'unverified','reason':str(e)})
        state='verified_error' if any(r['status']=='verified_error' for r in results) else 'verified_correct' if results and all(r['status']=='verified_correct' for r in results) else 'unverified'
        if state=='verified_error':
            errors.append(i)
            if prior and first is None:
                first=i
                # Explicit link to a verified operation and its exact result expression is required.
                for j,res in enumerate(results):
                    if res['status']=='verified_error' and res.get('op')=='equal' and res.get('arithmetic_basis',False) and all(z['status']=='verified_correct' for z in results[:j]):category='arithmetic'
        out.append({'step':i,'status':state,'checks':results});prior=prior and state=='verified_correct'
    complete=bool(out) and all(x['status']=='verified_correct' for x in out) and data.get('final_claim',False)
    status='verified_error' if errors else 'verified_correct' if complete else 'unverified'
    message='Записанные утверждения проверены. Их связь с исходной задачей и полнота решения не проверены.' if status=='verified_correct' else ('Проверьте вычисление в шаге '+str(first)+'.' if first and category=='arithmetic' else 'Обнаружено математическое расхождение в шаге '+str(errors[0])+'. Предыдущие шаги могли быть проверены не полностью.') if errors else 'Полная проверка недоступна: требуется уточнение или поддерживаемая запись.'
    return {'method_version':'2','verification_scope':'submitted_claims','solution_status':'unverified','status':status,'first_error_step':first,'detected_error_steps':errors,'error_type':category if errors else 'none' if complete else None,'coverage':sum(x['status']!='unverified' for x in out)/len(out) if out else 0,'steps':out,'student_message':message,'llm_calls':0}
