"""Deterministic witness catalogue for the bundled academic simulation profile.

Attributes are ordinary domain values, never rule ids or target-match flags.
The generated population is shared by every baseline and frozen before splitting.
"""
from copy import deepcopy
from .json_semantics import canonical


SUBJECT = dict(role="student", department="engineering", teaches=["course0"], taking=["course0"],
               completed=["course0"], exams_taken=["exam0"], tuition_debt=0, registered_credits=0,
               registered_slots=["slot9"], registered_courses=["course0"], project_count=0,
               preferred_instructor_count=0, retired=False, teaching_hours=0)
OBJECT = dict(type="material", system="lms", department="engineering", course="course0", exam="exam0",
              owner="nobody", status="open", prerequisites=["course0"], schedule=["slot0"],
              enrolled=0, capacity=30, suggested=True, uploader_role="instructor", registration_status="registered",
              valid=False, finance_approved=False, numbered=False, exported=False, contract_number="demo-contract",
              approval_status="rejected", approver="directors", lecturer_hours=0,
              revised_by_academic_head=False, revision_reason="demo-reason", instructor_count=1,
              start_minute=420, end_minute=1045)
ENVIRONMENT = dict(activated=True, chair_approved=True, testing_approved=True, director_approved=True,
                   tuition_limit=100, credit_limit=20, teaching_limit=280)


def predicates(expr, negate=False):
    if 'all' in expr or 'any' in expr:
        for child in expr.get('all',expr.get('any',[])):
            yield from predicates(child,negate)
    elif 'not' in expr:
        yield from predicates(expr['not'],not negate)
    else:
        yield expr,negate


def build_academic_catalogue(rules):
    subjects, objects, seen_s, seen_o = {}, {}, {}, {}
    def intern(data, table, seen, prefix, replica):
        key=canonical([data,replica])
        if key not in seen:
            identity=f'{prefix}{len(table):04d}'
            seen[key]=identity;table[identity]=dict(data,id=identity)
        return seen[key]
    for rule in rules:
        atoms=list(predicates(rule['condition']))
        for variant in range(max([2]+[len(a.get('values',[])) for a,n in atoms])):
            for replica in range(2):
                s,o=deepcopy(SUBJECT),deepcopy(OBJECT)
                refs=[]
                for a,negative in atoms:
                    scope,field=a['attribute'].split('.',1)
                    if scope=='environment': continue
                    data=s if scope=='subject' else o
                    if a.get('attribute_ref'):
                        refs.append((a,negative));continue
                    vals=a.get('values',[]);op=a['operator']
                    if op in ('IN','EQUALS') and not negative: data[field]=vals[variant%len(vals)]
                    elif op=='NOT_IN' or negative: data[field]='other_department' if field=='department' else 'other'
                    elif op=='EXISTS': data[field]='demo-value' if vals[0] else None
                    else:
                        threshold=vals[0]
                        data[field]=threshold+(1 if op=='GREATER_THAN' else -1 if op=='LESS_THAN' else 0)
                # Resolve references with stable domain values; ownership is bound after interning.
                for a,negative in refs:
                    ls,lf=a['attribute'].split('.',1);rs,rf=a['attribute_ref'].split('.',1)
                    left=s if ls=='subject' else o
                    right=s if rs=='subject' else o if rs=='object' else ENVIRONMENT
                    if rf=='id': continue
                    value=right[rf];op=a['operator']
                    if op=='EQUALS': left[lf]=deepcopy(value)
                    elif op in ('IN','SUBSET'):
                        chosen=value[0] if not negative else 'unpassed-course'
                        left[lf]=[chosen] if op=='SUBSET' or isinstance(left.get(lf),list) else chosen
                    elif op.startswith(('LESS_','GREATER_')):
                        left[lf]=value+(1 if op=='GREATER_THAN' else -1 if op=='LESS_THAN' else 0)
                # Integrity assumptions define valid population members, not granted permissions.
                if o['valid']: o['finance_approved']=True
                sid=intern(s,subjects,seen_s,'s',replica)
                for a,negative in refs:
                    if a['attribute_ref']=='subject.id':
                        o[a['attribute'].split('.',1)[1]]=sid
                intern(o,objects,seen_o,'o',replica)
    # Ordinary boundary populations, independent of the later target split.
    for role in ['student','visiting_lecturer']:
        for field,values in ([('tuition_debt',[99,100,101]),('registered_credits',[19,20,21]),
                               ('project_count',[0,1,2]),('preferred_instructor_count',[2,3,4])]
                              if role=='student' else [('teaching_hours',[279,280,281,559,560,561])]):
            for value in values:
                s=deepcopy(SUBJECT);s.update(role=role);s[field]=value
                intern(s,subjects,seen_s,'s',0)
    # Include positive witnesses for constraints that do not create access grants.
    for resource_type in ('class_schedule','teaching_schedule','project'):
        resource=deepcopy(OBJECT)
        resource.update(type=resource_type,system='ais')
        intern(resource,objects,seen_o,'o',0)
    resource=deepcopy(OBJECT)
    resource.update(type='transcript',system='ais',revised_by_academic_head=True,
                    revision_reason='Recorded simulation revision')
    intern(resource,objects,seen_o,'o',0)
    # Contexts are separate pipeline instances, never mixed graph edges.
    contexts=[]
    for name,active,chair,testing,director in [
        ('approved',True,True,True,True),('inactive',False,False,False,False),
        ('chair_only',True,True,False,False),('testing_only',True,False,True,False)]:
        env=dict(ENVIRONMENT,activated=active,chair_approved=chair,testing_approved=testing,director_approved=director)
        contexts.append(dict(id=name,attributes=env))
    return dict(format='json-mining-catalogue-v1',provenance='synthetic_domain_witnesses',
                assumptions={'tuition_limit':100,'credit_limit':20,'teaching_limit':280,
                             'notice':'Illustrative values, not asserted institutional limits.'},
                subjects=subjects,objects=objects,contexts=contexts)
