"""Author an explicit, source-bound interpretation of the 100-row academic example.

This is an explicitly authored example profile, not an NLP translator. All repairs,
interpretations and synthetic parameter values are exported for examination.
"""
from pathlib import Path
import sys
import json
from copy import deepcopy
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.incremental.json_semantics import digest, canonical
from src.incremental.json_catalogue import build_academic_catalogue


def atom(path, values=None, op="IN", ref=None):
    return dict(attribute=path, operator=op, values=[] if ref else (values if isinstance(values, list) else [values]), attribute_ref=ref)


def build_profile(rows):
    rules, extras = {}, {}
    def add(i, role, actions, obj, system="lms", *conditions, effect="Permit", department=None, exclude=()):
        body = []
        if role: body.append(atom("subject.role", role.split("|")))
        if department: body.append(atom("subject.department", department.split("|")))
        if obj: body.append(atom("object.type", obj.split("|")))
        if system: body.append(atom("object.system", system.split("|")))
        body.extend(deepcopy(conditions))
        rules[i] = dict(id=i, effect=effect, actions=actions.split("|"), condition={"all":body}, exclude=list(exclude))
    eq = lambda a,b: atom(a, op="EQUALS", ref=b)
    own = eq("object.owner", "subject.id")
    dept = eq("object.department", "subject.department")
    teaches = atom("object.course", op="IN", ref="subject.teaches")
    taking = atom("object.course", op="IN", ref="subject.taking")
    taken = atom("object.course", op="IN", ref="subject.completed")
    num = lambda path,op,n: atom(path,n,op)
    flag = lambda path,v=True: atom(path,v,"EQUALS")
    add(1,"student","view","final_grade","ais",own,taken)
    add(2,"student","view","score","lms",own,atom("object.exam",op="IN",ref="subject.exams_taken"))
    add(3,"lecturer","view","score","lms",teaches)
    for i,d in [(4,"testing"),(5,"academic")]: add(i,None,"view","score",department=d)
    add(6,"lecturer","add|view","score","lms",teaches)
    # Preserve action-object pairing instead of granting update/assign to both types.
    add(7,"lecturer","update|assign","score|final_grade","lms",teaches,
        flag("environment.chair_approved"),flag("environment.testing_approved"))
    rules[7]["action_conditions"] = {"update":atom("object.type","score"),"assign":atom("object.type","final_grade")}
    for i,role in [(8,"coordinator"),(9,"chair")]: add(i,role,"view","score","lms",dept)
    add(10,None,"modify","final_grade","ais",flag("environment.testing_approved"),department="testing")
    add(11,"student","view","roster","lms",taking)
    add(12,"lecturer","view|download","roster","lms",teaches)
    for i,role in [(13,"coordinator"),(14,"chair")]: add(i,role,"view|download","roster","ais|lms",dept)
    for i,a in [(15,"view|modify"),(16,"upload|download"),(17,"delete")]: add(i,None,a,"roster","ais|lms",department="academic")
    add(18,"student","view|download","transcript","ais",own)
    add(19,"chair","view|download","transcript","ais",dept)
    for i,d in [(20,"academic"),(21,"testing")]: add(i,None,"view|download","transcript","ais",department=d)
    add(22,"academic_head","modify","transcript","ais",flag("environment.director_approved"))
    extras[23] = dict(kind="obligation", when={"all":[atom("object.type","transcript"),flag("object.revised_by_academic_head")]}, require=atom("object.revision_reason",True,"EXISTS"))
    add(24,"applicant","check","application","ais",own)
    add(25,None,"view|update","application","ais",department="academic")
    add(26,"applicant","modify","application","ais")
    add(27,"applicant","upload|download","application","ais")
    add(28,"applicant","delete","application","ais",atom("object.status","pending"))
    for i,a in [(29,"create|view"),(30,"modify|delete"),(31,"upload|download")]: add(i,"lecturer",a,"exam","lms",teaches)
    for i,role,a in [(32,"coordinator","view|download"),(33,"chair","view|assess"),(34,"chair","upload|download")]: add(i,role,a,"exam","lms",dept)
    for i,role,a in [(35,"academic_head","view|assess"),(36,"academic_head","download"),(37,"testing_head","view|assess"),(38,"testing_head","download")]: add(i,role,a,"exam")
    for i,a in [(39,"create|view"),(40,"upload|download"),(41,"modify|delete")]: add(i,"lecturer",a,"material","lms",teaches)
    for i,a in [(42,"view|download"),(43,"comment")]: add(i,"student",a,"material","lms",taking)
    for i,role,a in [(44,"coordinator","view|download"),(45,"chair","view|assess"),(46,"chair","upload|download")]: add(i,role,a,"material","lms",dept)
    for i,role,a in [(47,"academic_head","view|assess"),(48,"academic_head","download"),(49,"testing_head","view|assess"),(50,"testing_head","download")]: add(i,role,a,"material")
    for i,a in [(51,"create|view"),(52,"modify|delete")]: add(i,None,a,"offering","ais",department="academic")
    add(53,"lecturer","view|comment","offering","ais",teaches)
    add(54,"lecturer","accept|deny","offering","ais",teaches)
    add(55,"coordinator|chair","view|comment","offering","ais")
    add(56,"student","register","course","registration",atom("subject.tuition_debt",op="GREATER_THAN",ref="environment.tuition_limit"),effect="Deny")
    add(57,"student","register","course","registration",atom("subject.registered_credits",op="GREATER_THAN",ref="environment.credit_limit"),effect="Deny")
    add(58,"student","register","course","registration",{"not":atom("object.prerequisites",op="SUBSET",ref="subject.completed")},effect="Deny")
    add(59,"student","register","course","registration",atom("object.schedule",op="IN",ref="subject.registered_slots"),effect="Deny")
    add(60,"student","register","course","registration",atom("object.status","open"),exclude=[56,57,58,59,61,62,66])
    add(61,"student","register","course","registration",atom("object.status","closed"),effect="Deny")
    add(62,"student","register","course","registration",atom("object.enrolled",op="GREATER_THAN_OR_EQUAL",ref="object.capacity"),effect="Deny")
    add(63,"student","cancel","course","registration",atom("object.course",op="IN",ref="subject.registered_courses"),exclude=[64])
    add(64,"student","cancel","course","registration",atom("object.status","closed"),effect="Deny")
    add(65,"student","view","course","registration",atom("object.course",op="IN",ref="subject.registered_courses"))
    add(66,"student","register","course","registration",flag("environment.activated",False),effect="Deny")
    add(67,None,"view","registration_result","registration",department="academic")
    for i,typ in [(68,"class_schedule"),(69,"teaching_schedule")]:
        extras[i]=dict(kind="integrity",when={"all":[atom("object.type",typ),atom("object.system","ais")]},require={"all":[num("object.start_minute","GREATER_THAN_OR_EQUAL",420),num("object.end_minute","LESS_THAN_OR_EQUAL",1045),atom("object.start_minute",op="LESS_THAN_OR_EQUAL",ref="object.end_minute")]})
    for i,role in [(70,"chair"),(71,"coordinator")]: add(i,role,"view","registration_result","ais",dept)
    add(72,"student","retake","course","registration")
    add(73,"coordinator|instructor","upload|view","project_topic","lms",flag("object.suggested"))
    add(74,"student","register","project_topic","lms",flag("environment.activated"),exclude=[86])
    extras[75]=dict(kind="integrity",when=atom("object.type","project"),require=num("object.instructor_count","LESS_THAN_OR_EQUAL",2))
    add(76,"student","register","project_topic","lms",flag("object.suggested"),atom("object.uploader_role","instructor"),num("subject.project_count","LESS_THAN",1),flag("environment.activated"))
    # Row 76 places a limit on the broader grant in row 74; encode it explicitly.
    rules[74]["condition"]["all"].extend([num("subject.project_count","LESS_THAN",1),flag("object.suggested"),atom("object.uploader_role","instructor")])
    add(77,"student","register","preferred_instructor","lms",num("subject.preferred_instructor_count","LESS_THAN",3))
    add(78,"instructor","accept|deny","project_application")
    add(79,"student","view","project_topic","lms",atom("object.uploader_role","instructor"))
    add(80,"chair","view","project_topic","lms",dept)
    add(81,None,"view","project_topic","lms",department="academic")
    for i,status in [(82,"registered"),(83,"not_registered")]: add(i,"coordinator|chair","view","project_student_list","lms",dept,atom("object.registration_status",status))
    for i,a in [(84,"modify"),(85,"delete")]: add(i,"instructor",a,"project_topic","lms",flag("object.suggested"),own)
    add(86,"student","register","project_topic","lms",flag("environment.activated",False),effect="Deny")
    add(87,None,"view","agreement","visiting",department="academic|finance")
    add(88,None,"number","agreement","visiting",atom("subject.department",["academic"],"NOT_IN"),effect="Deny")
    # Entire export and department-scoped export are different actions in this fixture.
    add(89,None,"export_entire","agreement","visiting",atom("subject.department",["academic","finance"],"NOT_IN"),effect="Deny")
    add(90,"coordinator|chair","view","agreement","visiting")
    add(91,"coordinator","export","agreement","visiting",dept)
    extras[92]=dict(kind="integrity",when={"all":[atom("object.type","agreement"),flag("object.valid")]},require=flag("object.finance_approved"))
    add(93,None,"issue","agreement","visiting",flag("object.numbered"),flag("object.valid"),flag("object.exported"))
    add(94,None,"approve","visiting_class","visiting",atom("object.lecturer_hours",op="LESS_THAN_OR_EQUAL",ref="environment.teaching_limit"),department="finance")
    for i,retired,limit in [(95,False,280),(96,True,560)]: add(i,"visiting_lecturer","teach",None,None,flag("subject.retired",retired),num("subject.teaching_hours","GREATER_THAN",limit),effect="Deny")
    add(97,"coordinator","modify","agreement","visiting",atom("object.approval_status","approved"),atom("object.approver",["academic","finance"]),effect="Deny")
    add(98,"coordinator","modify","agreement","visiting",atom("object.approval_status","rejected"),atom("object.approver","directors"))
    extras[99]=dict(kind="integrity",when={"all":[atom("object.type","agreement"),atom("object.system","visiting"),flag("object.valid")]},require=atom("object.contract_number",True,"EXISTS"))
    add(100,"visiting_lecturer","view","agreement","visiting",atom("object.status","issued"),own)
    notes = {
        7:"Preserve update(score)/assign(final_grade) pairing and two independent approvals.",
        23:"Post-update obligation; revision_reason is post-state evidence, not an invented grant.",
        42:"Correct learn to download from source sentence; encode enrolled-course relation.",
        56:"Tuition threshold is an explicit synthetic configuration parameter.",
        57:"Replace prose IN threshold with numeric comparison to configured credit_limit.",
        60:"Explicit exceptions reference the named registration prohibitions 56-62 and 66; no implicit combining priority.",
        63:"Explicit exception 64 restricts cancellation of closed courses.",
        74:"Reconcile broad activation requirement with topic/count restriction in 76; not an independent unlimited grant.",
        75:"State invariant <=2 instructors, not permission assign_instructor with <2.",
        77:"Pre-update count <3 models adding one preferred instructor.",
        88:"Restore NOT_IN academic department from source negation.",
        89:"Restore negation; export_entire denotes entire-agreement export, distinct from department-scoped export in 91.",
        94:"Hours belong to the lecturer attached to the class; threshold supplied by explicit simulation config.",
        99:"Integrity constraint; no action synthesized.",
    }
    audit=[]
    for row in rows:
        i=row['id']; kind='authorization' if i in rules else extras[i]['kind']
        replacement=rules[i] if i in rules else {k:v for k,v in extras[i].items() if k!='kind'}
        audit.append(dict(id=i,raw_sha256=digest(row),kind=kind,replacement=replacement,
            reason=notes.get(i,"Source-specific interpretation: canonical role/resource/action vocabulary, explicit system and relational scope; see source sentence and replacement.")))
    return dict(format="json-mining-repairs-v1",source_sha256=digest(rows),rows=audit,
        interpretation_status="simulation_profile_not_business_certification",
        assumptions=["Unqualified course lecturer operations refer to courses taught by that lecturer.",
                     "Ordinary roles use explicit canonical names; generic users have no role restriction.",
                     "Details/status/rosters denote the relevant resource view, not separate incompatible types.",
                     "export_entire and department-scoped export are distinct actions (rows 89 and 91).",
                     "Rows 23,68,69,75,92,99 are obligations/integrity constraints.",
                     "One registration operation adds one topic or one preferred instructor."])


def main():
    folder=ROOT/'docs/examples/json_mining'
    rows=json.loads((folder/'source.json').read_text())
    manifest=build_profile(rows)
    (folder/'repairs.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    rules=[r['replacement'] for r in manifest['rows'] if r['kind']=='authorization']
    catalogue=build_academic_catalogue(rules)
    catalogue['actions']=sorted({a for r in rules for a in r['actions']})
    (folder/'catalogue.json').write_text(json.dumps(catalogue,ensure_ascii=False,indent=2)+'\n')
    print(f"Wrote explicit audit for {len(manifest['rows'])} rows")

if __name__=='__main__': main()
