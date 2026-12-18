"""Exhaustive grammar diagnostic on fixed Boolean fixtures, not benchmark claims."""
import itertools
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.run_recovery_wsc import OUT
from src.research.model import Atom
from src.research.recovery_wsc import exhaustive_candidates,witness_candidates,optimal_cover,union,complexity
from src.research.failure_guided_synthesis import enumerate_failure_rules,DEFAULTS
from src.research.population_generator_v1 import write_json,digest
from src.research.log_adapter import file_hash


def main():
    x=np.array(list(itertools.product([0,1],repeat=6)),dtype=np.uint8)
    atoms=tuple(Atom('subject' if j%2==0 else 'resource',f'flag{j}','in',(True,)) for j in range(6))
    guards=(Atom('subject','__type__','isa',('User',)),Atom('resource','__type__','isa',('Document',)))
    fixtures={'two_short_bodies':((x[:,0]&x[:,1])|(x[:,2]&(1-x[:,3]))),
              'requires_six_literals':x.prod(axis=1),'parity':x.sum(axis=1)%2}
    receipts=[]
    for name,y in fixtures.items():
        y=y.astype(np.uint8)
        for body in [3,6]:
            exact=exhaustive_candidates(atoms,x,y,guards,'read',body)
            cfg=dict(DEFAULTS,max_body=body,max_expansions=100000,max_candidates=6000)
            old,old_trace=enumerate_failure_rules(atoms,x,y,guards,'read',cfg)
            new,new_trace=witness_candidates(atoms,x,y,guards,'read',x,max_body=body)
            rules,cover=optimal_cover(exact,None,seconds=5)
            receipts.append(dict(fixture=name,rows=len(y),atoms=len(atoms),body=body,permits=int(y.sum()),
                complete_grammar_candidates=len(exact),exact_candidate_union=union(exact).bit_count(),
                exact_candidate_sha256=digest([(r.key,str(m)) for r,m in exact]),
                old_candidate_union=union(old).bit_count(),new_candidate_union=union(new).bit_count(),
                old_trace=old_trace,new_trace=new_trace,cover=cover,complexity=complexity(rules),
                grammar_certificate='all consistent conjunctions over these six Boolean atoms and their negations, including empty body, at this depth',
                optimality_scope='entire bounded fixture grammar' if cover['optimal'] else 'feasible cover of exhaustively enumerated fixture grammar'))
    write_json(OUT/'small_grammar_diagnostic.json',dict(fixture_kind='synthetic Boolean sanity checks; not new populations or journal evidence',
        script_sha256=file_hash(Path(__file__)),results=receipts))
    lines=['# Chứng nhận grammar trên bài toán nhỏ','',
        'Sáu bài toán Boolean cố định (ba hàm nhãn × body 3/6), mỗi bài có 64 request và sáu atom. Vét cạn mọi conjunction hợp lệ, kể cả phủ định. Đây là chẩn đoán tính đúng và giới hạn grammar; không phải kết quả trên eWorkforce/e-doc.',
        '', '| Fixture | Body | PERMIT | Trần grammar (TP) | Tìm kiếm cũ | Tìm kiếm mới | WSC tối thiểu | Tối ưu đã chứng minh |',
        '|---|---:|---:|---:|---:|---:|---:|---|']
    for r in receipts:lines.append(f'| {r["fixture"]} | {r["body"]} | {r["permits"]} | {r["exact_candidate_union"]} | {r["old_candidate_union"]} | {r["new_candidate_union"]} | {r["complexity"]["wsc"]} | {r["cover"]["optimal"]} |')
    lines+=['','Chứng nhận chỉ áp dụng cho grammar fixture đã vét cạn. Trên benchmark lớn, các cận số lần mở rộng và số ứng viên vẫn ngăn chứng nhận đầy đủ grammar.']
    text='\n'.join(lines)+'\n';(OUT/'small_grammar_report.md').write_text(text)
    (ROOT/'docs/REBAC_SMALL_GRAMMAR_RESULTS_2026-10-10.md').write_text(text)
    print(json.dumps(dict(fixtures=len(receipts),all_cover_optimal=all(r['cover']['optimal'] for r in receipts))))


if __name__=='__main__':main()
