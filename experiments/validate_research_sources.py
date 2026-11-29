"""Census every source and compare ACL semantics with independent author code."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.research.parser import parse
from src.research.evaluate import Evaluator, metrics
from src.research.baselines import author_permissions
from src.research.io import prepare_source


def entries():
    return [e for name in ['registry.json', 'research_registry.json']
            for e in json.loads((ROOT/'datasets/benchmark_sources'/name).read_text())['datasets']]


def semantic_fingerprint():
    h=hashlib.sha256()
    for name in ['model.py','parser.py','evaluate.py','io.py']:
        h.update((ROOT/'src/research'/name).read_bytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, default=ROOT/'outputs/research/source_validation')
    ap.add_argument('--ids', nargs='*')
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    rows = [];code=semantic_fingerprint()
    for entry in entries():
        if args.ids and entry['id'] not in args.ids: continue
        folder = args.output/entry['id']; report = folder/'validation.json'
        if args.resume and report.exists():
            previous = json.loads(report.read_text())
            if previous.get('status') == 'validated' and previous['sha256'] == entry['sha256'] and previous.get('semantic_sha256')==code:
                rows.append(previous); continue
        row = dict(entry, status='failed',semantic_sha256=code)
        try:
            path = ROOT/entry['path']
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
                raise ValueError('raw source changed after acquisition')
            dataset = parse(path, allow_source_repairs=True)
            evaluator = Evaluator(dataset.catalogue)
            truth = evaluator.policy(dataset.reference_rules)
            canonical = prepare_source(dataset, path, folder)
            parsed_derivative = parse(canonical)
            derived = Evaluator(parsed_derivative.catalogue).policy(parsed_derivative.reference_rules)
            if truth != derived: raise ValueError('canonicalization changed authorization semantics')
            author, process = author_permissions(canonical, dataset.catalogue.language, folder/'author')
            author_bits = evaluator.permission_bits(author)
            agreement = metrics(author_bits, truth)
            if agreement['fp'] or agreement['fn']:
                raise ValueError(f'author evaluator disagrees: {agreement}')
            row.update(status='validated', language=dataset.catalogue.language,
                       users=len(dataset.catalogue.users), resources=len(dataset.catalogue.resources),
                       nodes=len(dataset.catalogue.nodes), rules=len(dataset.reference_rules),
                       universe=evaluator.n, permissions=truth.bit_count(),
                       wsc=sum(r.wsc for r in dataset.reference_rules), repairs=dataset.repairs,
                       independent_author_agreement=agreement, author_process=process)
        except Exception as exc:
            row.update(error=f'{type(exc).__name__}: {exc}')
        folder.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(row, indent=2)+'\n')
        rows.append(row)
        (args.output/'validation.json').write_text(json.dumps(rows, indent=2)+'\n')
        print(entry['id'], row['status'], row.get('permissions', row.get('error')), flush=True)
    failures = sum(r['status'] != 'validated' for r in rows)
    print(f'Validated {len(rows)-failures}/{len(rows)} sources; {failures} failures', flush=True)
    return bool(failures)


if __name__ == '__main__':
    raise SystemExit(main())
