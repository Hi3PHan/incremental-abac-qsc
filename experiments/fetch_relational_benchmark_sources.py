"""Pin public ABAC-Lab and Xu-Stoller datasets without replacing local data."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
COMMIT = '3539fc9cc153f6084f9590f0aa08dca00d105fe2'
AUTHOR_URL = 'https://www3.cs.stonybrook.edu/~stoller/software/ABAC-Mining.zip'
AUTHOR_SHA = '5da1e61877585720a3276605517117a74546577f47fb82ecd026e0f7a47fd106'
DEST = ROOT/'datasets/benchmark_sources'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fetch(url):
    with urlopen(Request(url, headers={'User-Agent': 'policy-mining-research'}), timeout=30) as response:
        data = response.read(60*1024*1024+1)
    if len(data) > 60*1024*1024:
        raise ValueError('Source exceeds 60 MiB; no partial artifact is saved')
    return data


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() != data:
        raise ValueError(f'Refusing to replace a different source: {path}')
    path.write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', type=Path, default=Path('/tmp/relational_benchmark_sources'))
    args = parser.parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    archive = args.cache_dir/'ABAC-Mining.zip'
    if not archive.exists():
        save(archive, fetch(AUTHOR_URL))
    if sha(archive.read_bytes()) != AUTHOR_SHA:
        raise ValueError('Author archive differs from the pinned hash; audit before accepting a new version')
    entries = []
    # Mandatory historical datasets remain byte-for-byte intact.
    for name, path in [('ownership-membership-tenant', 'datasets/relational/ownership-membership-tenant.abac'),
                       ('university', 'datasets/abac-datasets/university.abac'),
                       ('healthcare', 'datasets/abac-datasets/healthcare.abac')]:
        entries.append(dict(id='legacy_'+name, family=name, group='mandatory_legacy', path=path,
                            sha256=sha((ROOT/path).read_bytes()), source='existing workspace snapshot'))
    for name in ['university', 'healthcare', 'project-management', 'workforce', 'edocument']:
        url = f'https://raw.githubusercontent.com/ABAC-Lab-Admin/ABAC-Lab/{COMMIT}/DATASETS/abac-datasets/{name}.abac'
        cache = args.cache_dir/f'abac_lab_{name}_{COMMIT[:7]}.abac'
        if not cache.exists():
            save(cache, fetch(url))
        data = cache.read_bytes()
        destination = DEST/'abac_lab'/COMMIT/name
        destination = destination.with_suffix('.abac')
        save(destination, data)
        local = ROOT/f'datasets/abac-datasets/{name}.abac'
        if name in {'university', 'healthcare'}:
            entry = next(e for e in entries if e['id'] == 'legacy_'+name)
            entry.update(upstream_url=url, upstream_sha256=sha(data),
                         matches_pinned_upstream=local.read_bytes() == data,
                         matches_pinned_upstream_text=local.read_text() == data.decode('utf-8').replace('\r\n', '\n').replace('\r', '\n'))
        else:
            entries.append(dict(id='abac_lab_'+name, family=name, group='abac_lab_main',
                path=str(destination.relative_to(ROOT)), sha256=sha(data), source=url, source_commit=COMMIT,
                matches_existing_local=local.exists() and local.read_bytes() == data,
                matches_existing_local_text=local.exists() and local.read_text() == data.decode('utf-8').replace('\r\n', '\n').replace('\r', '\n')))
    with ZipFile(archive) as zipped:
        for name in ['COPYING', 'LICENSE', 'README.txt']:
            save(DEST/'xu_stoller'/name, zipped.read('ABACMining/'+name))
        for name in ['university', 'healthcare', 'project-management', 'online-video']:
            member = 'ABACMining/case-studies/'+name+'.abac'
            data = zipped.read(member)
            destination = DEST/'xu_stoller/case-studies'/f'{name}.abac'
            save(destination, data)
            entries.append(dict(id='xu_stoller_'+name, family=name,
                group='xu_stoller_original' if name != 'online-video' else 'auxiliary_control',
                path=str(destination.relative_to(ROOT)), sha256=sha(data), source=AUTHOR_URL,
                archive_member=member, archive_sha256=AUTHOR_SHA))
        # Author-provided nonuniform attribute populations: no ID cloning.
        prefix = 'ABACMining/sample-policies-non-uniform-synthetic-attribute-data/20140731/'
        for family, stem in [('healthcare', 'Healthcare'), ('university', 'University'),
                             ('projectmanagement', 'ProjectManagement')]:
            for size in [2, 4, 8]:
                for replica in range(1, 6):
                    suffix = f'{family}/Set{replica}/{stem}CaseStudy_{size}.abac'
                    member = prefix+suffix
                    data = zipped.read(member)
                    destination = DEST/'xu_stoller/nonuniform-20140731'/suffix
                    save(destination, data)
                    entries.append(dict(id=f'xu_{family}_N{size}_set{replica}',
                        family='project-management' if family == 'projectmanagement' else family,
                        group='xu_stoller_scale', size_parameter=size, source_replica=replica,
                        path=str(destination.relative_to(ROOT)), sha256=sha(data), source=AUTHOR_URL,
                        archive_member=member, archive_sha256=AUTHOR_SHA))
    registry = dict(retrieved_at_utc=datetime.now(timezone.utc).isoformat(),
        abac_lab_commit=COMMIT, author_archive_sha256=AUTHOR_SHA,
        author_software_page='https://www3.cs.stonybrook.edu/~stoller/software/',
        author_license_files=['datasets/benchmark_sources/xu_stoller/COPYING',
                              'datasets/benchmark_sources/xu_stoller/LICENSE'], datasets=entries,
        caveats=['Dataset acquisition and selection, not mining results',
                 'Xu-Stoller source syntax requires a validated adapter before the current parser can be used',
                 'Sources/variants in the same family must not be pooled as independent domains'])
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST/'registry.json').write_text(json.dumps(registry, indent=2)+'\n', encoding='utf-8')
    print(f'Saved registry with {len(entries)} dataset versions; original workspace datasets preserved.')


if __name__ == '__main__':
    main()
