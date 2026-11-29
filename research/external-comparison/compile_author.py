"""Rebuild unchanged author algorithms plus I/O adapters for both releases."""
from pathlib import Path
import hashlib,json,subprocess,zipfile
BASE=Path(__file__).resolve().parent;PROJECT=BASE.parents[1]
OUT=PROJECT.parent/'reviews/external-comparison-20261103'
checks=[]
for key,zipname,root,classes,bridge in [
    ('logs','ABACMiningFromLogs.zip','abac_xu2014_logs/ABACMiningFromLogs','classes','BatchLogBridge.java'),
    ('acl','ABAC-Mining.zip','abac_xu2015/ABACMining','classes_acl','BatchAclBridge.java')]:
    author=PROJECT/'vendor/research'/root
    archive=PROJECT/'.research-runtime/archives'/zipname
    z=zipfile.ZipFile(archive);names=[]
    for name in z.namelist():
        if '/src/edu/dar/' in name and name.endswith('.java'):
            path=author.parent/name
            assert path.read_bytes()==z.read(name),f'Author source modified: {path}'
            names.append(name)
    files=sorted((author/'src').glob('edu/dar/algo/*.java'))+sorted((author/'src').glob('edu/dar/util/*.java'))
    files += [PROJECT/'experiments/java/ResearchFlatExport.java',BASE/bridge]
    (OUT/classes).mkdir(exist_ok=True,parents=True)
    jars=sorted((author/'lib').glob('*.jar'))
    cmd=[str(PROJECT/'.research-runtime/java/jdk-17.0.16+8/bin/javac'),'-encoding','UTF-8','-cp',':'.join(map(str,jars)),'-d',str(OUT/classes)]+list(map(str,files))
    r=subprocess.run(cmd,capture_output=True,text=True)
    (OUT/f'compile_{key}.json').write_text(json.dumps(dict(command=cmd,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr),indent=2))
    assert r.returncode==0,r.stderr
    checks.append(dict(release=key,author_source_url='https://www3.cs.stonybrook.edu/~stoller/software/'+zipname,
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),java_files_compared=len(names),all_byte_identical=True,
        class_files={str(p.relative_to(OUT/classes)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((OUT/classes).rglob('*.class'))}))
(OUT/'author_source_audit.json').write_text(json.dumps(dict(releases=checks),indent=2))
print('COMPILED; unchanged author sources verified:',[(x['release'],x['java_files_compared']) for x in checks])
