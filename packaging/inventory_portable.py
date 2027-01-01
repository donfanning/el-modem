"""Collect actual frozen package notices on native builders; preserve review gaps.

No Debian assumptions, execution of extracted code or claim of license clearance.
Native bytes are matched to installed package files / interpreter libraries;
patched or unknown libraries remain explicitly unresolved.
"""
import argparse
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
from python_component_notices import retain as retain_python_notice


def sha(data):return hashlib.sha256(data).hexdigest()


def is_notice(name):
    return (not name.casefold().endswith(('.py','.pyc')) and
            bool(re.search(r'(^|[/_.-])(licen[cs]es?|copying|notices?|copyrights?)([/_.-]|$)',name,re.I)))


NATIVE_MAGIC=(b'MZ',b'\x7fELF',b'\xfe\xed\xfa\xce',b'\xfe\xed\xfa\xcf',b'\xce\xfa\xed\xfe',b'\xcf\xfa\xed\xfe',b'\xca\xfe\xba\xbe')


def is_native(name,data):
    """Single-file archives store every member with typecode 'b', data files included, so the
    typecode says nothing about native code. Decide by file magic."""
    return data[:4].startswith(NATIVE_MAGIC)


PROJECT_EXTENSIONS = ('el-modem-iax', 'el-modem-dsp')      # our own compiled modules (native/iax, native/equalizer)


def project_license_notice(name, license_expression, project_root):
    """Locate the repository license for the packaged project-owned extension."""
    if name.lower() in PROJECT_EXTENSIONS and license_expression == 'AGPL-3.0-or-later':
        path = project_root / 'LICENSE'
        if path.is_file():
            return path
    return None


def parse_source_rpm(source_rpm):
    """('bzip2', '1.0.6-26.el8') from 'bzip2-1.0.6-26.el8.src.rpm'; None if it is not a source RPM name."""
    if not source_rpm.endswith('.src.rpm'):return None
    parts=source_rpm[:-len('.src.rpm')].rsplit('-',2)
    if len(parts)!=3 or not all(parts):return None
    return parts[0],parts[1]+'-'+parts[2]


def rpm_owners(path):
    """[(package, version-release, source rpm, license)] of the RPM packages that own path; [] without rpm."""
    if not shutil.which('rpm'):return []
    query=subprocess.run(['rpm','-qf','--qf','%{NAME}\t%{VERSION}-%{RELEASE}\t%{SOURCERPM}\t%{LICENSE}\n',str(path)],
                         capture_output=True,text=True)
    if query.returncode!=0:return []
    owners=[]
    for line in query.stdout.splitlines():
        fields=line.split('\t')
        if len(fields)==4 and parse_source_rpm(fields[2]):owners.append(tuple(fields))
    return owners


# Packages that ship no licence file of their own, and the reviewed sibling (built from the same source RPM) whose
# files cover them, with the files that must be there. libstdc++ and libgomp are GPLv3 with the GCC Runtime
# Library Exception (https://gcc.gnu.org/onlinedocs/libstdc++/manual/license.html); ncurses is MIT-style.
REVIEWED_NOTICE_SIBLINGS={
    'libstdc++':('libgcc',{'COPYING3','COPYING.RUNTIME'}),
    'libgomp':('libgcc',{'COPYING3','COPYING.RUNTIME'}),
    'ncurses-libs':('ncurses-base',{'COPYING'}),
}


def rpm_package_files(name,option):
    query=subprocess.run(['rpm',option,name],capture_output=True,text=True)
    found=[Path(line) for line in query.stdout.splitlines() if line.startswith('/')]
    if option=='-qd':found=[f for f in found if is_notice(f.name)]
    return [f for f in found if f.is_file()]


def rpm_license_files(package,source_rpm=None):
    """(files, provider, reason): the package's %license files (rpm -qL), else its COPYING/LICENSE documentation
    files, else, for a package in REVIEWED_NOTICE_SIBLINGS only, its reviewed sibling's %license files when that
    sibling is installed from the same source RPM and has every required file. ([], None, reason) otherwise."""
    for option,reason in (('-qL','own %license files'),('-qd','own licence-named documentation')):
        files=rpm_package_files(package,option)
        if files:return files,package,reason
    if package not in REVIEWED_NOTICE_SIBLINGS:return [],None,'no licence file in the package'
    sibling,required=REVIEWED_NOTICE_SIBLINGS[package]
    query=subprocess.run(['rpm','-q','--qf','%{SOURCERPM}',sibling],capture_output=True,text=True)
    if query.returncode!=0 or query.stdout.strip()!=source_rpm:
        return [],None,f'reviewed sibling {sibling} not installed from {source_rpm}'
    files=rpm_package_files(sibling,'-qL')
    missing=required-{f.name for f in files}
    if missing:return [],None,f'reviewed sibling {sibling} lacks '+', '.join(sorted(missing))
    return files,sibling,f'reviewed same-source sibling {sibling} ({", ".join(sorted(required))} required)'


def inventory(executable,output,lineage=None):
    from PyInstaller.archive.readers import CArchiveReader

    output.mkdir(parents=True,exist_ok=False)
    archive=CArchiveReader(str(executable));pyz=archive.open_embedded_archive('PYZ.pyz')
    manifest=json.loads(archive.extract('el-modem-build.json'))
    original={Path(name).stem for name in manifest['local_modules']}
    roots={name.split('.')[0] for name in pyz.toc}-original
    packages=metadata.packages_distributions();selected=set();unattributed=[]
    for root in sorted(roots):
        names=packages.get(root,[])
        selected.update(names)
        if not names and root not in sys.stdlib_module_names and root not in ('sitecustomize','_sysconfigdata__linux_x86_64-linux-gnu','_sysconfigdata__linux_aarch64-linux-gnu','_sysconfigdata__x86_64-linux-gnu','_aix_support','_bootsubprocess','_osx_support','_sysconfigdata__darwin_darwin'):
            unattributed.append(root)
    distributions=list(metadata.distributions())
    for dist in distributions:
        prefix=Path(dist._path).name+'/'
        if any(name.replace('\\','/').startswith(prefix) for name in archive.toc):selected.add(dist.metadata['Name'])
    records=[];notices=[];native_index={};lineage_records=[]
    if lineage is not None:
        lineage_records=[json.loads(line) for line in lineage.read_text().splitlines() if line.strip()]
        (output/'native-processing.jsonl').write_bytes(lineage.read_bytes())
    system_packages={}

    def notice(path,component,relative):
        if not path.is_file():return
        destination=output/'licenses'/relative
        destination.parent.mkdir(parents=True,exist_ok=True);data=path.read_bytes()
        if destination.exists() and destination.read_bytes()!=data:raise ValueError('conflicting notice destination')
        destination.write_bytes(data);notices.append(dict(component=component,path=str(destination.relative_to(output)),sha256=sha(data)))

    for dist in distributions:
        name=dist.metadata['Name']
        if name not in selected and name.lower()!='pyinstaller':continue
        component=re.sub(r'[^A-Za-z0-9_.-]','_',name)
        paths=[]
        for file in dist.files or []:
            path=Path(dist.locate_file(file))
            if not path.is_file():continue
            if path.suffix.lower() in ('.so','.dll','.pyd','.dylib') or '.so.' in path.name:
                native_index.setdefault(path.name.casefold(),[]).append((path,name))
            if is_notice(str(file)) and path.suffix not in ('.py','.pyc'):
                relative=Path(component)/Path(*[re.sub(r'[^A-Za-z0-9._-]','_',part) for part in Path(file).parts if part not in ('..','.')])
                notice(path,name,relative);paths.append(str(Path('licenses')/relative))
        # maturin's wheel metadata currently contains the SPDX expression but
        # not a license file. The extension is this repository's own AGPL
        # component, so retain the exact project license alongside the
        # installed distribution record rather than report a false missing
        # notice (or silently treating the metadata string as the notice).
        if not paths:
            project_license = project_license_notice(
                name, dist.metadata.get('License-Expression'), Path(__file__).resolve().parents[1])
            if project_license is not None:
                relative = Path(name.lower()) / 'AGPL-3.0.txt'
                notice(project_license, name, relative)
                paths.append(str(Path('licenses') / relative))
        records.append(dict(name=name,version=dist.version,license_expression=dist.metadata.get('License-Expression'),declared_license=dist.metadata.get('License'),notices=paths))
    # Interpreter extension provenance is separate from statically linked
    # OpenSSL/libffi/zlib etc. Finding a CPython file does not clear its internals.
    interpreter=Path(sys.base_prefix)
    for directory in (interpreter/'DLLs',Path(sysconfig.get_path('stdlib'))/'lib-dynload',interpreter/'lib'):
        if directory.is_dir():
            for path in directory.glob('*'):
                if path.is_file():native_index.setdefault(path.name.casefold(),[]).append((path,'CPython builder'))
    for path in list(interpreter.glob('*.dll'))+[interpreter/'Python',interpreter/'Python.framework/Versions/3.11/Python']:
        if path.is_file():native_index.setdefault(path.name.casefold(),[]).append((path,'CPython installation; third-party runtimes need separate licensing review'))
    for index,path in enumerate((interpreter/'LICENSE.txt',interpreter/'LICENSE',Path(sysconfig.get_path('stdlib'))/'LICENSE.txt',interpreter/'share/doc/python3.11/LICENSE')):
        if path.is_file():notice(path,'CPython',Path('CPython')/('LICENSE-'+str(index)+'.txt'))
    libraries=[];data_files=[]
    for name,entry in archive.toc.items():
        if entry[-1]!='b':continue
        data=archive.extract(name);digest=sha(data);matches=[]
        if not is_native(name,data):
            data_files.append(dict(name=name,sha256=digest,bytes=len(data)));continue
        for path,component in native_index.get(Path(name).name.casefold(),[]):
            if sha(path.read_bytes())==digest:matches.append(dict(component=component,builder_file=str(path)))
        processed=[]
        for record in lineage_records:
            if record['destination'].replace('\\','/').lower()!=name.replace('\\','/').lower():continue
            if record['processed_sha256']!=digest or record['source_sha256']!=record['source_after_sha256']:continue
            source=Path(record['source_file'])
            if not source.is_file() or sha(source.read_bytes())!=record['source_sha256']:continue
            owners=[]
            for candidate,component in native_index.get(source.name.casefold(),[]):
                if candidate.resolve()==source.resolve() and sha(candidate.read_bytes())==record['source_sha256']:owners.append(component)
            if shutil.which('dpkg-query'):
                for input_path in (source,source.resolve()):
                    query=subprocess.run(['dpkg-query','-S',str(input_path)],capture_output=True,text=True)
                    for line in query.stdout.splitlines():
                        if ': /' not in line:continue
                        for package in line.split(': /',1)[0].split(', '):
                            owner='Debian/Ubuntu '+package
                            if owner not in owners:owners.append(owner)
                            if package not in system_packages:
                                version=subprocess.run(['dpkg-query','-W','-f=${Version} ${source:Package} ${source:Version}',package],capture_output=True,text=True)
                                notice_path=Path('/usr/share/doc')/package.split(':')[0]/'copyright'
                                relative=Path('system-packages')/package.replace(':','_')/'copyright'
                                notice(notice_path,owner,relative)
                                system_packages[package]=dict(version_and_source=version.stdout.strip(),notice=str(Path('licenses')/relative) if notice_path.is_file() else None)
            # RPM systems (the Linux build runs on AlmaLinux 8 for its older glibc): the same record from rpm.
            for input_path in dict.fromkeys((source,source.resolve())):
                for package,version,source_rpm,license_name in rpm_owners(input_path):
                    owner='RPM '+package
                    if owner not in owners:owners.append(owner)
                    if package not in system_packages:
                        source_name,source_version=parse_source_rpm(source_rpm)
                        paths=[];provenance=[]
                        files,provider,reason=rpm_license_files(package,source_rpm)
                        for file in files:
                            relative=Path('system-packages')/package/file.name
                            notice(file,owner,relative);paths.append(str(Path('licenses')/relative))
                            provenance.append(dict(path=str(Path('licenses')/relative),source_file=str(file),
                                                   sha256=sha(file.read_bytes())))
                        system_packages[package]=dict(format='rpm',version_and_source=f'{version} {source_name} {source_version}',
                            source_rpm=source_rpm,license=license_name,notice=paths[0] if paths else None,notices=paths,
                            notice_provider=provider,notice_reason=reason,notice_files=provenance)
            processed.append(dict(source_file=str(source),source_sha256=record['source_sha256'],processed_sha256=digest,
                providers=sorted(set(owners)),transformed=record['source_sha256']!=digest,
                evidence='recorded actual PyInstaller processing result matches extracted bytes; builder input unchanged'))
        libraries.append(dict(name=name,sha256=digest,bytes=len(data),exact_builder_matches=matches,processing_lineage=processed))

    if system_packages:
        for path in Path('/usr/share/common-licenses').glob('*'):
            notice(path,'system license texts',Path('system-common')/path.name)
    # The interpreter's top-level PSF notice does not contain the separately
    # licensed SHA3 implementation attribution. Source notice hash is pinned.
    notices.append(retain_python_notice(output))
    gaps=['Original source-expression provenance and static/transitive native-code review remain open.']
    gaps+=['unattributed Python root: '+root for root in unattributed]
    gaps+=['native attribution unresolved: '+row['name'] for row in libraries if not row['exact_builder_matches'] and not any(item['providers'] for item in row['processing_lineage'])]
    gaps+=['installed notice missing: '+row['name'] for row in records if not row['notices']]
    gaps+=['system package notice missing: '+name for name,row in system_packages.items() if not row.get('notice')]
    if not any(row['component']=='CPython' for row in notices):gaps.append('CPython license not located in builder')
    report=dict(schema=1,status='REVIEW_REQUIRED',artifact_sha256=sha(executable.read_bytes()),system=platform.system(),machine=platform.machine(),python=sys.version,
        build_manifest=manifest,system_packages=system_packages,python_distributions=records,native_libraries=libraries,data_files=data_files,notices=notices,review_gaps=gaps,
        limits=['Installed versions and notice collection do not prove license compatibility or corresponding-source completeness.',
                'Unmatched native bytes may have loader/signature modifications; they are not silently attributed.',
                'Wheel/compiler static dependencies and host libraries require separate review.',
                'Processing lineage identifies builder package providers, not copyright ownership or permission.'])
    (output/'inventory.json').write_text(json.dumps(report,indent=2)+'\n')
    system_rows=''.join(f"- {name} {row['version_and_source'].split()[0]} ({row.get('license') or 'licence in notices'}"
        +(f"; notices from {row['notice_provider']}" if row.get('notice_provider') not in (None,name) else '')+'): '
        +', '.join('['+Path(path).name+']('+path+')' for path in row.get('notices') or [row['notice']] if path)+'\n'
        for name,row in sorted(system_packages.items()))
    (output/'THIRD_PARTY_NOTICES.md').write_text('# Candidate third-party notices\n\nReview required; this is not redistribution clearance.\n\n'+''.join(f"- {row['name']} {row['version']}: "+', '.join('['+Path(path).name+']('+path+')' for path in row['notices'])+'\n' for row in records)
        +('\n## System libraries\n\n'+system_rows if system_rows else ''))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('executable',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--lineage',type=Path)
    a=p.parse_args();r=inventory(a.executable,a.output,a.lineage);print(json.dumps(dict(status=r['status'],packages=len(r['python_distributions']),native_libraries=len(r['native_libraries']),review_gaps=len(r['review_gaps']))))

if __name__=='__main__':main()
