#!/usr/bin/env python3
"""Transfer alpha2 output evidence with byte hashes and explicit link relocation."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import time

ALLOWED = {'quality_focus_alpha2_a100_control_20261031_v1',
           'quality_focus_alpha2_a100_20261031_v1',
           'quality_focus_alpha2_a100_repair_20261101_v1',
           'quality_scoring_alpha2_a100_20261031_v1'}
REPAIR_ROOT = 'quality_focus_alpha2_a100_repair_20261101_v1'
A100_OUTPUTS = Path('/home/chs/outputs')
A100_DATA = '/home/chs/dataset/优质评测样本'
A800_DATA = '/media/datasets/lihaoran/chs/dataset/优质评测样本'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.part')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def export(roots):
    assert set(roots) <= ALLOWED and len(roots) == len(set(roots))
    inference_validation = A100_OUTPUTS / 'quality_focus_alpha2_a100_20261031_v1/validation.json'
    if inference_validation.is_file() and json.loads(inference_validation.read_text()).get('repair_manifest_identity'):
        assert REPAIR_ROOT in roots, 'A100 repair control is required for this result lineage'
    records, links = {}, {}
    with tarfile.open(fileobj=sys.stdout.buffer, mode='w|') as archive:
        for name in roots:
            root = A100_OUTPUTS / name
            assert root.is_dir() and not root.is_symlink()
            for directory, dirs, files in os.walk(root, followlinks=False):
                for filename in sorted(dirs + files):
                    path = Path(directory) / filename
                    relative = str(Path(name) / path.relative_to(root))
                    if path.is_symlink():
                        resolved = path.resolve(strict=True)
                        links[relative] = dict(target=os.readlink(path), resolved=str(resolved),
                            directory=resolved.is_dir(), sha256=sha(resolved) if resolved.is_file() else None)
                        continue
                    if not path.is_file():
                        continue
                    before = path.stat()
                    expected = sha(path)
                    info = archive.gettarinfo(str(path), arcname=relative)
                    with path.open('rb') as stream:
                        archive.addfile(info, stream)
                    after = path.stat()
                    assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), 'Active source changed: ' + str(path)
                    assert sha(path) == expected, 'Source bytes changed during transfer'
                    records[relative] = dict(bytes=before.st_size, sha256=expected)
        manifest = dict(schema='quality-alpha2-evidence-transfer-v1', roots=roots,
                        files=records, symlinks=links, time=time.time())
        payload = json.dumps(manifest, ensure_ascii=False).encode()
        info = tarfile.TarInfo('ALPHA2-SOURCE-MANIFEST.json')
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))


def relocated(resolved, mapping):
    for old, new in sorted(mapping.items(), key=lambda item: -len(item[0])):
        if resolved == old or resolved.startswith(old + '/'):
            return Path(new + resolved[len(old):])
    raise ValueError('Unmapped source link target: ' + resolved)


def import_evidence(target):
    destination = target / 'evidence/a100/outputs'
    records, manifest = {}, None
    with tarfile.open(fileobj=sys.stdin.buffer, mode='r|') as archive:
        for item in archive:
            relative = Path(item.name)
            assert item.isfile() and not relative.is_absolute() and '..' not in relative.parts
            stream = archive.extractfile(item)
            if item.name == 'ALPHA2-SOURCE-MANIFEST.json':
                manifest = json.load(stream)
                continue
            assert relative.parts[0] in ALLOWED
            path = destination / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            assert not path.is_symlink(), 'File collides with symlink'
            temporary = path.with_name(path.name + '.incoming')
            size, h = 0, hashlib.sha256()
            with temporary.open('wb') as output:
                while chunk := stream.read(8 * 1024 * 1024):
                    output.write(chunk)
                    size += len(chunk)
                    h.update(chunk)
            expected = h.hexdigest()
            if path.exists():
                assert sha(path) == expected, 'Existing destination bytes differ'
                temporary.unlink()
            else:
                temporary.replace(path)
            records[item.name] = dict(bytes=size, sha256=expected)
    assert manifest is not None and records == manifest['files']
    assert set(manifest['roots']) <= ALLOWED
    inference_validation = destination / 'quality_focus_alpha2_a100_20261031_v1/validation.json'
    if inference_validation.is_file() and json.loads(inference_validation.read_text()).get('repair_manifest_identity'):
        assert REPAIR_ROOT in manifest['roots'], 'A100 repair control evidence is missing'
    mapping = {str(A100_OUTPUTS / name): str(destination / name) for name in manifest['roots']}
    mapping[A100_DATA] = A800_DATA
    # Any unrecognized source link is a failed transfer, never a broken success.
    for relative, record in manifest['symlinks'].items():
        link = destination / relative
        link.parent.mkdir(parents=True, exist_ok=True)
        new = relocated(record['resolved'], mapping)
        if link.is_symlink():
            assert link.resolve() == new.resolve(), 'Existing link differs'
        else:
            assert not link.exists(), 'Link collides with existing file'
            link.symlink_to(new, target_is_directory=record['directory'])
    for relative, record in manifest['symlinks'].items():
        link = destination / relative
        assert link.exists(), 'Broken relocated link: ' + str(link)
        if record['sha256']:
            assert sha(link) == record['sha256'], 'Relocated link bytes differ'
    write(target / 'source-manifest-alpha2-a100.json', manifest)
    write(target / 'path-map-alpha2-a100.json', mapping)
    receipt = dict(status='passed', files=len(records),
        bytes=sum(value['bytes'] for value in records.values()),
        symlinks=len(manifest['symlinks']), roots=manifest['roots'],
        destination=str(destination), time=time.time(),
        original_json_paths_unchanged=True, regular_file_bytes_unchanged=True,
        no_models_or_environments_transferred=True)
    write(target / 'alpha2-a100-transfer-acceptance.json', receipt)
    # New aggregate-only configuration points to the copied root; the source
    # configuration and every archived original retain their exact bytes.
    score = destination / 'quality_scoring_alpha2_a100_20261031_v1'
    if (score / 'config-vlm.json').exists():
        c = json.loads((score / 'config-vlm.json').read_text())
        c['run'] = str(score)
        write(target / 'aggregate-config-alpha2-a100.json', c)
    print(json.dumps(receipt, ensure_ascii=False))


def finalize_inference(target, a800_inference):
    """Expose exactly one source per session after immutable transfer validation."""
    split = json.loads((target / 'split.json').read_text())
    payload = {k: v for k, v in split.items() if k != 'identity'}
    identity = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                        separators=(',', ':')).encode()).hexdigest()
    assert identity == split['identity'] and split['alpha'] == 2
    transfer = json.loads((target / 'alpha2-a100-transfer-acceptance.json').read_text())
    assert transfer['status'] == 'passed'
    sources = dict(a100=target / 'evidence/a100/outputs/quality_focus_alpha2_a100_20261031_v1',
                   a800=a800_inference)
    all_ids, index, coverage = set(), [], {}
    for side, root in sources.items():
        plan = json.loads((root / 'plan.json').read_text())
        validation = json.loads((root / 'validation.json').read_text())
        assigned = split['assignments'][side]
        assert plan['alpha'] == 2 and plan['turns'] == 437
        assert plan['dataset_fingerprint'] == split['dataset_fingerprint']
        assert plan['sessions'] == assigned['sessions']
        assert validation['status'] == 'passed' and validation['complete'] and validation['turns'] == 437
        repair_identity = validation.get('repair_manifest_identity')
        repair_control = None
        if side == 'a100' and repair_identity:
            assert REPAIR_ROOT in transfer['roots'], 'A100 repair control evidence was not archived'
            repair_control = target / 'evidence/a100/outputs' / REPAIR_ROOT
            final = json.loads((repair_control / 'final-validation.json').read_text())
            repair_manifest = json.loads((repair_control / 'repair-manifest.json').read_text())
            preservation = json.loads((repair_control / 'primary-preservation.json').read_text())
            completion = json.loads((root / 'repair-completion.json').read_text())
            assert final == validation and repair_manifest['identity'] == repair_identity
            assert completion['complete'] and completion['pairs'] == completion['expected_turns'] == 437
            assert not completion['pending_sessions']
            assert json.loads((repair_control / 'cleanup.json').read_text())['owned_process_groups_stopped']
            assert sha(root / 'completion.json') == preservation['primary_completion_sha256']
            assert sha(root / 'plan.json') == preservation['plan_sha256']
            assert all(sha(root / name) == expected for name, expected in preservation['first_response_sha256'].items())
        selected = set(plan['sessions'])
        assert len(selected) == assigned['session_count'] and not all_ids & selected
        all_ids.update(selected)
        total = 0
        for sid in plan['sessions']:
            source = root / 'results' / sid
            session = json.loads((source / 'session.json').read_text())
            turns = len(session['instructions'])
            link = target / 'inference/alpha2/results' / sid
            link.parent.mkdir(parents=True, exist_ok=True)
            if link.is_symlink():
                assert link.resolve() == source.resolve(), 'Inference source link differs'
            else:
                assert not link.exists(), 'Inference source collides with existing output'
                link.symlink_to(source.resolve(), target_is_directory=True)
            rows = []
            for turn in range(1, turns + 1):
                image, metadata = (link / f'turn_{turn}.{ext}' for ext in ('png', 'json'))
                response = link / f'focus/{turn}/response.json'
                assert image.is_file() and metadata.is_file() and response.is_file()
                rows.append(dict(turn=turn, image=str(image.relative_to(target)),
                    image_sha256=sha(image), metadata_sha256=sha(metadata),
                    first_focus_response_sha256=sha(response),
                    selection_repair_sha256=sha(response.with_name('authorized-repair.json'))
                    if response.with_name('authorized-repair.json').is_file() else None))
            assert not (source / f'turn_{turns + 1}.png').exists(), 'Unexpected extra turn'
            total += turns
            index.append(dict(session=sid, side=side, source=str(source),
                directory=str(link.relative_to(target)), turns=rows))
        assert total == 437
        coverage[side] = dict(sessions=len(selected), turns=total,
            plan_sha256=sha(root / 'plan.json'), validation_sha256=sha(root / 'validation.json'))
        if repair_control is not None:
            coverage[side]['repair_manifest_identity'] = repair_identity
            coverage[side]['repair_control'] = str(repair_control)
    assert len(all_ids) == 213 and sum(len(row['turns']) for row in index) == 874
    write(target / 'inference-index-alpha2.json', sorted(index, key=lambda row: row['session']))
    receipt = dict(status='passed', sessions=213, turns=874, coverage=coverage,
        alpha=2, split_identity=split['identity'], time=time.time(),
        index_sha256=sha(target / 'inference-index-alpha2.json'),
        output=str(target / 'inference/alpha2/results'), original_json_paths_unchanged=True,
        source_originals_preserved=True, source_selection='Frozen split assignment, exactly one source per session')
    write(target / 'inference-consolidation-acceptance.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('export')
    p.add_argument('--roots', nargs='+', default=sorted(ALLOWED))
    p = sub.add_parser('import')
    p.add_argument('--target', type=Path, required=True)
    p = sub.add_parser('finalize-inference')
    p.add_argument('--target', type=Path, required=True)
    p.add_argument('--a800-inference', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'export':
        export(args.roots)
    elif args.command == 'import':
        import_evidence(args.target)
    else:
        finalize_inference(args.target, args.a800_inference)


if __name__ == '__main__':
    main()
