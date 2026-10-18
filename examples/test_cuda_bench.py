#!/usr/bin/env python3
"""Focused CLI and finite CUDA benchmark artifact checks."""
import argparse
import copy
import csv
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

CALL_TIMINGS = ('allocation_ms', 'upload_ms', 'gpu_ms', 'download_ms', 'wall_ms')
SUMMARY_TIMINGS = ('reference_ms', 'codegen_ms', 'compile_wall_ms', 'nvrtc_ms', 'module_load_ms',
                   *('first_' + key for key in CALL_TIMINGS), *CALL_TIMINGS)


def timings(row, required):
    assert all(key in row for key in required), 'missing timing columns'
    values = {key: float(value) for key, value in row.items() if key.endswith('_ms')}
    assert all(math.isfinite(value) and value >= 0 for value in values.values()), 'invalid timing'
    return values


def elements(shape):
    assert isinstance(shape, list) and all(type(n) is int and n >= 0 for n in shape), 'invalid shape'
    count = math.prod(shape)
    assert count <= 2147483647, 'shape exceeds the benchmark contract'
    return count


def read_csv(path):
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames), 'duplicate CSV columns'
        rows = list(reader)
    assert all(None not in row and all(value is not None for value in row.values()) for row in rows), 'invalid CSV row'
    return rows


def invoke(exe, *args):
    return subprocess.run([str(exe), *args], text=True, capture_output=True, timeout=100)


SCHEDULES = ('baseline', 'default', 'tile16')


def stage_text(stage):
    tiled = stage['schedule'] == 'cuda_matmul'
    return (stage['schedule'] + ('x'.join(map(str, stage['tile'])) if tiled else '') +
            ('+bias' if stage['fused'] else '') + ('' if stage['launched'] else '(empty)'))


def must_tile(stage, policy):
    """Whether the policy has to tile this stage, recomputed from recorded shapes."""
    if stage['compute_op'] != 'MATMUL' or policy == 'baseline':
        return False
    a, b = stage['lhs_shape'], stage['rhs_shape']
    if len(a) < 2 or len(b) < 2 or a[-1] == 0 or elements(stage['output_shape']) == 0:
        return False
    if policy == 'tile16':
        return True
    m, k, n = a[-2], a[-1], b[-1]
    return len(a) == len(b) == 2 and m >= 16 and n >= 16 and k >= 128 and m * n * k >= 2 ** 27


def validate_plan(plan, policy):
    bindings, stages, launches = plan['bindings'], plan['stages'], plan['launches']
    inputs = sum(b['role'] == 'input' for b in bindings)
    launched = [s for s in stages if s['launched']]
    assert len(launches) == len(launched) == plan['launch_count'], 'launch count does not match stages'
    for index, stage in enumerate(stages):
        destination = stage['destination']
        assert destination == inputs + index, 'stage destination out of order'
        assert bindings[destination]['role'] == ('output' if index + 1 == len(stages) else 'scratch')
        assert bindings[destination]['shape'] == stage['output_shape'], 'stage shape does not match binding'
        assert stage['launched'] == (elements(stage['output_shape']) > 0), 'empty stage launch flag'
        assert stage['reads'] == sorted(set(stage['reads'])) and all(r < destination for r in stage['reads'])
        assert isinstance(stage['reason'], str) and stage['reason'], 'missing schedule reason'
        tiled = stage['schedule'] == 'cuda_matmul'
        assert stage['schedule'] in ('scalar', 'cuda_matmul'), 'unknown stage schedule'
        assert stage['tile'] == ([16, 16, 16] if tiled else [0, 0, 0]), 'tile does not match schedule'
        if stage['compute_op'] == 'MATMUL':
            a, b, out = stage['lhs_shape'], stage['rhs_shape'], stage['output_shape']
            assert a[-1] == b[0 if len(b) == 1 else -2], 'matmul operands do not agree'
            assert len(a) < 2 or len(b) < 2 or out[-2:] == [a[-2], b[-1]], 'matmul output does not match operands'
        if stage['fused']:
            assert stage['value_op'] == 'ADD' and stage['compute_op'] == 'MATMUL', 'invalid fused stage'
            assert policy != 'baseline', 'baseline schedule reports fusion'
        assert tiled == must_tile(stage, policy), 'stage schedule does not match its policy'
        if policy == 'tile16' and stage['compute_op'] == 'MATMUL' and not tiled:
            assert 'tile16 not legal' in stage['reason'], 'scalar fallback without a recorded reason'
    for stage, launch in zip(launched, launches):
        assert (launch['destination'], launch['reads'], launch['schedule'], launch['tile']) == \
            (stage['destination'], stage['reads'], stage['schedule'], stage['tile']), 'launch differs from stage'
        assert launch['output_numel'] == elements(stage['output_shape']) and launch['grid_x'] > 0
        if stage['schedule'] == 'cuda_matmul':
            assert launch['lhs'] in stage['reads'] and launch['rhs'] in stage['reads'] and launch['shared_bytes'] > 0, \
                'tiled launch operands'
        else:
            assert launch['lhs'] == launch['rhs'] == launch['shared_bytes'] == 0, 'scalar launch is not canonical'
    assert plan['tiled_stages'] == sum(s['schedule'] == 'cuda_matmul' for s in launched), 'tiled stage count'
    assert plan['fused_stages'] == sum(s['fused'] for s in stages), 'fused stage count'
    assert plan['logical_scratch_bytes'] == sum(b['bytes'] for b in bindings if b['role'] == 'scratch')
    assert plan['stage_schedules'] == ';'.join(map(stage_text, stages)), 'stage schedule summary'


def validate(directory):
    config = json.loads((directory / 'config.json').read_text())
    version = config['schema_version']
    assert version in (1, 2) and config['status'] == 'passed'
    assert isinstance(config['schedule'], str) and config['schedule']
    assert type(config['warmups']) is int and 0 <= config['warmups'] <= 100
    assert type(config['samples']) is int and 1 <= config['samples'] <= 1000
    assert config['mode'] in ('allocate', 'reuse', 'both')
    modes = ('allocate', 'reuse') if config['mode'] == 'both' else (config['mode'],)
    cases = {c['name']: c for c in config['cases']}
    assert cases and len(cases) == len(config['cases']), 'duplicate cases'
    if version == 1:
        schedules = [config['schedule']]
        plans = {name: {config['schedule']: case} for name, case in cases.items()}
    else:
        schedules = config['schedules']
        assert isinstance(schedules, list) and schedules and len(set(schedules)) == len(schedules) \
            and set(schedules) <= set(SCHEDULES), 'invalid schedule list'
        assert config['schedule'] == ','.join(schedules), 'schedule label does not match schedule list'
        plans = {name: case['plans'] for name, case in cases.items()}
        assert all(list(p) == schedules for p in plans.values()), 'case plans do not match schedules'
        assert all(c['reference'] in ('host', 'strict_matmul') for c in cases.values())
    sources = set()
    for name, case in cases.items():
        elements(case['output'])
        for shape in case['inputs']:
            elements(shape)
        for policy, plan in plans[name].items():
            bindings = plan['bindings']
            assert [b['argument'] for b in bindings] == list(range(len(bindings)))
            assert [b['shape'] for b in bindings if b['role'] == 'input'] == case['inputs']
            assert [b['shape'] for b in bindings if b['role'] == 'output'] == [case['output']]
            for binding in bindings:
                assert binding['role'] in ('input', 'scratch', 'output')
                assert binding['bytes'] == elements(binding['shape']) * 4
            if version == 2:
                validate_plan(plan, policy)
                assert plan['source_file'] not in sources, 'shared source file'
                sources.add(plan['source_file'])
    summary = read_csv(directory / 'summary.csv')
    raw = read_csv(directory / 'samples.csv')
    expected = {(name, policy, mode) for name in cases for policy in schedules for mode in modes}
    summaries = {(r['case'], r['path'], r['mode']): r for r in summary}
    assert len(summaries) == len(summary) and set(summaries) == expected, 'summary case/mode mismatch'
    assert len(raw) == len(expected) * config['samples'], 'raw sample count mismatch'
    groups = {key: [] for key in expected}
    for row in raw:
        key = row['case'], row['path'], row['mode']
        assert key in summaries, 'raw case/mode/path mismatch'
        values = timings(row, CALL_TIMINGS)
        assert sum(values[k] for k in ('allocation_ms', 'upload_ms', 'download_ms')) <= values['wall_ms'] + 2e-9
        assert values['gpu_ms'] <= values['wall_ms'] + 2e-9
        if version == 2:
            assert row['sample'].isdigit(), 'invalid sample index'
            position = (schedules.index(row['path']) - int(row['sample'])) % len(schedules)
            assert row['order'] == str(position), 'samples are not in rotating paired order'
        groups[key].append(row)
    for key, row in summaries.items():
        case, plan = cases[row['case']], plans[row['case']][row['path']]
        assert row['correctness'] == 'passed'
        assert row['kind'] == case['kind'] and row['size_class'] == case['size_class']
        assert int(row['seed']) == case['seed']
        assert int(row['samples']) == config['samples'] and int(row['warmups']) == config['warmups']
        assert int(row['output_elements']) == elements(case['output'])
        assert json.loads(row['output_shape']) == case['output']
        assert [json.loads(s) for s in row['input_shapes'].split(';') if s] == case['inputs']
        assert int(row['launch_count']) == len(plan['launches'])
        assert int(row['logical_scratch_bytes']) == sum(b['bytes'] for b in plan['bindings'] if b['role'] == 'scratch')
        if version == 2:
            assert (row['stage_schedules'], row['tiled_stages'], row['fused_stages']) == \
                (plan['stage_schedules'], str(plan['tiled_stages']), str(plan['fused_stages'])), \
                'summary stage metadata does not match plan'
        source_path = (directory / plan['source_file']).resolve()
        assert source_path.is_relative_to(directory.resolve()), 'source outside artifact directory'
        assert len(source_path.read_bytes()) == int(row['source_bytes'])
        values = timings(row, SUMMARY_TIMINGS)
        assert values['nvrtc_ms'] + values['module_load_ms'] <= values['compile_wall_ms'] + 2e-9
        assert sum(values['first_' + k] for k in ('allocation_ms', 'upload_ms', 'download_ms')) <= values['first_wall_ms'] + 2e-9
        assert values['first_gpu_ms'] <= values['first_wall_ms'] + 2e-9
        selected = groups[key]
        assert len(selected) == config['samples']
        assert {s['sample'] for s in selected} == {str(i) for i in range(config['samples'])}, 'duplicate or missing samples'
        # Component medians are independent, so their sum need not equal the wall median.
        for column in CALL_TIMINGS:
            assert abs(statistics.median(float(s[column]) for s in selected) - values[column]) < 2e-9
    if config['verify_corpus']:
        corpus = read_csv(directory / 'corpus.csv')
        names = {r['case'] for r in corpus}
        if version == 1:
            keys = {(r['case'], r['optimize'], r['mode']) for r in corpus}
            complete = {(name, optimize, mode) for name in names for optimize in ('0', '1') for mode in modes}
        else:
            keys = {(r['case'], r['schedule'], r['optimize'], r['mode']) for r in corpus}
            complete = {(name, policy, optimize, mode) for name in names for policy in schedules
                        for optimize in ('0', '1') for mode in modes}
        assert len(corpus) == config['corpus_configurations'] and len(keys) == len(corpus)
        assert keys == complete, 'corpus is not complete for every schedule'
        for row in corpus:
            assert row['correctness'] == 'passed' and row['checked_runs'] == '2'
            assert int(row['output_elements']) >= 0
        if version == 2:
            tiles = {policy: 0 for policy in schedules}
            for row in corpus:
                assert row['tiled_stages'].isdigit(), 'invalid corpus tile count'
                tiles[row['schedule']] += int(row['tiled_stages'])
            assert tiles.get('baseline', 0) == 0, 'baseline corpus launched a tile'
            assert tiles.get('tile16', 1) > 0, 'tile16 corpus never launched a tile'
    else:
        assert config['corpus_configurations'] == 0
    return len(summary), len(raw)


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        work = root / '.enma/perf-bench-fixes'
        work.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix='artifacts-', dir=work)
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.config = {'schema_version': 1, 'status': 'passed', 'schedule': 'scalar', 'samples': 2,
            'warmups': 0, 'mode': 'both', 'suite': 'smoke', 'verify_corpus': False, 'corpus_configurations': 0,
            'cases': [{'name': 'case', 'kind': 'elementwise', 'size_class': 'small', 'seed': 42,
                'inputs': [[2]], 'output': [2], 'source_file': 'case.cu', 'launches': [{}],
                'bindings': [{'argument': 0, 'role': 'input', 'shape': [2], 'bytes': 8},
                             {'argument': 1, 'role': 'output', 'shape': [2], 'bytes': 8}]}]}
        template = self.config['cases'][0]
        self.config['cases'] = []
        self.summary, self.raw = [], []
        kinds = ('elementwise', 'matmul', 'batched_matmul', 'broadcast_matmul',
                 'composed', 'broadcast', 'reduction', 'reduction')
        for i, kind in enumerate(kinds):
            plan = copy.deepcopy(template)
            plan.update(name=f'case-{i}', kind=kind)
            if kind == 'composed':
                plan['bindings'].insert(1, {'argument': 1, 'role': 'scratch', 'shape': [2], 'bytes': 8})
                plan['bindings'][-1]['argument'] = 2
                plan['launches'].append({})
            self.config['cases'].append(plan)
            for mode in ('allocate', 'reuse'):
                row = {'case': plan['name'], 'kind': kind, 'size_class': 'small', 'seed': '42',
                    'path': 'scalar', 'mode': mode, 'input_shapes': '[2]', 'output_shape': '[2]',
                    'warmups': '0', 'samples': '2', 'output_elements': '2',
                    'launch_count': str(len(plan['launches'])), 'logical_scratch_bytes': '8' if kind == 'composed' else '0',
                    'source_bytes': '4', 'correctness': 'passed'}
                row.update({key: '0.1' for key in SUMMARY_TIMINGS})
                row.update(compile_wall_ms='1', first_wall_ms='1', wall_ms='1.5')
                self.summary.append(row)
                for sample in range(2):
                    self.raw.append({'case': plan['name'], 'path': 'scalar', 'mode': mode, 'sample': str(sample),
                        **{key: '0.1' for key in CALL_TIMINGS}, 'wall_ms': str(sample + 1)})
        (self.directory / 'case.cu').write_bytes(b'code')

    def check(self, change=None):
        config, summary, raw = copy.deepcopy((self.config, self.summary, self.raw))
        if change:
            change(config, summary, raw)
        (self.directory / 'config.json').write_text(json.dumps(config))
        for name, rows in (('summary.csv', summary), ('samples.csv', raw)):
            with (self.directory / name).open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        return validate(self.directory)

    def test_valid_artifacts_and_schedule_labels(self):
        self.assertEqual(self.check(), (16, 32))
        def schedule(config, summary, raw):
            config['schedule'] = 'baseline'
            for row in summary + raw:
                row['path'] = config['schedule']
        self.assertEqual(self.check(schedule), (16, 32))

    def test_first_upload_nan_and_first_gpu_negative(self):
        for key, value in (('first_upload_ms', 'NaN'), ('first_gpu_ms', '-123')):
            with self.subTest(key=key), self.assertRaises(AssertionError):
                self.check(lambda c, s, r: s[0].__setitem__(key, value))

    def test_every_timing_is_finite_and_nonnegative(self):
        for table, columns in (('summary', SUMMARY_TIMINGS), ('raw', CALL_TIMINGS)):
            for key in columns:
                for value in ('NaN', 'Infinity', '-1'):
                    with self.subTest(table=table, key=key, value=value), self.assertRaises(AssertionError):
                        self.check(lambda c, s, r: (s if table == 'summary' else r)[0].__setitem__(key, value))

    def test_summary_sample_count_matches_raw(self):
        with self.assertRaises(AssertionError):
            self.check(lambda c, s, r: s[0].__setitem__('samples', '1000'))

    def test_summary_metadata_matches_configuration(self):
        for key, value in (('warmups', '100'), ('output_elements', '-1'), ('kind', 'wrong'),
                           ('size_class', 'wrong'), ('output_shape', '[1]'), ('input_shapes', '[1]')):
            with self.subTest(key=key), self.assertRaises(AssertionError):
                self.check(lambda c, s, r: s[0].__setitem__(key, value))

    def test_raw_identity_and_sample_uniqueness(self):
        for key, value in (('path', 'fast_reassociated'), ('mode', 'other'), ('case', 'other'), ('sample', '1')):
            with self.subTest(key=key), self.assertRaises(AssertionError):
                self.check(lambda c, s, r: r[0].__setitem__(key, value))

    def test_duplicate_or_missing_case_modes(self):
        for change in (lambda c, s, r: c['cases'].append(copy.deepcopy(c['cases'][0])),
                       lambda c, s, r: s.__setitem__(0, copy.deepcopy(s[1])),
                       lambda c, s, r: c.__setitem__('mode', 'allocate')):
            with self.subTest(change=change), self.assertRaises(AssertionError):
                self.check(change)

    def test_inconsistent_timing_components(self):
        for key, value in (('first_wall_ms', '0'), ('compile_wall_ms', '0')):
            with self.subTest(key=key), self.assertRaises(AssertionError):
                self.check(lambda c, s, r: s[0].__setitem__(key, value))
        with self.assertRaises(AssertionError):
            self.check(lambda c, s, r: r[0].__setitem__('wall_ms', '0'))


def schedule_plan(name, policy, a, b, bias=None):
    """Plan metadata in the shape cuda_bench writes for matmul(a,b)[+bias]."""
    out = [*a[:-1], b[-1]] if len(b) > 1 else a[:-1]
    inputs = [a, b] + ([bias] if bias else [])
    bindings = [{'argument': i, 'role': 'input', 'shape': s, 'bytes': elements(s) * 4} for i, s in enumerate(inputs)]
    stage = {'value_op': 'MATMUL', 'output_shape': out, 'compute_op': 'MATMUL', 'fused': False,
             'lhs_shape': a, 'rhs_shape': b, 'reads': [0, 1], 'launched': elements(out) > 0}
    tiled = must_tile(stage, policy)
    stage.update(schedule='cuda_matmul' if tiled else 'scalar', tile=[16, 16, 16] if tiled else [0, 0, 0],
                 reason='forced strict 16x16x16 tile' if tiled else 'baseline scalar schedule')
    if policy == 'tile16' and not tiled:
        stage['reason'] = 'vector matmul uses scalar promotion; tile16 not legal: vector operand'
    elif policy == 'default' and not tiled:
        stage['reason'] = 'matmul below measured conservative tile threshold'
    stages = [stage]
    if bias and policy == 'baseline':
        stages.append({'value_op': 'ADD', 'output_shape': out, 'compute_op': None, 'fused': False,
                       'schedule': 'scalar', 'tile': [0, 0, 0], 'reads': [2, 3], 'launched': True,
                       'reason': 'baseline scalar schedule'})
    elif bias:
        stage.update(value_op='ADD', fused=True, reads=[0, 1, 2], reason=stage['reason'] + '; fused matmul bias')
    for index, s in enumerate(stages):
        s['destination'] = len(inputs) + index
        bindings.append({'argument': s['destination'], 'role': 'output' if index + 1 == len(stages) else 'scratch',
                         'shape': out, 'bytes': elements(out) * 4})
    launches = [{'entry': f'kernel_stage_{i}', 'grid_x': 1, 'block_x': 256, 'output_numel': elements(s['output_shape']),
                 'destination': s['destination'], 'reads': s['reads'], 'schedule': s['schedule'], 'tile': s['tile'],
                 'lhs': 0, 'rhs': 1 if s['schedule'] == 'cuda_matmul' else 0,
                 'shared_bytes': 2048 if s['schedule'] == 'cuda_matmul' else 0}
                for i, s in enumerate(s for s in stages if s['launched'])]
    return {'source_file': f'{name}.{policy}.cu', 'launch_count': len(launches),
            'logical_scratch_bytes': sum(b['bytes'] for b in bindings if b['role'] == 'scratch'),
            'tiled_stages': sum(s['schedule'] == 'cuda_matmul' for s in stages),
            'fused_stages': sum(s['fused'] for s in stages),
            'stage_schedules': ';'.join(map(stage_text, stages)),
            'bindings': bindings, 'stages': stages, 'launches': launches}


class ScheduleArtifactTests(ArtifactTests):
    """Schema 2: paired schedules with actual per-stage plans."""
    shapes = {'small': ([17, 31], [31, 33], None), 'bias': ([17, 31], [31, 33], [33]),
              'vector': ([31], [31, 33], None), 'large': ([512, 512], [512, 512], [512])}

    def setUp(self):
        super().setUp()
        schedules = list(SCHEDULES)
        self.config.update(schema_version=2, schedule=','.join(schedules), schedules=schedules,
                           verify_corpus=True, corpus_configurations=0, cases=[])
        self.summary, self.raw, self.corpus = [], [], []
        for seed, (name, (a, b, bias)) in enumerate(self.shapes.items()):
            plans = {policy: schedule_plan(name, policy, a, b, bias) for policy in schedules}
            output = plans['baseline']['bindings'][-1]['shape']
            inputs = [x for x in (a, b, bias) if x]
            self.config['cases'].append({'name': name, 'kind': 'matmul', 'size_class': 'small', 'seed': seed,
                'reference': 'strict_matmul', 'inputs': inputs, 'output': output, 'plans': plans})
            for k, policy in enumerate(schedules):
                plan = plans[policy]
                (self.directory / plan['source_file']).write_bytes(b'code')
                for mode in ('allocate', 'reuse'):
                    row = {'case': name, 'kind': 'matmul', 'size_class': 'small', 'path': policy, 'mode': mode,
                           'seed': str(seed), 'input_shapes': ';'.join(json.dumps(s, separators=(',', ':')) for s in inputs),
                           'output_shape': json.dumps(output, separators=(',', ':')), 'warmups': '0', 'samples': '2',
                           'output_elements': str(elements(output)), 'launch_count': str(plan['launch_count']),
                           'logical_scratch_bytes': str(plan['logical_scratch_bytes']), 'source_bytes': '4',
                           **{key: '0.1' for key in SUMMARY_TIMINGS}, 'compile_wall_ms': '1', 'first_wall_ms': '1',
                           'wall_ms': '1.5', 'correctness': 'passed', 'stage_schedules': plan['stage_schedules'],
                           'tiled_stages': str(plan['tiled_stages']), 'fused_stages': str(plan['fused_stages'])}
                    self.summary.append(row)
                    for sample in range(2):
                        self.raw.append({'case': name, 'path': policy, 'mode': mode, 'sample': str(sample),
                            **{key: '0.1' for key in CALL_TIMINGS}, 'wall_ms': str(sample + 1),
                            'order': str((k - sample) % len(schedules))})
                    for optimize in ('0', '1'):
                        self.corpus.append({'case': name, 'schedule': policy, 'optimize': optimize, 'mode': mode,
                            'output_elements': str(elements(output)), 'checked_runs': '2',
                            'tiled_stages': str(plan['tiled_stages']), 'correctness': 'passed'})
        self.config['corpus_configurations'] = len(self.corpus)

    def check(self, change=None):
        corpus = copy.deepcopy(self.corpus)
        def wrapped(config, summary, raw):
            # Inherited schema-1 controls do not touch the corpus.
            if change and change.__code__.co_argcount == 3:
                change(config, summary, raw)
            elif change:
                change(config, summary, raw, corpus)
            with (self.directory / 'corpus.csv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(self.corpus[0]))
                writer.writeheader()
                writer.writerows(corpus)
        return super().check(wrapped)

    def plan(self, config, name, policy):
        return next(c for c in config['cases'] if c['name'] == name)['plans'][policy]

    def rejects(self, message, change):
        with self.assertRaisesRegex(AssertionError, message):
            self.check(change)

    def test_valid_artifacts_and_schedule_labels(self):
        self.assertEqual(self.check(), (24, 48))
        self.assertEqual(self.plan(self.config, 'bias', 'tile16')['stage_schedules'], 'cuda_matmul16x16x16+bias')
        self.assertEqual(self.plan(self.config, 'bias', 'baseline')['stage_schedules'], 'scalar;scalar')
        self.assertEqual(self.plan(self.config, 'large', 'default')['tiled_stages'], 1)
        self.assertEqual(self.plan(self.config, 'vector', 'tile16')['tiled_stages'], 0)

    def test_duplicate_or_missing_case_modes(self):
        super().test_duplicate_or_missing_case_modes()
        self.rejects('case plans', lambda c, s, r, k: c['cases'][0]['plans'].pop('default'))

    def test_schedule_identity(self):
        for change in (lambda c, s, r, k: c.__setitem__('schedule', 'baseline'),
                       lambda c, s, r, k: c['schedules'].append('baseline'),
                       lambda c, s, r, k: c['schedules'].__setitem__(2, 'fast')):
            with self.subTest(change=change), self.assertRaises(AssertionError):
                self.check(change)

    def test_policy_requires_actual_schedule(self):
        def scalar(name, policy):
            def change(c, s, r, k):
                plan = self.plan(c, name, policy)
                for item in (plan['stages'][0], plan['launches'][0]):
                    item.update(schedule='scalar', tile=[0, 0, 0])
                plan['launches'][0].update(rhs=0, shared_bytes=0)
            return change
        def tiled(name, policy):
            def change(c, s, r, k):
                plan = self.plan(c, name, policy)
                for item in (plan['stages'][0], plan['launches'][0]):
                    item.update(schedule='cuda_matmul', tile=[16, 16, 16])
                plan['launches'][0].update(rhs=1, shared_bytes=2048)
            return change
        for name, policy, change in (('small', 'tile16', scalar), ('large', 'default', scalar),
                                     ('small', 'baseline', tiled), ('small', 'default', tiled),
                                     ('vector', 'tile16', tiled)):
            with self.subTest(name=name, policy=policy):
                self.rejects('does not match its policy', change(name, policy))

    def test_fallback_and_fusion_reasons(self):
        self.rejects('without a recorded reason', lambda c, s, r, k:
                     self.plan(c, 'vector', 'tile16')['stages'][0].__setitem__('reason', 'scalar'))
        self.rejects('missing schedule reason', lambda c, s, r, k:
                     self.plan(c, 'small', 'default')['stages'][0].__setitem__('reason', ''))
        self.rejects('baseline schedule reports fusion', lambda c, s, r, k:
                     self.plan(c, 'small', 'baseline')['stages'][0].update(value_op='ADD', fused=True))

    def test_launch_matches_stage(self):
        for key, value, message in (('schedule', 'scalar', 'launch differs'), ('destination', 0, 'launch differs'),
                                    ('reads', [0], 'launch differs'), ('shared_bytes', 0, 'tiled launch'),
                                    ('rhs', 7, 'tiled launch')):
            with self.subTest(key=key):
                self.rejects(message, lambda c, s, r, k:
                             self.plan(c, 'small', 'tile16')['launches'][0].__setitem__(key, value))
        self.rejects('not canonical', lambda c, s, r, k:
                     self.plan(c, 'small', 'baseline')['launches'][0].__setitem__('shared_bytes', 2048))
        self.rejects('launch count', lambda c, s, r, k:
                     self.plan(c, 'bias', 'baseline')['launches'].pop())

    def test_summary_stage_metadata(self):
        row = next(i for i, x in enumerate(self.summary) if x['case'] == 'bias' and x['path'] == 'tile16')
        for key, value in (('stage_schedules', 'scalar+bias'), ('tiled_stages', '0'), ('fused_stages', '0')):
            with self.subTest(key=key):
                self.rejects('summary stage metadata', lambda c, s, r, k: s[row].__setitem__(key, value))
        for key, value in (('tiled_stages', 0), ('fused_stages', 0), ('stage_schedules', 'scalar')):
            with self.subTest(plan=key):
                self.rejects('count|summary', lambda c, s, r, k:
                             self.plan(c, 'bias', 'tile16').__setitem__(key, value))

    def test_paired_sample_order(self):
        self.rejects('rotating paired order', lambda c, s, r, k: r[0].__setitem__('order', '1'))

    def test_corpus_per_schedule(self):
        self.rejects('every schedule', lambda c, s, r, k: (k.pop(), c.__setitem__('corpus_configurations', len(k))))
        baseline = next(i for i, x in enumerate(self.corpus) if x['schedule'] == 'baseline')
        self.rejects('baseline corpus', lambda c, s, r, k: k[baseline].__setitem__('tiled_stages', '1'))
        def untiled(c, s, r, k):
            for row in k:
                if row['schedule'] == 'tile16':
                    row['tiled_stages'] = '0'
        self.rejects('never launched', untiled)


class FreshnessTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        work = root / '.enma/perf-bench-fixes'
        work.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix='freshness-', dir=work)
        self.addCleanup(self.temporary.cleanup)
        self.project = Path(self.temporary.name)
        self.build = self.project / 'build'
        self.attempt = 0
        self.before = 1700000000000000000
        self.files = {
            'CMakeLists.txt': 'project(intellect)\n',
            'examples/CMakeLists.txt': 'target_compile_options(example_cuda_bench PRIVATE /fp:strict)\n',
            'examples/cuda_bench.cpp': 'int main() {}\n', 'examples/capture_cuda_bench.py': '',
            'examples/test_cuda_bench.py': '', 'src/core.cpp': '', 'src/core.hpp': '',
            'src/tests/numeric_cases.cpp': '', 'src/tests/numeric_cases.hpp': '', 'src/tests/reference.hpp': '',
            'cmake/CUDA.cmake': '', 'cmake/nested/Policy.cmake': '',
            'build/build.ninja': 'flags = strict\n', 'build/CMakeFiles/rules.ninja': '',
            'compiler': 'fake compiler', 'sdk/include/cuda.h': '', 'sdk/include/nvrtc.h': '',
            'build/CMakeFiles/1.2.3/CMakeCXXCompiler.cmake':
                f'set(CMAKE_CXX_COMPILER "{(self.project / "compiler").as_posix()}")\n'
                'set(CMAKE_CXX_COMPILER_ID "GNU")\nset(CMAKE_CXX_COMPILER_VERSION "15.2.0")\n',
            'build/CMakeFiles/intellect_core.dir/core.cpp.obj': 'core object',
            'build/examples/CMakeFiles/example_cuda_bench.dir/cuda_bench.cpp.obj': 'benchmark object'}
        cache = {'CMAKE_GENERATOR': 'Ninja', 'CMAKE_BUILD_TYPE': 'Release', 'INTELLECT_ENABLE_CUDA': 'ON',
            'CMAKE_HOME_DIRECTORY': self.project.as_posix(), 'CMAKE_CACHEFILE_DIR': self.build.as_posix(),
            'CMAKE_CACHE_MAJOR_VERSION': '1', 'CMAKE_CACHE_MINOR_VERSION': '2', 'CMAKE_CACHE_PATCH_VERSION': '3',
            'CUDAToolkit_BIN_DIR': (self.project / 'sdk/bin').as_posix()}
        self.files['build/CMakeCache.txt'] = ''.join(f'{key}:STRING={value}\n' for key, value in cache.items())
        self.exe = self.build / 'examples' / ('cuda_bench.exe' if os.name == 'nt' else 'cuda_bench')
        self.library = self.build / 'libintellect_core.a'
        for name, text in self.files.items():
            self.write(name, text, self.before)
        self.write(self.library.relative_to(self.project), 'library', self.before + 2000000000)
        self.write(self.exe.relative_to(self.project), 'binary', self.before + 3000000000)
        spec = importlib.util.spec_from_file_location('capture_bench_test', root / 'examples/capture_cuda_bench.py')
        self.capture = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.capture)
        self.capture.ROOT = self.project
        self.capture.__file__ = str(self.project / 'examples/capture_cuda_bench.py')

    def write(self, name, text, timestamp):
        path = self.project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        os.utime(path, ns=(timestamp, timestamp))

    def preflight(self, complete=False, change=None):
        self.output = self.project / f'capture-{self.attempt}'
        self.attempt += 1
        class ReachedBenchmark(Exception):
            pass
        def run(command, **kwargs):
            if command[0] == str(self.project / 'compiler'):
                compiler = (self.build / 'CMakeFiles/1.2.3/CMakeCXXCompiler.cmake').read_text()
                banner = 'Version 15.2.0\n' if '"MSVC"' in compiler else '15.2.0\n'
                return subprocess.CompletedProcess(command, 0, banner, '')
            if not complete:
                raise ReachedBenchmark
            results = self.output / 'results'
            results.mkdir()
            (results / 'config.json').write_text('{"cases":[{}],"device":0}')
            if change:
                change()
            return subprocess.CompletedProcess(command, 0, '', '')
        args = ['capture', '--build-dir', str(self.build), '--output-dir', str(self.output)]
        with patch.object(sys, 'argv', args), patch.object(sys, 'stdout', new=io.StringIO()), \
             patch.object(self.capture.subprocess, 'run', side_effect=run), \
             patch.object(self.capture.subprocess, 'check_output', return_value='baseline\n'), \
             patch.object(self.capture, 'cuda_metadata', return_value={'name': 'test', 'nvrtc_version': [12, 8]}), \
             patch.object(self.capture.shutil, 'which', return_value=None):
            try:
                self.capture.main()
            except ReachedBenchmark:
                return
            if not complete:
                self.fail('capture did not reach the benchmark')
        return json.loads((self.output / 'capture.json').read_text())

    def test_fresh_build(self):
        self.preflight()

    def test_capture_records_effective_build_identity(self):
        manifest = self.preflight(complete=True)
        self.assertTrue(manifest['freshness']['checked'])
        self.assertTrue(manifest['build_unchanged_during_run'])
        proof = manifest['build_provenance']
        self.assertEqual(proof['compiler']['version'], '15.2.0')
        for name in ('examples/CMakeLists.txt', 'cmake/CUDA.cmake', 'build/CMakeCache.txt',
                     'build/CMakeFiles/rules.ninja', 'compiler'):
            self.assertIn(name, proof['inputs'])
        self.assertEqual(proof['library']['sha256'], self.capture.digest(self.library)['sha256'])

    def test_build_input_change_during_measurement(self):
        name = 'build/CMakeFiles/intellect_core.dir/core.cpp.obj'
        with self.assertRaisesRegex(RuntimeError, 'changed during measurement'):
            self.preflight(complete=True, change=lambda: self.write(name, 'changed object', self.before))
        manifest = json.loads((self.output / 'capture.json').read_text())
        self.assertFalse(manifest['build_unchanged_during_run'])

    def test_visual_studio_configuration(self):
        compiler = 'build/CMakeFiles/1.2.3/CMakeCXXCompiler.cmake'
        self.write(compiler, self.files[compiler].replace('"GNU"', '"MSVC"'), self.before)
        cache = self.files['build/CMakeCache.txt'].replace('CMAKE_GENERATOR:STRING=Ninja', 'CMAKE_GENERATOR:STRING=Visual Studio 18 2026')
        cache += 'CMAKE_CONFIGURATION_TYPES:STRING=Debug;Release\n'
        self.write('build/CMakeCache.txt', cache, self.before)
        self.exe.unlink()
        self.exe = self.build / 'examples/Release/cuda_bench.exe'
        self.library = self.build / 'Release/intellect_core.lib'
        self.write(self.exe.relative_to(self.project), 'binary', self.before + 3000000000)
        self.write(self.library.relative_to(self.project), 'library', self.before + 2000000000)
        names = ('build/examples/example_cuda_bench.vcxproj', 'build/intellect_core.vcxproj',
                 'build/intellect_core.dir/Release/core.obj', 'build/examples/example_cuda_bench.dir/Release/bench.obj')
        for name in names:
            self.write(name, 'build input', self.before)
        self.preflight()
        self.write(names[0], 'changed flags', self.before + 4000000000)
        with self.assertRaisesRegex(RuntimeError, 'stale build'):
            self.preflight()

    def test_cmake_strict_to_fast_after_build(self):
        self.write('examples/CMakeLists.txt', self.files['examples/CMakeLists.txt'].replace('/fp:strict', '/fp:fast'), self.before + 4000000000)
        with self.assertRaisesRegex(RuntimeError, 'stale build'):
            self.preflight()

    def test_all_build_configuration_inputs_are_fresh(self):
        for name in ('CMakeLists.txt', 'cmake/CUDA.cmake', 'cmake/nested/Policy.cmake', 'build/CMakeCache.txt',
                     'build/build.ninja', 'build/CMakeFiles/rules.ninja', 'compiler',
                     'build/CMakeFiles/1.2.3/CMakeCXXCompiler.cmake'):
            with self.subTest(input=name):
                self.write(name, self.files[name], self.before + 4000000000)
                with self.assertRaisesRegex(RuntimeError, 'stale build'):
                    self.preflight()
                self.write(name, self.files[name], self.before)

    def test_library_and_objects_require_relink(self):
        self.write(self.library.relative_to(self.project), 'library', self.before + 4000000000)
        with self.assertRaisesRegex(RuntimeError, 'relink'):
            self.preflight()
        self.write(self.library.relative_to(self.project), 'library', self.before + 2000000000)
        for name in ('build/CMakeFiles/intellect_core.dir/core.cpp.obj',
                     'build/examples/CMakeFiles/example_cuda_bench.dir/cuda_bench.cpp.obj'):
            with self.subTest(input=name):
                self.write(name, self.files[name], self.before + 4000000000)
                with self.assertRaisesRegex(RuntimeError, 'object inputs'):
                    self.preflight()
                self.write(name, self.files[name], self.before)

    def test_mismatched_configuration_and_compiler(self):
        cache = self.files['build/CMakeCache.txt']
        for old, new in (('CMAKE_BUILD_TYPE:STRING=Release', 'CMAKE_BUILD_TYPE:STRING=Debug'),
                         ('CMAKE_HOME_DIRECTORY:STRING=' + self.project.as_posix(), 'CMAKE_HOME_DIRECTORY:STRING=other'),
                         ('CMAKE_CACHEFILE_DIR:STRING=' + self.build.as_posix(), 'CMAKE_CACHEFILE_DIR:STRING=other')):
            with self.subTest(setting=old):
                self.write('build/CMakeCache.txt', cache.replace(old, new), self.before)
                with self.assertRaises(RuntimeError):
                    self.preflight()
        self.write('build/CMakeCache.txt', cache, self.before)
        name = 'build/CMakeFiles/1.2.3/CMakeCXXCompiler.cmake'
        self.write(name, self.files[name].replace('15.2.0', '15.3.0'), self.before)
        with self.assertRaisesRegex(RuntimeError, 'compiler version'):
            self.preflight()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path)
    parser.add_argument('--unit-tests', action='store_true', help='run artifact/freshness controls without an executable or GPU')
    parser.add_argument('--work-dir', type=Path)
    parser.add_argument('--cli-only', action='store_true')
    parser.add_argument('--require', action='store_true')
    args = parser.parse_args()
    if args.unit_tests:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(ArtifactTests)
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(ScheduleArtifactTests))
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(FreshnessTests))
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
    if args.exe is None:
        parser.error('--exe is required unless --unit-tests is selected')
    exe = args.exe.resolve()
    root = Path(__file__).resolve().parents[1]
    sources = [root / 'examples/cuda_bench.cpp', root / 'src/tests/numeric_cases.cpp',
               *root.glob('src/*.cpp'), *root.glob('src/*.hpp'), *root.glob('src/render/*pp')]
    assert all(exe.stat().st_mtime_ns > p.stat().st_mtime_ns for p in sources), 'stale benchmark binary'
    if args.cli_only:
        assert invoke(exe, '--help').returncode == 0
        result = invoke(exe, '--self-test')
        assert result.returncode == 0 and 'schedule self-test passed' in result.stdout, result.stderr
        for options in [('--samples', '0'), ('--samples', '1001'), ('--samples', '2x'),
                        ('--warmups', '101'), ('--warmups', '-1'), ('--samples',),
                        ('--mode', 'other'), ('--suite', 'other'), ('--seed', '4294967296'),
                        ('--device', '-1'), ('--unknown',), ('--schedule',), ('--schedule', 'fast'),
                        ('--schedule', 'tile16,tile16'), ('--schedule', 'baseline,')]:
            result = invoke(exe, *options)
            assert result.returncode == 2, (options, result.returncode, result.stderr)
        print('CUDA benchmark CLI and checker smoke passed')
        return 0
    assert args.work_dir is not None
    args.work_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='run-', dir=args.work_dir) as temporary:
        directory = Path(temporary) / 'results'
        command = ['--suite', 'smoke', '--warmups', '0', '--samples', '2', '--schedule', 'all',
                   '--output-dir', str(directory)]
        if args.require:
            command.append('--require')
        result = invoke(exe, *command)
        if result.returncode == 77 and not args.require:
            print(result.stderr)
            return 77
        assert result.returncode == 0, result.stderr
        rows, samples = validate(directory)
        config = json.loads((directory / 'config.json').read_text())
        assert config['warmups'] == 0 and config['samples'] == 2
        assert config['suite'] == 'smoke' and config['mode'] == 'both'
        assert config['schema_version'] == 2 and config['schedules'] == list(SCHEDULES)
        assert not config['verify_corpus'] and (rows, samples) == (len(config['cases']) * 6, len(config['cases']) * 12)
        assert {p['kind'] for p in config['cases']} >= {'elementwise', 'matmul', 'batched_matmul',
            'broadcast_matmul', 'composed', 'broadcast', 'reduction'}
        plans = {policy: [c['plans'][policy] for c in config['cases']] for policy in SCHEDULES}
        assert any(len(p['launches']) > 1 for p in plans['baseline'])
        assert any(b['role'] == 'scratch' for p in plans['baseline'] for b in p['bindings'])
        # Small and batched matmuls stay scalar by default but launch the forced tile.
        assert not any(p['tiled_stages'] for p in plans['baseline'] + plans['default'])
        assert sum(p['tiled_stages'] for p in plans['tile16']) >= 4
        assert any(p['fused_stages'] for p in plans['default'])
        assert invoke(exe, *command).returncode != 0, 'existing artifacts were overwritten'
        print(f'CUDA benchmark smoke passed: {rows} summaries, {samples} samples')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
