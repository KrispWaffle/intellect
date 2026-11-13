#!/usr/bin/env python3
"""Focused CLI and finite CUDA benchmark artifact checks."""
import argparse
import copy
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import statistics
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
_capture_spec = importlib.util.spec_from_file_location('capture_bench', ROOT / 'examples/benchmarks/capture_cuda_bench.py')
_capture = importlib.util.module_from_spec(_capture_spec)
_capture_spec.loader.exec_module(_capture)

# Every numeric_cases() name; the `unit` test keeps this file in sync with the C++ corpus.
NUMERIC_CASES = frozenset((ROOT / 'tests/support/numeric_case_names.txt').read_text().split())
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


def invoke(exe, *args, timeout=100):
    return subprocess.run([str(exe), *args], text=True, capture_output=True, timeout=timeout)


SCHEDULES = ('baseline', 'default', 'tile16')
# Overrides of Default's REDUCE stages: every one scalar, or every legal one the 32x32 tile.
REDUCTION_POLICIES = ('scalar-reduction', 'staged32-reduction')
POLICIES = SCHEDULES + REDUCTION_POLICIES
# Schema 5 gives every stage and launch a reduction layout in these fields.
REDUCTION_FIELDS = ('output_block', 'reduction_chunk', 'reduction_blocks')
SCALAR = ('scalar', 0, 0, 0)
# cuda_reduction's one layout: 256 threads stage 32 terms of each of 32 outputs in 4224 shared bytes.
STAGED32 = ('cuda_reduction', 32, 32, 0)


# Schema 5 fused matmul stages end at any of these operations; schema 2 fuses only a bias ADD.
FUSED_MATMUL_OPS = ('ADD', 'SUB', 'MUL', 'DIV', 'MINIMUM', 'MAXIMUM', 'CMPLT', 'CMPEQ', 'WHERE', 'EXP', 'LOG',
                    'SQRT', 'ABS', 'TANH', 'ERF', 'POW', 'SIN', 'COS')


def stage_text(stage, version):
    detail = {'cuda_matmul': lambda: 'x'.join(map(str, stage['tile'])),
              'cuda_reduction': lambda: f"{stage['output_block']}x{stage['reduction_chunk']}",
              'cuda_tree_reduction': lambda: 'x'.join(str(stage[k]) for k in REDUCTION_FIELDS),
              'cuda_tree_row': lambda: str(stage['reduction_chunk'])}
    return (stage['schedule'] + detail.get(stage['schedule'], str)() +
            (('+epilogue' if version >= 5 else '+bias') if stage['fused'] else '') +
            ('' if stage['launched'] else '(empty)'))


def reduce_count(stage):
    shape, axes = stage.get('input_shape'), stage.get('axes')
    elements(shape)
    assert isinstance(axes, list) and axes and all(type(a) is int and 0 <= a < len(shape) for a in axes) and \
        axes == sorted(set(axes)), 'invalid reduction axes'
    kept = [d for i, d in enumerate(shape) if i not in axes]
    assert stage['output_shape'] in (kept, [1 if i in axes else d for i, d in enumerate(shape)]), \
        'reduction output does not match its operand'
    return math.prod(shape[a] for a in axes)


def suffix_reduction(stage):
    """Whether each output reads one contiguous run: neighbouring axes with only extents of 1 after them."""
    axes, shape = stage['axes'], stage['input_shape']
    return all(b == a + 1 for a, b in zip(axes, axes[1:])) and all(d == 1 for d in shape[axes[-1] + 1:])


def must_stage(stage):
    """Whether staged32-reduction has to tile this REDUCE stage: an unfused suffix reduction of a
    stored operand with a nonempty output and domain."""
    return not stage['fused'] and not stage['prologue'] and elements(stage['output_shape']) > 0 and \
        reduce_count(stage) > 0 and suffix_reduction(stage)


def reduction_schedule(stage, policy):
    """What the policy gives a REDUCE stage, recomputed from its recorded shapes, kind and fusion:
    (schedule, *REDUCTION_FIELDS), its launch (block_x, grid_x, shared_bytes), and the text the
    stage's reason has to contain when Default chose the layout for a reason of its own."""
    outputs, terms = elements(stage['output_shape']), reduce_count(stage)
    scalar = (256, -(-outputs // 256), 0)
    if policy in ('baseline', 'scalar-reduction'):
        return SCALAR, scalar, None
    if policy == 'staged32-reduction' and must_stage(stage):
        return STAGED32, (256, -(-outputs // 32), 4224), None
    summed, trailing = stage['reduce_kind'] in (0, 1), suffix_reduction(stage)
    # Over other than trailing axes a tree's lanes read addresses a row apart: none past 1,024
    # outputs, and from 256 outputs only the 32 lanes whose block holds 8 neighbouring outputs.
    if outputs and terms >= 32 and (trailing or outputs <= 1024):
        lanes = 32
        while (trailing or outputs < 256) and lanes < 1024 and outputs * lanes * 2 <= 65536 and lanes * 16 <= terms:
            lanes *= 2
        blocks = 1
        while lanes == 1024 and blocks < 32 and outputs * lanes * blocks * 2 <= 65536 and \
                lanes * blocks * 16 <= terms:
            blocks *= 2
        per_block = 8 if lanes == 32 else 1
        return (('cuda_tree_reduction', per_block, lanes, blocks),
                (per_block * lanes, -(-outputs // per_block) * blocks, 0),
                'reassociated tree sum' if summed else 'exact tree min/max')
    # The scalar path runs a sum or mean in whole blocks of 32 threads, but only of a stored operand.
    if summed and outputs and terms and outputs <= 4096 and outputs % 32 == 0:
        if stage['prologue']:
            return SCALAR, scalar, 'scalar reduction of a fused producer'
        return SCALAR, (32, outputs // 32, 0), ', in 32-thread blocks'
    return SCALAR, scalar, None


def row_threads(columns):
    """The threads of a row group's block: 32, doubled up to 256 while below the row's columns."""
    threads = 32
    while threads < 256 and threads < columns:
        threads *= 2
    return threads


def must_tile(stage, policy):
    """Whether the policy has to tile this stage, recomputed from recorded shapes."""
    if policy in REDUCTION_POLICIES:
        policy = 'default'
    if stage['compute_op'] != 'MATMUL' or policy == 'baseline':
        return False
    a, b = stage['lhs_shape'], stage['rhs_shape']
    if len(a) < 2 or len(b) < 2 or a[-1] == 0 or elements(stage['output_shape']) == 0:
        return False
    m, k, n = a[-2], a[-1], b[-1]
    # A tile blocks and pads the row and the column axis, so it needs both.
    if policy == 'tile16':
        return m >= 2 and n >= 2
    # One size threshold for 2D and batched matmuls: batches * M * N * K.
    return m >= 16 and n >= 16 and elements(stage['output_shape']) * k >= 2 ** 24


def validate_plan(plan, policy, version=2):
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
        assert type(stage['fused']) is bool, 'invalid fused flag'
        schedule, tiled = stage['schedule'], stage['schedule'] == 'cuda_matmul'
        known = ('scalar', 'cuda_matmul', 'cuda_reduction', 'cuda_tree_reduction', 'cuda_tree_row') \
            if version >= 5 else ('scalar', 'cuda_matmul')
        assert schedule in known, 'unknown stage schedule'
        # Default picks the 64x64 register tile for large outputs; tile16 forces 16x16.
        tiles = [[16, 16, 16]] if policy == 'tile16' else [[16, 16, 16], [64, 64, 16]]
        assert (stage['tile'] in tiles) if tiled else stage['tile'] == [0, 0, 0], 'tile does not match schedule'
        if version >= 5:
            fields = tuple(stage.get(k) for k in REDUCTION_FIELDS)
            assert all(type(f) is int for f in fields), 'invalid reduction fields'
        if version >= 5 and stage['compute_op'] == 'REDUCE':
            assert type(stage.get('reduce_kind')) is int and stage['reduce_kind'] in (0, 1, 2, 3), \
                'invalid reduction kind'
            assert type(stage.get('prologue')) is bool, 'invalid prologue flag'
            expected, _, reason = reduction_schedule(stage, policy)
            assert (schedule, *fields) == expected, \
                f'stage reduction does not match its policy: {policy} gives {expected}, plan has {(schedule, *fields)}'
            assert reason is None or reason in stage['reason'], f'Default reduction without its reason: {reason}'
            if policy == 'staged32-reduction' and expected != STAGED32:
                assert 'staged32-reduction not legal' in stage['reason'], \
                    'reduction fallback without a recorded reason'
        elif version >= 5:
            assert 'prologue' not in stage, 'prologue outside a reduction'
            assert not schedule.endswith('_reduction'), 'reduction schedule outside a REDUCE stage'
            if schedule == 'cuda_tree_row':
                # Row groups evaluate their reductions without a compute node.
                out = stage['output_shape']
                assert policy != 'baseline' and stage['compute_op'] is None and not stage['fused'], \
                    'row group outside a non-Baseline elementwise stage'
                # A stage that writes one value per row does not record the row's columns.
                assert len(out) >= 2 and elements(out) and fields[0] == fields[2] == 0 and \
                    fields[1] in ((32, 64, 128, 256) if out[-1] == 1 else (row_threads(out[-1]),)), \
                    'row group fields'
            else:
                assert fields == (0, 0, 0), 'reduction fields do not match schedule'
        if stage['compute_op'] == 'MATMUL':
            a, b, out = stage['lhs_shape'], stage['rhs_shape'], stage['output_shape']
            assert a[-1] == b[0 if len(b) == 1 else -2], 'matmul operands do not agree'
            assert len(a) < 2 or len(b) < 2 or out[-2:] == [a[-2], b[-1]], 'matmul output does not match operands'
        if stage['fused']:
            if version >= 5 and stage['compute_op'] == 'REDUCE':
                assert stage['value_op'] in ('ADD', 'SUB', 'MUL', 'DIV', 'MINIMUM', 'MAXIMUM',
                                              'CMPLT', 'CMPEQ', 'EXP', 'LOG', 'SQRT', 'ABS', 'TANH',
                                              'ERF', 'POW', 'SIN', 'COS'), \
                    'invalid fused reduction epilogue'
            else:
                assert stage['value_op'] in (FUSED_MATMUL_OPS if version >= 5 else ('ADD',)) and \
                    stage['compute_op'] == 'MATMUL', 'invalid fused stage'
            assert policy != 'baseline', 'baseline schedule reports fusion'
        assert tiled == must_tile(stage, policy), 'stage schedule does not match its policy'
        if policy == 'tile16' and stage['compute_op'] == 'MATMUL' and not tiled:
            assert 'tile16 not legal' in stage['reason'], 'scalar fallback without a recorded reason'
    keys = ('destination', 'reads', 'schedule', 'tile') + (REDUCTION_FIELDS if version >= 5 else ())
    for stage, launch in zip(launched, launches):
        if version >= 5:
            assert all(type(launch.get(k)) is int for k in (
                *REDUCTION_FIELDS, 'output_numel', 'block_x', 'grid_x', 'shared_bytes', 'lhs', 'rhs')), \
                'invalid launch fields'
        assert [launch[k] for k in keys] == [stage[k] for k in keys], 'launch differs from stage'
        n = launch['output_numel']
        assert n == elements(stage['output_shape']) and launch['grid_x'] > 0
        geometry = (launch['block_x'], launch['grid_x'], launch['shared_bytes'])
        if stage['schedule'] == 'cuda_matmul':
            assert launch['lhs'] in stage['reads'] and launch['rhs'] in stage['reads'] and launch['shared_bytes'] > 0, \
                'tiled launch operands'
            continue
        assert launch['lhs'] == launch['rhs'] == 0, 'launch operands outside a tile'
        if version < 5:
            assert launch['shared_bytes'] == 0, 'scalar launch is not canonical'
        elif stage['schedule'] == 'cuda_tree_row':
            assert geometry == (stage['reduction_chunk'], n // stage['output_shape'][-1], 0), 'row launch geometry'
        elif stage['compute_op'] == 'REDUCE':
            expected = reduction_schedule(stage, policy)[1]
            label = {'cuda_reduction': 'staged reduction', 'cuda_tree_reduction': 'tree reduction'}.get(
                stage['schedule'], '32-thread block' if expected[0] == 32 else 'scalar reduction')
            assert geometry == expected, f'{label} launch geometry: expected {expected}, launched {geometry}'
        else:
            assert geometry == (256, -(-n // 256), 0), 'scalar launch is not canonical'
    assert plan['tiled_stages'] == sum(s['schedule'] == 'cuda_matmul' for s in launched), 'tiled stage count'
    if version >= 5:
        assert plan['reduction_stages'] == sum(s['schedule'] == 'cuda_reduction' for s in launched), \
            'reduction stage count'
    assert plan['fused_stages'] == sum(s['fused'] for s in stages), 'fused stage count'
    assert plan['logical_scratch_bytes'] == sum(b['bytes'] for b in bindings if b['role'] == 'scratch')
    assert plan['stage_schedules'] == ';'.join(stage_text(s, version) for s in stages), 'stage schedule summary'


def validate(directory, *, require_manifest=False):
    """Check CUDA results. Enforce parent capture.json if present or require_manifest=True.

    Bare executable results without a manifest get structural/timing checks only,
    not content integrity. The same rule applies to validate_cpu.
    """
    _capture.verify_capture_artifacts(directory, require_manifest=require_manifest)
    config = json.loads((directory / 'config.json').read_text())
    version = config['schema_version']
    # Schema 5 plans follow the Default reduction rules of reduction_schedule; schemas 3 and 4 follow others.
    assert version in (1, 2, 5), 'unsupported schema version'
    assert config['status'] == 'passed'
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
            and set(schedules) <= set(SCHEDULES if version == 2 else POLICIES), 'invalid schedule list'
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
            if version >= 2:
                validate_plan(plan, policy, version)
                assert plan['source_file'] not in sources, 'shared source file'
                sources.add(plan['source_file'])
        base = plans[name].get('default')
        for policy, plan in plans[name].items():
            if policy not in REDUCTION_POLICIES or base is None:
                continue
            shape = lambda p: [(s['value_op'], s['output_shape'], s['destination'], s['fused'], s['reads'],
                                s.get('prologue'))
                               for s in p['stages']]
            assert shape(plan) == shape(base), 'reduction policy changed the default partition'
            for stage, other in zip(plan['stages'], base['stages']):
                if stage['compute_op'] != 'REDUCE':
                    assert (stage['schedule'], stage['tile']) == (other['schedule'], other['tile']), \
                        'reduction policy changed a non-reduction schedule'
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
        if version >= 2:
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
        if version >= 2:
            assert (row['stage_schedules'], row['tiled_stages'], row['fused_stages']) == \
                (plan['stage_schedules'], str(plan['tiled_stages']), str(plan['fused_stages'])), \
                'summary stage metadata does not match plan'
        if version >= 5:
            assert row['reduction_stages'] == str(plan['reduction_stages']), 'summary stage metadata does not match plan'
        source_path = (directory / plan['source_file']).resolve()
        assert source_path.is_relative_to(directory.resolve()), 'source outside artifact directory'
        assert len(source_path.read_bytes()) == int(row['source_bytes'])
        values = timings(row, SUMMARY_TIMINGS)
        if 'compile_cache_directory' in config:
            assert isinstance(config['compile_cache_directory'], str), 'invalid NVRTC cache directory'
            assert row.get('nvrtc_cache_hit') in ('0', '1'), 'invalid NVRTC cache hit flag'
            if row['nvrtc_cache_hit'] == '1':
                assert config['compile_cache_directory'] and values['nvrtc_ms'] == 0, 'inconsistent NVRTC cache hit'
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
        names = NUMERIC_CASES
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
        if version >= 2:
            tiles = {policy: 0 for policy in schedules}
            for row in corpus:
                assert row['tiled_stages'].isdigit(), 'invalid corpus tile count'
                tiles[row['schedule']] += int(row['tiled_stages'])
            assert tiles.get('baseline', 0) == 0, 'baseline corpus launched a tile'
            assert tiles.get('tile16', 1) > 0, 'tile16 corpus never launched a tile'
        if version >= 5:
            reduced = {policy: 0 for policy in schedules}
            for row in corpus:
                assert row['reduction_stages'].isdigit(), 'invalid corpus reduction count'
                reduced[row['schedule']] += int(row['reduction_stages'])
            # Only staged32-reduction launches a cuda_reduction, and the corpus has stages it takes.
            for policy, count in reduced.items():
                assert (count > 0) == (policy == 'staged32-reduction'), f'{policy} corpus reduction count: {count}'
    else:
        assert config['corpus_configurations'] == 0
    return len(summary), len(raw)


CPU_SCHEDULES = ('scalar', 'block4', 'block8')
CPU_TIMINGS = ('reference_ms', 'codegen_ms', 'compile_wall_ms', 'first_call_ms', 'call_ms', 'min_call_ms', 'max_call_ms')


def must_block(stage, schedule):
    """Whether a CPU block schedule has to cover this stage: a 2D matmul with K > 0 and one block of outputs."""
    if schedule == 'scalar' or stage['compute_op'] != 'MATMUL':
        return False
    if elements(stage['output_shape']) < int(schedule[5:]):
        return False
    a, b = stage['lhs_shape'], stage['rhs_shape']
    return len(a) == len(b) == 2 and a[-1] > 0


def cpu_stage_text(stage):
    blocked = stage['schedule'] == 'cpu_output_block'
    return (stage['schedule'] + (str(stage['output_block']) if blocked else '') +
            ('+epilogue' if stage['fused'] else '') + ('' if stage['nonempty'] else '(empty)'))


def validate_cpu_plan(plan, schedule, case):
    bindings, stages = plan['bindings'], plan['stages']
    assert [b['argument'] for b in bindings] == list(range(len(bindings)))
    assert [b['shape'] for b in bindings if b['role'] == 'input'] == case['inputs']
    assert [b['shape'] for b in bindings if b['role'] == 'output'] == [case['output']]
    assert all(b['bytes'] == elements(b['shape']) * 4 for b in bindings)
    inputs = sum(b['role'] == 'input' for b in bindings)
    assert plan['stage_count'] == len(stages) and len(bindings) == inputs + len(stages), 'stage count'
    width = 0 if schedule == 'scalar' else int(schedule[5:])
    for index, stage in enumerate(stages):
        destination = stage['destination']
        assert destination == inputs + index, 'stage destination out of order'
        assert bindings[destination]['role'] == ('output' if index + 1 == len(stages) else 'scratch')
        assert bindings[destination]['shape'] == stage['output_shape'], 'stage shape does not match binding'
        assert stage['nonempty'] == (elements(stage['output_shape']) > 0), 'empty stage flag'
        assert stage['reads'] == sorted(set(stage['reads'])) and all(r < destination for r in stage['reads'])
        assert isinstance(stage['reason'], str) and stage['reason'], 'missing schedule reason'
        assert stage['schedule'] in ('scalar', 'cpu_output_block'), 'unknown stage schedule'
        blocked = stage['schedule'] == 'cpu_output_block'
        assert stage['output_block'] == (width if blocked else 0), 'output block does not match schedule'
        if stage['compute_op'] == 'REDUCE':
            reduce_count(stage)
        assert blocked == must_block(stage, schedule), 'stage block does not match its schedule'
        if width and stage['compute_op'] in ('MATMUL', 'REDUCE') and not blocked:
            assert schedule + ' not legal' in stage['reason'], 'block fallback without a recorded reason'
    assert plan['blocked_stages'] == sum(s['schedule'] == 'cpu_output_block' for s in stages), 'blocked stage count'
    assert plan['logical_scratch_bytes'] == sum(b['bytes'] for b in bindings if b['role'] == 'scratch')
    assert plan['stage_schedules'] == ';'.join(map(cpu_stage_text, stages)), 'stage schedule summary'


def expected_cpu_checks(backends, suite, corpus=False):
    """Schema-1 correctness inventory, independent of capture rows and totals.

    Reviewed against special_cases() and numeric_cases.cpp, not generated from
    verify() output. Baseline plans fuse only reduction prologues. A block of W
    outputs requires a 2D matmul with K > 0 whose stage writes at least W
    outputs, one whole group of lanes, so block4 needs 4 outputs and block8
    needs 8; reductions run scalar only. Current optimize rules do not change
    eligibility for these cases.
    Update this inventory deliberately when the suite or eligibility contract
    changes; never infer it from recorded rows.
    --case filters timed workloads only, so it never narrows this inventory.
    """
    assert suite in ('smoke', 'representative'), 'unknown CPU correctness suite'
    kinds = ('sum', 'mean', 'min', 'max')
    # Cases whose matmul stage writes 8 or more outputs, 4 to 7, and none.
    both, block4_only, scalar_only = set(), set(), set()
    if corpus:
        # Only cases with a 2D matmul of positive K block. Vector, batched and
        # K=0 matmuls are excluded, as are reduce_feeds_matmul and
        # batched_attention_like, whose matmuls are vector and batched. The
        # matmul outputs, M x N: mat_mat 2x4, outer_k1 3x4.
        both.update(('matmul_mat_mat', 'matmul_outer_k1'))
        # long_k 2x3, specials 2x2.
        block4_only.update(('matmul_long_k', 'matmul_specials'))
        # matmul_chain has a 2x4 matmul before its 2x2 one;
        # same_input_both_sides is 3x3.
        both.update(('composed_matmul_chain', 'composed_same_input_both_sides'))
        # linear_bias_sum and shared_matmul 3x2, expression_operands 2x2.
        block4_only.update(('composed_linear_bias_sum', 'composed_shared_matmul',
                            'composed_expression_operands'))
        # Fixed HostRandom(20261017) corpus: matmuls 6/18/22 are 2D with K=3,
        # of 3x2, 2x2 and 2x3 outputs; others are vector/batched or K=0. All
        # eight random composed graphs have a positive 2D matmul: 7 is 3x3,
        # 3 is 2x3, 23 and 27 are 2x2.
        both.add('random_7_composed_sum')
        block4_only.update(('random_6_matmul', 'random_18_matmul', 'random_22_matmul',
                            'random_3_composed_max', 'random_23_composed_max',
                            'random_27_composed_max'))
        # Movement into or out of a 2D matmul: K is 3 for reshape, transpose and
        # concat, 4 for slice and pad. reshape and transpose are 2x4 and
        # slice_matmul_result has a 4x4 and a 3x3 matmul; slice_matmul_operand
        # and concat are 3x2 and pad is 2x2.
        both.update(('movement_reshape_matmul_result', 'movement_transpose_matmul_operand',
                     'slice_matmul_result'))
        block4_only.update(('slice_matmul_operand', 'pad_matmul_operand', 'concat_matmul_operand'))
        # Under 4 outputs, so nothing blocks and a corpus capture has no row:
        # matmul_one_by_one and matmul_no_fma (1x1), random_11_composed_mean
        # (3x1), random_15_composed_sum (2x1), random_19_composed_min and
        # random_31_composed_sum (1x2).
    else:
        # 37x37 and 1x8 outputs.
        both = {'matmul-specials-37x37x37', 'matmul-no-fma-1x2x8'}
        scalar_only = {f'tail-{kind}-37x37-axis{axis}' for kind in kinds for axis in (0, 1)}
        scalar_only.add('sum-order-8x3-axis1')
        if suite == 'representative':
            # Outputs of 2x2 and 2x3 take block4 only; matmul_no_fma's one
            # output takes neither.
            block4_only.update(('matmul_specials', 'matmul_long_k'))
            scalar_only.add('matmul_no_fma')
            scalar_only.update(f'reduce_{kind}_{suffix}' for kind in kinds for suffix in (
                'specials', 'signed_zero_columns', 'long_rows', 'middle_rank4', 'empty_output'))
            scalar_only.update(('reduce_sum_empty_domain', 'reduce_mean_empty_domain'))
    assert CPU_SCHEDULES == ('scalar', 'block4', 'block8'), 'the inventory names these schedules'

    def schedules(name):
        return ('scalar',) if name in scalar_only else ('scalar', 'block4') if name in block4_only else CPU_SCHEDULES
    return {(name, backend, schedule, optimize)
            for name in both | block4_only | scalar_only for backend in backends
            for schedule in schedules(name)
            for optimize in (('0', '1') if corpus else ('1',))}


def validate_cpu_checks(rows, backends, total, *, suite, corpus=False):
    keys = {(r['case'], r['backend'], r['schedule'], r['optimize']) for r in rows}
    assert len(keys) == len(rows) == total, 'check row count'
    blocked = dict.fromkeys(CPU_SCHEDULES, 0)
    for row in rows:
        assert row['backend'] in backends and row['schedule'] in CPU_SCHEDULES and row['optimize'] in ('0', '1')
        assert row['correctness'] == 'passed' and row['checked_runs'] == '2', 'unchecked special result'
        assert row['blocked_stages'].isdigit() and int(row['output_elements']) >= 0
        assert row['exact_scalar_bits'] in ('true', 'false')
        assert (row['case'], row['backend'], 'scalar', row['optimize']) in keys, 'block check without its scalar run'
        if row['schedule'] == 'scalar':
            assert row['blocked_stages'] == '0' and row['exact_scalar_bits'] == 'false', 'scalar check metadata'
        else:
            assert row['blocked_stages'] != '0', 'block check that blocked nothing'
        blocked[row['schedule']] += int(row['blocked_stages'])
    assert blocked['block4'] and blocked['block8'], 'special checks never ran a block schedule'
    expected = expected_cpu_checks(backends, suite, corpus)
    missing, unexpected = sorted(expected - keys), sorted(keys - expected)
    label = 'corpus' if corpus else 'special'
    assert not missing and not unexpected, (
        f'{label} configuration coverage mismatch: '
        f'missing={missing[:8]} ({len(missing)} total); '
        f'unexpected={unexpected[:8]} ({len(unexpected)} total)')


def validate_cpu(directory, *, require_manifest=False):
    """Check CPU results with validate's automatic/required parent-manifest policy."""
    _capture.verify_capture_artifacts(directory, require_manifest=require_manifest)
    config = json.loads((directory / 'config.json').read_text())
    assert config['schema_version'] == 1 and config['benchmark'] == 'cpu_schedule' and config['status'] == 'passed'
    assert config['schedules'] == list(CPU_SCHEDULES), 'invalid schedule list'
    backends = config['backends']
    assert backends and len(set(backends)) == len(backends) and set(backends) <= {'c', 'llvm'}, 'invalid backends'
    assert type(config['warmups']) is int and 0 <= config['warmups'] <= 100
    assert type(config['samples']) is int and 1 <= config['samples'] <= 1000
    assert type(config['batch_ms']) is int and 1 <= config['batch_ms'] <= 1000
    assert 'not kernel-only' in config['timing_scope'], 'timing scope must not claim kernel-only time'
    cases = {c['name']: c for c in config['cases']}
    assert cases and len(cases) == len(config['cases']), 'duplicate cases'
    sources = set()
    for name, case in cases.items():
        assert list(case['plans']) == backends, 'case plans do not match backends'
        for backend, plans in case['plans'].items():
            assert list(plans) == list(CPU_SCHEDULES), 'case plans do not match schedules'
            for schedule, plan in plans.items():
                validate_cpu_plan(plan, schedule, case)
                assert plan['source_file'] not in sources, 'shared source file'
                sources.add(plan['source_file'])
            shape = lambda p: [(s['value_op'], s['output_shape'], s['destination'], s['reads']) for s in p['stages']]
            assert all(shape(p) == shape(plans['scalar']) for p in plans.values()), 'schedule changed the partition'
    summary, raw = read_csv(directory / 'summary.csv'), read_csv(directory / 'samples.csv')
    expected = {(name, b, s) for name in cases for b in backends for s in CPU_SCHEDULES}
    summaries = {(r['case'], r['backend'], r['schedule']): r for r in summary}
    assert len(summaries) == len(summary) and set(summaries) == expected, 'summary case/backend/schedule mismatch'
    assert len(raw) == len(expected) * config['samples'], 'raw sample count mismatch'
    groups = {key: [] for key in expected}
    for row in raw:
        key = row['case'], row['backend'], row['schedule']
        assert key in groups, 'raw case/backend/schedule mismatch'
        values = {k: float(row[k]) for k in ('batch_ms', 'call_ms')}
        assert all(math.isfinite(v) and v >= 0 for v in values.values()), 'invalid timing'
        assert row['sample'].isdigit() and row['batch_calls'].isdigit(), 'invalid sample index'
        calls = int(row['batch_calls'])
        assert 1 <= calls <= 4096 and abs(values['batch_ms'] / calls - values['call_ms']) < 2e-9, 'batch timing'
        position = (CPU_SCHEDULES.index(row['schedule']) - int(row['sample'])) % len(CPU_SCHEDULES)
        assert row['order'] == str(position), 'samples are not in rotating paired order'
        groups[key].append(row)
    for key, row in summaries.items():
        case, plan = cases[row['case']], cases[row['case']]['plans'][row['backend']][row['schedule']]
        assert row['correctness'] == 'passed'
        assert (row['kind'], row['size_class'], int(row['seed'])) == (case['kind'], case['size_class'], case['seed'])
        assert int(row['samples']) == config['samples'] and int(row['warmups']) == config['warmups']
        assert int(row['output_elements']) == elements(case['output'])
        assert json.loads(row['output_shape']) == case['output']
        assert [json.loads(s) for s in row['input_shapes'].split(';') if s] == case['inputs']
        assert (row['stage_schedules'], row['blocked_stages'], row['stage_count'], row['logical_scratch_bytes']) == \
            (plan['stage_schedules'], str(plan['blocked_stages']), str(plan['stage_count']),
             str(plan['logical_scratch_bytes'])), 'summary stage metadata does not match plan'
        source = (directory / plan['source_file']).resolve()
        assert source.is_relative_to(directory.resolve()) and len(source.read_bytes()) == int(row['source_bytes'])
        values = timings(row, CPU_TIMINGS)
        selected = groups[key]
        assert {s['sample'] for s in selected} == {str(i) for i in range(config['samples'])}, 'duplicate or missing samples'
        calls = [float(s['call_ms']) for s in selected]
        assert {s['batch_calls'] for s in selected} == {row['batch_calls']}, 'batch size differs from summary'
        paired = {summaries[(row['case'], row['backend'], s)]['batch_calls'] for s in CPU_SCHEDULES}
        assert paired == {row['batch_calls']}, 'paired schedules use different batch sizes'
        assert abs(statistics.median(calls) - values['call_ms']) < 2e-9, 'call median does not match samples'
        assert abs(min(calls) - values['min_call_ms']) < 2e-9 and abs(max(calls) - values['max_call_ms']) < 2e-9
    validate_cpu_checks(read_csv(directory / 'special.csv'), backends, config['special_configurations'],
                        suite=config['suite'])
    if config['verify_corpus']:
        validate_cpu_checks(read_csv(directory / 'corpus.csv'), backends, config['corpus_configurations'],
                            suite=config['suite'], corpus=True)
    else:
        assert config['corpus_configurations'] == 0 and not (directory / 'corpus.csv').exists()
    return len(summary), len(raw)


def validate_cpu_corpus(directory):
    """validate_cpu for a --verify-corpus capture, which must have written its corpus."""
    validate_cpu(directory)
    config = json.loads((directory / 'config.json').read_text())
    assert config['verify_corpus'] is True, 'capture skipped the corpus'
    return config['corpus_configurations']


def cpu_plan(name, backend, schedule, spec):
    """CPU plan metadata in the shape cpu_schedule_bench writes for one matmul or sum stage."""
    if spec[0] == 'reduce':
        shape, axes = spec[1:]
        out = [d for i, d in enumerate(shape) if i not in axes]
        stage = {'value_op': 'REDUCE', 'compute_op': 'REDUCE', 'reduce_kind': 0, 'input_shape': shape,
                 'axes': axes, 'reads': [0]}
        inputs = [shape]
    else:
        a, b = spec
        out = [*a[:-1], b[-1]]
        stage = {'value_op': 'MATMUL', 'compute_op': 'MATMUL', 'lhs_shape': a, 'rhs_shape': b, 'reads': [0, 1]}
        inputs = [a, b]
    stage.update(output_shape=out, fused=False, destination=len(inputs), nonempty=elements(out) > 0)
    blocked = must_block(stage, schedule)
    reason = 'baseline scalar schedule'
    if blocked:
        reason = f'forced strict {schedule[5:]}-output block'
    elif schedule != 'scalar':
        reason += f'; {schedule} not legal: batched or vector matmul'
    stage.update(schedule='cpu_output_block' if blocked else 'scalar',
                 output_block=int(schedule[5:]) if blocked else 0, reason=reason)
    bindings = [{'argument': i, 'role': 'input', 'shape': s, 'bytes': elements(s) * 4} for i, s in enumerate(inputs)]
    bindings.append({'argument': len(inputs), 'role': 'output', 'shape': out, 'bytes': elements(out) * 4})
    return {'source_file': f'{name}.{backend}.{schedule}.{"c" if backend == "c" else "ll"}', 'stage_count': 1,
            'logical_scratch_bytes': 0, 'blocked_stages': int(blocked), 'stage_schedules': cpu_stage_text(stage),
            'bindings': bindings, 'stages': [stage]}


def cpu_check_rows(backends, suite, corpus=False):
    """Synthetic metadata for identity-mutation tests; no compiler execution."""
    return [{'case': name, 'backend': backend, 'schedule': schedule, 'optimize': optimize,
             'output_elements': '1', 'blocked_stages': '0' if schedule == 'scalar' else '1',
             'checked_runs': '2', 'exact_scalar_bits': 'false', 'correctness': 'passed'}
            for name, backend, schedule, optimize in sorted(expected_cpu_checks(backends, suite, corpus),
                key=lambda k: (k[0], k[1], k[3], CPU_SCHEDULES.index(k[2])))]


class CpuArtifactTests(unittest.TestCase):
    shapes = {'odd': ([9, 21], [21, 13]), 'batched': ([2, 3, 4], [2, 4, 5]), 'suffix': ('reduce', [17, 33], [1]),
              'apart': ('reduce', [5, 6, 7], [0, 2])}

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='cpu-artifacts-')
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        backends = ['c', 'llvm']
        self.config = {'schema_version': 1, 'benchmark': 'cpu_schedule', 'status': 'passed',
                       'schedules': list(CPU_SCHEDULES), 'backends': backends, 'warmups': 0, 'samples': 3,
                       'suite': 'smoke', 'batch_ms': 10, 'timing_scope': 'public run_into latency; not kernel-only',
                       'verify_corpus': False, 'corpus_configurations': 0, 'cases': []}
        self.summary, self.raw, self.special = [], [], []
        for seed, (name, spec) in enumerate(self.shapes.items()):
            plans = {b: {s: cpu_plan(name, b, s, spec) for s in CPU_SCHEDULES} for b in backends}
            inputs = [spec[1]] if spec[0] == 'reduce' else list(spec)
            output = plans['c']['scalar']['bindings'][-1]['shape']
            self.config['cases'].append({'name': name, 'kind': 'matmul', 'size_class': 'small', 'seed': seed,
                                         'inputs': inputs, 'output': output, 'plans': plans})
            for backend in backends:
                for k, schedule in enumerate(CPU_SCHEDULES):
                    plan = plans[backend][schedule]
                    (self.directory / plan['source_file']).write_bytes(b'code')
                    calls = [0.5, 0.25, 1.0]
                    self.summary.append({'case': name, 'kind': 'matmul', 'size_class': 'small', 'backend': backend,
                        'schedule': schedule, 'seed': str(seed),
                        'input_shapes': ';'.join(json.dumps(s, separators=(',', ':')) for s in inputs),
                        'output_shape': json.dumps(output, separators=(',', ':')), 'warmups': '0', 'samples': '3',
                        'batch_calls': '4', 'output_elements': str(elements(output)), 'stage_count': '1',
                        'logical_scratch_bytes': '0', 'source_bytes': '4', 'reference_ms': '1', 'codegen_ms': '1',
                        'compile_wall_ms': '100', 'first_call_ms': '1', 'call_ms': '0.5', 'min_call_ms': '0.25',
                        'max_call_ms': '1.0', 'correctness': 'passed', 'stage_schedules': plan['stage_schedules'],
                        'blocked_stages': str(plan['blocked_stages'])})
                    for sample, call in enumerate(calls):
                        self.raw.append({'case': name, 'backend': backend, 'schedule': schedule, 'sample': str(sample),
                                         'batch_calls': '4', 'batch_ms': str(call * 4), 'call_ms': str(call),
                                         'order': str((k - sample) % 3)})
        self.special = cpu_check_rows(backends, 'smoke')
        self.corpus = []
        self.config['special_configurations'] = len(self.special)

    def check(self, change=None):
        config, summary, raw, special = copy.deepcopy((self.config, self.summary, self.raw, self.special))
        if change:
            change(config, summary, raw, special)
        (self.directory / 'config.json').write_text(json.dumps(config))
        for name, rows in [('summary.csv', summary), ('samples.csv', raw), ('special.csv', special)] + (
                [('corpus.csv', self.corpus)] if config['verify_corpus'] else []):
            with (self.directory / name).open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        return validate_cpu(self.directory)

    def rejects(self, message, change):
        with self.assertRaisesRegex(AssertionError, message):
            self.check(change)

    def plan(self, config, name, backend, schedule):
        return next(c for c in config['cases'] if c['name'] == name)['plans'][backend][schedule]

    def test_valid_artifacts(self):
        self.assertEqual(self.check(), (24, 72))
        self.assertEqual(self.plan(self.config, 'odd', 'llvm', 'block8')['stage_schedules'], 'cpu_output_block8')
        self.assertEqual(self.plan(self.config, 'apart', 'c', 'block4')['stage_schedules'], 'scalar')

    def test_schedule_must_match_contract(self):
        def force(name, schedule, blocked):
            def change(c, s, r, k):
                stage = self.plan(c, name, 'c', schedule)['stages'][0]
                stage.update(schedule='cpu_output_block' if blocked else 'scalar',
                             output_block=int(schedule[5:]) if blocked and schedule != 'scalar' else 0)
            return change
        for name, schedule, blocked in (('odd', 'block4', False), ('suffix', 'block8', True),
                                        ('batched', 'block4', True), ('apart', 'block8', True)):
            with self.subTest(name=name, schedule=schedule):
                self.rejects('does not match its schedule', force(name, schedule, blocked))
        self.rejects('output block', lambda c, s, r, k:
                     self.plan(c, 'odd', 'c', 'block4')['stages'][0].__setitem__('output_block', 8))
        self.rejects('does not match its schedule', force('odd', 'scalar', True))
        self.rejects('without a recorded reason', lambda c, s, r, k:
                     self.plan(c, 'batched', 'llvm', 'block8')['stages'][0].__setitem__('reason', 'scalar'))
        self.rejects('blocked stage count', lambda c, s, r, k:
                     self.plan(c, 'odd', 'c', 'block4').__setitem__('blocked_stages', 0))
        self.rejects('changed the partition', lambda c, s, r, k:
                     self.plan(c, 'odd', 'c', 'block4')['stages'][0].__setitem__('reads', [1]))

    def test_fused_reduction_never_blocks(self):
        def fuse(name, value_op, blocked=False):
            def change(c, s, r, k):
                for schedule in CPU_SCHEDULES:
                    plan = self.plan(c, name, 'c', schedule)
                    plan['stages'][0].update(value_op=value_op, fused=True)
                    if blocked and schedule != 'scalar':
                        plan['stages'][0].update(schedule='cpu_output_block', output_block=int(schedule[5:]))
                    plan['stage_schedules'] = cpu_stage_text(plan['stages'][0])
                for row in s:
                    if row['case'] == name and row['backend'] == 'c':
                        row['stage_schedules'] = self.plan(c, name, 'c', row['schedule'])['stage_schedules']
            return change
        self.check(fuse('odd', 'MAXIMUM'))
        self.rejects('does not match its schedule', fuse('suffix', 'SQRT', True))

    def test_summary_and_samples(self):
        for key, value, message in (('blocked_stages', '0', 'summary stage metadata'),
                                    ('call_ms', '0.25', 'median'), ('max_call_ms', '0.5', ''),
                                    ('batch_calls', '8', 'batch size'), ('first_call_ms', 'NaN', 'invalid timing'),
                                    ('compile_wall_ms', '-1', 'invalid timing')):
            with self.subTest(key=key):
                self.rejects(message, lambda c, s, r, k: s[1].__setitem__(key, value))
        for change, message in (({'order': '2'}, 'paired order'), ({'call_ms': '0.3'}, 'batch timing'),
                                ({'sample': '2', 'order': '1'}, 'duplicate or missing'),
                                ({'schedule': 'block16'}, 'mismatch')):
            with self.subTest(raw=change):
                self.rejects(message, lambda c, s, r, k: r[0].update(change))
        self.rejects('timing scope', lambda c, s, r, k: c.__setitem__('timing_scope', 'kernel-only'))
        self.rejects('summary case', lambda c, s, r, k: s.pop())

    def test_special_checks(self):
        for change, message in ((lambda c, s, r, k: k[1].__setitem__('checked_runs', '1'), 'unchecked'),
                                (lambda c, s, r, k: k.pop(0), 'row count|without its scalar'),
                                (lambda c, s, r, k: k[1].__setitem__('blocked_stages', '0'), 'blocked nothing'),
                                (lambda c, s, r, k: k[0].__setitem__('exact_scalar_bits', 'true'), 'scalar check')):
            with self.subTest(message=message):
                self.rejects(message, change)
        def unblocked(c, s, r, k):
            k[:] = [row for row in k if row['schedule'] != 'block8']
            c['special_configurations'] = len(k)
        self.rejects('never ran a block', unblocked)

    def test_special_checks_require_every_configured_backend(self):
        for missing_case in (None, 'tail-sum-37x37-axis0'):
            def omit_backend(config, summary, raw, special):
                special[:] = [row for row in special if not (
                    row['backend'] == 'llvm' and
                    (missing_case is None or row['case'] == missing_case))]
                config['special_configurations'] = len(special)
            with self.subTest(missing_case=missing_case):
                self.rejects('configuration coverage', omit_backend)

    def test_single_backend_checks_remain_valid(self):
        rows = [row for row in self.special if row['backend'] == 'c']
        validate_cpu_checks(rows, ['c'], len(rows), suite='smoke')


    def test_expected_inventory_contract(self):
        for suite, count in (('smoke', 15), ('representative', 42)):
            for backends in (['c'], ['llvm'], ['c', 'llvm']):
                with self.subTest(suite=suite, backends=backends):
                    for corpus, per_backend in ((False, count), (True, 104)):
                        rows = cpu_check_rows(backends, suite, corpus)
                        self.assertEqual(len(rows), per_backend * len(backends))
                        validate_cpu_checks(rows, backends, len(rows), suite=suite, corpus=corpus)
        special = expected_cpu_checks(['c'], 'representative')
        self.assertIn(('reduce_min_empty_output', 'c', 'scalar', '1'), special)
        self.assertNotIn(('reduce_min_empty_output', 'c', 'block4', '1'), special)
        corpus = expected_cpu_checks(['c'], 'smoke', True)
        for name in ('matmul_k0', 'matmul_batch_both', 'reduce_sum_outer_unsorted_keepdims',
                     'reduce_sum_empty_axes_identity', 'reduce_sum_empty_domain', 'random_13_reduce_min',
                     'reduce_sum_one_element', 'composed_batched_attention_like'):
            self.assertFalse(any(key[0] == name for key in corpus), name)
        # A block needs one whole group of outputs: 8 of matmul_chain's, 6 of
        # random_6_matmul's, 1 of matmul_no_fma's.
        self.assertIn(('composed_matmul_chain', 'c', 'block8', '0'), corpus)
        self.assertIn(('random_6_matmul', 'c', 'block4', '0'), corpus)
        self.assertNotIn(('random_6_matmul', 'c', 'block8', '0'), corpus)
        self.assertFalse(any(key[0] == 'matmul_no_fma' for key in corpus))
        self.assertIn(('matmul_long_k', 'c', 'block4', '1'), special)
        self.assertNotIn(('matmul_long_k', 'c', 'block8', '1'), special)
        self.assertEqual({key[2] for key in special if key[0] == 'matmul_no_fma'}, {'scalar'})
        self.assertIn(('tail-sum-37x37-axis0', 'c', 'scalar', '1'), special)
        self.assertNotIn(('tail-sum-37x37-axis0', 'c', 'block4', '1'), special)

    def test_missing_whole_case_and_schedule_optimization_pairs(self):
        for corpus in (False, True):
            for suite in ('smoke', 'representative'):
                original = cpu_check_rows(['c', 'llvm'], suite, corpus)
                name = 'matmul_mat_mat' if corpus else 'matmul-specials-37x37x37'
                for schedule, optimize in ((None, None), ('block4', '1'), ('block8', '0' if corpus else '1')):
                    rows = [r for r in original if not (r['case'] == name and
                            (schedule is None or (r['schedule'], r['optimize']) == (schedule, optimize)))]
                    with self.subTest(corpus=corpus, suite=suite, schedule=schedule, optimize=optimize), \
                         self.assertRaisesRegex(AssertionError, 'coverage mismatch: missing=.*' + name):
                        # Totals are deliberately repaired, and other cases still block.
                        validate_cpu_checks(rows, ['c', 'llvm'], len(rows), suite=suite, corpus=corpus)

    def test_duplicate_and_unexpected_configurations(self):
        for corpus in (False, True):
            original = cpu_check_rows(['c'], 'representative', corpus)
            rows = original + [dict(original[0])]
            with self.subTest(corpus=corpus), self.assertRaisesRegex(AssertionError, 'check row count'):
                validate_cpu_checks(rows, ['c'], len(rows), suite='representative', corpus=corpus)
            for name, schedule, optimize in (('invented', 'scalar', '1'),
                    ('reduce_sum_empty_domain', 'scalar', '0'),
                    ('reduce_min_empty_output', 'block4', '1')):
                row = dict(original[0], case=name, schedule='scalar', optimize=optimize,
                           blocked_stages='0', exact_scalar_bits='false')
                rows = original + [row]
                if schedule != 'scalar':
                    rows = [r for r in rows if r['case'] != name] + [row, dict(row, schedule=schedule, blocked_stages='1')]
                with self.subTest(corpus=corpus, name=name), \
                     self.assertRaisesRegex(AssertionError, 'coverage mismatch:.*unexpected=.*' + name):
                    validate_cpu_checks(rows, ['c'], len(rows), suite='representative', corpus=corpus)

    def test_artifact_dispatch_checks_independent_inventories(self):
        def omit_special(c, s, r, rows):
            rows[:] = [x for x in rows if x['case'] != 'tail-sum-37x37-axis0']
            c['special_configurations'] = len(rows)
        self.rejects('special configuration coverage', omit_special)
        self.corpus = cpu_check_rows(['c', 'llvm'], 'smoke', True)
        self.config.update(verify_corpus=True, corpus_configurations=len(self.corpus))
        self.assertEqual(self.check(), (24, 72))
        self.corpus = [r for r in self.corpus if r['case'] != 'matmul_mat_mat']
        self.config['corpus_configurations'] = len(self.corpus)
        self.rejects('corpus configuration coverage', lambda *args: None)

    def test_corpus_capture(self):
        """validate_cpu_corpus, which the example.cpu_schedule_bench.corpus ctest runs on a real capture."""
        def capture(corpus):
            self.corpus = corpus
            self.config.update(verify_corpus=True, corpus_configurations=len(corpus))
            self.check()
            return validate_cpu_corpus(self.directory)
        rows = cpu_check_rows(['c', 'llvm'], 'smoke', True)
        self.assertEqual(capture(rows), 2 * 104)
        missing = [r for r in rows if (r['case'], r['optimize']) != ('slice_matmul_result', '0')]
        with self.assertRaisesRegex(AssertionError, r'missing=\[.*slice_matmul_result.*\(6 total\)'):
            capture(missing)
        scalar = dict(rows[0], case='gather_grad', schedule='scalar', optimize='1', blocked_stages='0')
        unexpected = rows + [scalar, dict(scalar, schedule='block4', blocked_stages='1')]
        with self.assertRaisesRegex(AssertionError, r'unexpected=\[.*gather_grad.*\(2 total\)'):
            capture(unexpected)
        # A block of 8 on a matmul of 6 outputs is not in the inventory.
        narrow = next(r for r in rows if (r['case'], r['schedule']) == ('random_6_matmul', 'block4'))
        with self.assertRaisesRegex(AssertionError, r'unexpected=\[.*random_6_matmul.*block8.*\(1 total\)'):
            capture(rows + [dict(narrow, schedule='block8')])
        # A bench that ignores --verify-corpus writes a valid capture without one.
        self.config.update(verify_corpus=False, corpus_configurations=0)
        (self.directory / 'corpus.csv').unlink()
        self.check()
        with self.assertRaisesRegex(AssertionError, 'skipped the corpus'):
            validate_cpu_corpus(self.directory)


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='artifacts-')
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

    def test_nvrtc_cache_metadata(self):
        def cached(config, summary, raw):
            config['compile_cache_directory'] = 'shared-cache'
            for row in summary:
                row.update(nvrtc_cache_hit='1', nvrtc_ms='0')
        self.check(cached)
        for flag, elapsed, directory in (('2', '0', 'cache'), ('1', '1', 'cache'), ('1', '0', '')):
            def invalid(config, summary, raw):
                cached(config, summary, raw)
                config['compile_cache_directory'] = directory
                summary[0].update(nvrtc_cache_hit=flag, nvrtc_ms=elapsed)
            with self.subTest(flag=flag, elapsed=elapsed, directory=directory), self.assertRaises(AssertionError):
                self.check(invalid)


def schedule_plan(name, policy, a, b, bias=None, version=2):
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
        stage['reason'] = 'matmul below measured tile threshold'
    stages = [stage]
    if bias and policy == 'baseline':
        stages.append({'value_op': 'ADD', 'output_shape': out, 'compute_op': None, 'fused': False,
                       'schedule': 'scalar', 'tile': [0, 0, 0], 'reads': [2, 3], 'launched': True,
                       'reason': 'baseline scalar schedule'})
    elif bias:
        suffix = '; fused matmul epilogue' if version >= 5 else '; fused matmul bias'
        stage.update(value_op='ADD', fused=True, reads=[0, 1, 2], reason=stage['reason'] + suffix)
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
            'stage_schedules': ';'.join(stage_text(s, version) for s in stages),
            'bindings': bindings, 'stages': stages, 'launches': launches}


def reduction_plan(name, policy, shape, axes, *, kind=0, epilogue=None, prologue=False, keep=False):
    """Schema 5 plan metadata in the shape cuda_bench writes for one reduction of one input over axes."""
    out = [1 if i in axes else d for i, d in enumerate(shape)] if keep else \
        [d for i, d in enumerate(shape) if i not in axes]
    n, count = elements(out), math.prod(shape[a] for a in axes)
    stage = {'value_op': epilogue or 'REDUCE', 'output_shape': out, 'compute_op': 'REDUCE', 'fused': epilogue is not None,
             'reduce_kind': kind, 'prologue': prologue, 'input_shape': shape, 'axes': axes, 'tile': [0, 0, 0],
             'destination': 1, 'reads': [0] if n and count else [], 'launched': n > 0}
    (schedule, *fields), (block_x, grid_x, shared), chosen = reduction_schedule(stage, policy)
    if policy == 'baseline':
        reason = 'baseline scalar schedule'
    elif policy == 'scalar-reduction':
        reason = 'forced strict 256-thread scalar reduction'
    elif schedule == 'cuda_reduction':
        reason = 'forced strict 32x32 staged suffix reduction'
    else:
        reason = {None: 'reduction below tree threshold',
                  ', in 32-thread blocks': 'reduction below tree threshold, in 32-thread blocks'}.get(chosen, chosen)
        reason += '; fused reduction epilogue' * (epilogue is not None) + '; fused reduction prologue' * prologue
        if policy == 'staged32-reduction':
            illegal = 'fused stage' if epilogue else 'fused prologue' if prologue else 'empty output' if not n else \
                'empty reduction' if not count else 'not a contiguous suffix reduction'
            reason += f'; staged32-reduction not legal: {illegal}'
    layout = dict(zip(REDUCTION_FIELDS, fields), schedule=schedule)
    stage.update(layout, reason=reason)
    launches = [{'entry': 'kernel_stage_0', 'grid_x': grid_x, 'block_x': block_x, 'output_numel': n, 'destination': 1,
                 'reads': stage['reads'], 'tile': [0, 0, 0], **layout, 'lhs': 0, 'rhs': 0,
                 'shared_bytes': shared}] if n else []
    bindings = [{'argument': 0, 'role': 'input', 'shape': shape, 'bytes': elements(shape) * 4},
                {'argument': 1, 'role': 'output', 'shape': out, 'bytes': n * 4}]
    return {'source_file': f'{name}.{policy}.cu', 'launch_count': len(launches), 'logical_scratch_bytes': 0,
            'tiled_stages': 0, 'fused_stages': int(epilogue is not None),
            'reduction_stages': int(schedule == 'cuda_reduction' and n > 0),
            'stage_schedules': stage_text(stage, 5), 'bindings': bindings, 'stages': [stage], 'launches': launches}


def schema5_plan(name, policy, a, b, bias=None):
    """schedule_plan with the schema 5 reduction fields and canonical scalar grids."""
    plan = schedule_plan(name, policy, a, b, bias, version=5)
    for item in plan['stages'] + plan['launches']:
        item.update(dict.fromkeys(REDUCTION_FIELDS, 0))
    for launch in plan['launches']:
        if launch['schedule'] == 'scalar':
            launch['grid_x'] = -(-launch['output_numel'] // 256)
    plan['reduction_stages'] = 0
    return plan


class ScheduleArtifactTests(ArtifactTests):
    """Schema 2: paired schedules with actual per-stage plans."""
    version, policies = 2, SCHEDULES
    shapes = {'small': ([17, 31], [31, 33], None), 'bias': ([17, 31], [31, 33], [33]),
              'vector': ([31], [31, 33], None), 'large': ([512, 512], [512, 512], [512])}

    def make(self, name, policy, spec):
        if spec[0] == 'reduce':
            return reduction_plan(name, policy, *spec[1:])
        return schema5_plan(name, policy, *spec) if self.version >= 5 else schedule_plan(name, policy, *spec)

    def setUp(self):
        super().setUp()
        schedules = list(self.policies)
        self.config.update(schema_version=self.version, schedule=','.join(schedules), schedules=schedules,
                           verify_corpus=True, corpus_configurations=0, cases=[])
        self.summary, self.raw, self.corpus = [], [], []
        for seed, (name, spec) in enumerate(self.shapes.items()):
            plans = {policy: self.make(name, policy, spec) for policy in schedules}
            output = plans['baseline']['bindings'][-1]['shape']
            reduction = spec[0] == 'reduce'
            kind = 'reduction' if reduction else 'matmul'
            inputs = [spec[1]] if reduction else [x for x in spec if x]
            self.config['cases'].append({'name': name, 'kind': kind, 'size_class': 'small', 'seed': seed,
                'reference': 'host' if reduction else 'strict_matmul', 'inputs': inputs, 'output': output,
                'plans': plans})
            for k, policy in enumerate(schedules):
                plan = plans[policy]
                (self.directory / plan['source_file']).write_bytes(b'code')
                for mode in ('allocate', 'reuse'):
                    row = {'case': name, 'kind': kind, 'size_class': 'small', 'path': policy, 'mode': mode,
                           'seed': str(seed), 'input_shapes': ';'.join(json.dumps(s, separators=(',', ':')) for s in inputs),
                           'output_shape': json.dumps(output, separators=(',', ':')), 'warmups': '0', 'samples': '2',
                           'output_elements': str(elements(output)), 'launch_count': str(plan['launch_count']),
                           'logical_scratch_bytes': str(plan['logical_scratch_bytes']), 'source_bytes': '4',
                           **{key: '0.1' for key in SUMMARY_TIMINGS}, 'compile_wall_ms': '1', 'first_wall_ms': '1',
                           'wall_ms': '1.5', 'correctness': 'passed', 'stage_schedules': plan['stage_schedules'],
                           'tiled_stages': str(plan['tiled_stages']), 'fused_stages': str(plan['fused_stages'])}
                    if self.version >= 5:
                        row['reduction_stages'] = str(plan['reduction_stages'])
                    self.summary.append(row)
                    for sample in range(2):
                        self.raw.append({'case': name, 'path': policy, 'mode': mode, 'sample': str(sample),
                            **{key: '0.1' for key in CALL_TIMINGS}, 'wall_ms': str(sample + 1),
                            'order': str((k - sample) % len(schedules))})
        # The corpus checks every numeric case, not the timed workloads above.
        for name in sorted(NUMERIC_CASES):
            for policy in schedules:
                for optimize in ('0', '1'):
                    for mode in ('allocate', 'reuse'):
                        self.corpus.append({'case': name, 'schedule': policy, 'optimize': optimize, 'mode': mode,
                            'output_elements': '1', 'checked_runs': '2',
                            'tiled_stages': str(int(policy == 'tile16' and name.startswith('matmul_'))),
                            'correctness': 'passed'})
                        if self.version >= 5:
                            reduced = policy == 'staged32-reduction' and name.startswith('reduce_')
                            self.corpus[-1]['reduction_stages'] = str(int(reduced))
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

    def test_default_policy_tiles_batched_matmuls(self):
        for a, b, out, tiled in (([4, 256, 64], [4, 64, 256], [4, 256, 256], True),
                                 ([4, 256, 63], [4, 63, 256], [4, 256, 256], False),
                                 ([256, 256], [256, 256], [256, 256], True),
                                 ([256, 255], [255, 256], [256, 256], False),
                                 ([4096, 64], [64, 4096], [4096, 4096], True),
                                 ([15, 4096], [4096, 1024], [15, 1024], False),
                                 ([64, 1, 512], [512, 512], [64, 1, 512], False),
                                 ([2, 1, 128, 256], [3, 256, 128], [2, 3, 128, 128], True)):
            stage = {'compute_op': 'MATMUL', 'lhs_shape': a, 'rhs_shape': b, 'output_shape': out}
            self.assertEqual(must_tile(stage, 'default'), tiled, (a, b))
        plan = schedule_plan('batched', 'default', [4, 256, 64], [4, 64, 256])
        for item in (plan['stages'][0], plan['launches'][0]):
            item.update(schedule='scalar', tile=[0, 0, 0])
        with self.assertRaisesRegex(AssertionError, 'does not match its policy'):
            validate_plan(plan, 'default')

    def test_tile16_policy_needs_two_rows_and_columns(self):
        for a, b, out, tiled in (([2, 512], [512, 2], [2, 2], True),
                                 ([17, 31], [31, 33], [17, 33], True),
                                 ([1, 512], [512, 512], [1, 512], False),
                                 ([512, 512], [512, 1], [512, 1], False),
                                 ([4, 1, 64], [4, 64, 32], [4, 1, 32], False)):
            stage = {'compute_op': 'MATMUL', 'lhs_shape': a, 'rhs_shape': b, 'output_shape': out}
            self.assertEqual(must_tile(stage, 'tile16'), tiled, (a, b))
        plan = schedule_plan('row', 'tile16', [1, 512], [512, 512])
        validate_plan(plan, 'tile16')
        for item in (plan['stages'][0], plan['launches'][0]):
            item.update(schedule='cuda_matmul', tile=[16, 16, 16])
        plan['launches'][0].update(rhs=1, shared_bytes=2048)
        plan['tiled_stages'] = 1
        with self.assertRaisesRegex(AssertionError, 'does not match its policy'):
            validate_plan(plan, 'tile16')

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
        def skip_family(c, s, r, k):
            k[:] = [row for row in k if not row['case'].startswith('gather_')]
            c['corpus_configurations'] = len(k)
        self.rejects('every schedule', skip_family)
        baseline = next(i for i, x in enumerate(self.corpus) if x['schedule'] == 'baseline')
        self.rejects('baseline corpus', lambda c, s, r, k: k[baseline].__setitem__('tiled_stages', '1'))
        def untiled(c, s, r, k):
            for row in k:
                if row['schedule'] == 'tile16':
                    row['tiled_stages'] = '0'
        self.rejects('never launched', untiled)


class ReductionArtifactTests(ScheduleArtifactTests):
    """Schema 5: Default's trees and 32-thread blocks, the forced scalar and 32x32 reductions, and
    fused stages that end in +epilogue."""
    version, policies = 5, POLICIES
    shapes = {**ScheduleArtifactTests.shapes, 'suffix': ('reduce', [33, 70], [1]),
              'prefix': ('reduce', [70, 33], [0]), 'short': ('reduce', [64, 16], [1]),
              'strided': ('reduce', [2, 40, 1024], [1]), 'empty': ('reduce', [0, 3], [1])}
    # Layouts written out by hand: schedule, the reduction fields, block_x, outputs per block, shared bytes.
    SCALAR256 = ('scalar', 0, 0, 0, 256, 256, 0)
    BLOCK32 = ('scalar', 0, 0, 0, 32, 32, 0)
    STAGED = ('cuda_reduction', 32, 32, 0, 256, 32, 4224)
    TREE32 = ('cuda_tree_reduction', 8, 32, 1, 256, 8, 0)

    def test_valid_artifacts_and_schedule_labels(self):
        self.assertEqual(self.check(), (90, 180))
        self.assertEqual(self.plan(self.config, 'bias', 'tile16')['stage_schedules'], 'cuda_matmul16x16x16+epilogue')
        tree, staged = 'cuda_tree_reduction8x32x1', 'cuda_reduction32x32'
        labels = {name: [self.plan(self.config, name, policy)['stage_schedules'] for policy in POLICIES]
                  for name in ('suffix', 'prefix', 'short', 'strided', 'empty')}
        self.assertEqual(labels, {'suffix': ['scalar', tree, tree, 'scalar', staged],
                                  'prefix': ['scalar', tree, tree, 'scalar', tree],
                                  'short': ['scalar', 'scalar', 'scalar', 'scalar', staged],
                                  'strided': ['scalar'] * 5, 'empty': ['scalar(empty)'] * 5})
        for (name, policy), geometry in {('suffix', 'baseline'): (256, 1, 0), ('suffix', 'default'): (256, 5, 0),
                                         ('suffix', 'staged32-reduction'): (256, 2, 4224),
                                         ('prefix', 'staged32-reduction'): (256, 5, 0),
                                         ('short', 'default'): (32, 2, 0), ('short', 'tile16'): (32, 2, 0),
                                         ('short', 'scalar-reduction'): (256, 1, 0),
                                         ('short', 'staged32-reduction'): (256, 2, 4224),
                                         ('strided', 'baseline'): (256, 8, 0), ('strided', 'default'): (32, 64, 0),
                                         ('strided', 'staged32-reduction'): (32, 64, 0)}.items():
            launch = self.plan(self.config, name, policy)['launches'][0]
            self.assertEqual((launch['block_x'], launch['grid_x'], launch['shared_bytes']), geometry, (name, policy))
        for policy in REDUCTION_POLICIES:
            self.assertEqual(self.plan(self.config, 'large', policy)['tiled_stages'], 1)

    def test_default_reduction_model(self):
        """reduction_schedule, which builds the fixtures, against layouts and launches written out by hand."""
        tree, scalar = 'cuda_tree_reduction', ('scalar', 0, 0, 0)
        for shape, axes, options, layout, geometry in (
                # Trees over trailing axes: 32 lanes, doubled while 64K threads and 16 terms a lane allow.
                ([33, 70], [1], {}, (tree, 8, 32, 1), (256, 5, 0)),
                ([64, 32], [1], {}, (tree, 8, 32, 1), (256, 8, 0)),
                ([67, 59], [1], {'epilogue': 'ADD'}, (tree, 8, 32, 1), (256, 9, 0)),
                ([4096, 256], [1], {}, (tree, 8, 32, 1), (256, 512, 0)),
                ([257, 513], [1], {}, (tree, 1, 64, 1), (64, 257, 0)),
                ([1024, 1024], [1], {'kind': 1}, (tree, 1, 64, 1), (64, 1024, 0)),
                ([1024, 1024], [1], {'kind': 3}, (tree, 1, 64, 1), (64, 1024, 0)),
                ([64, 8192], [1], {}, (tree, 1, 1024, 1), (1024, 64, 0)),
                ([64, 65536], [1], {'prologue': True}, (tree, 1, 1024, 1), (1024, 64, 0)),
                # One output splits over blocks once its tree has 1024 lanes.
                ([4194304], [0], {'kind': 1, 'prologue': True}, (tree, 1, 1024, 32), (1024, 32, 0)),
                ([1023, 1025], [0, 1], {}, (tree, 1, 1024, 32), (1024, 32, 0)),
                ([1, 65536], [1], {'keep': True}, (tree, 1, 1024, 8), (1024, 8, 0)),
                # Over other axes: any lanes below 256 outputs, 32 from there, no tree past 1,024.
                ([70, 33], [0], {}, (tree, 8, 32, 1), (256, 5, 0)),
                ([3, 70, 11], [1], {'kind': 1, 'keep': True}, (tree, 8, 32, 1), (256, 5, 0)),
                ([33, 65, 17], [0, 2], {'kind': 3}, (tree, 1, 64, 1), (64, 65, 0)),
                ([2048, 128], [0], {}, (tree, 1, 256, 1), (256, 128, 0)),
                ([2048, 255], [0], {}, (tree, 1, 256, 1), (256, 255, 0)),
                ([2048, 256], [0], {}, (tree, 8, 32, 1), (256, 32, 0)),
                ([2048, 512], [0], {}, (tree, 8, 32, 1), (256, 64, 0)),
                ([2048, 512], [0], {'kind': 2}, (tree, 8, 32, 1), (256, 64, 0)),
                ([2048, 1024], [0], {}, (tree, 8, 32, 1), (256, 128, 0)),
                # The scalar path in 32-thread blocks: a sum or mean of at most 4,096 outputs that 32 divides.
                ([2048, 1056], [0], {}, scalar, (32, 33, 0)),
                ([16, 256, 128], [1], {}, scalar, (32, 64, 0)),
                ([64, 16], [1], {}, scalar, (32, 2, 0)),
                ([64, 31], [1], {'kind': 1, 'epilogue': 'SQRT'}, scalar, (32, 2, 0)),
                ([4096, 16], [1], {}, scalar, (32, 128, 0)),
                # The scalar path in 256-thread blocks.
                ([8192, 16], [1], {}, scalar, (256, 32, 0)),
                ([33, 16], [1], {}, scalar, (256, 1, 0)),
                ([17, 31], [0], {}, scalar, (256, 1, 0)),
                ([31, 37, 41], [1], {'kind': 1, 'keep': True}, scalar, (256, 5, 0)),
                ([64, 16], [1], {'kind': 2}, scalar, (256, 1, 0)),
                ([64, 16], [1], {'prologue': True}, scalar, (256, 1, 0)),
                ([64, 0], [1], {}, scalar, (256, 1, 0))):
            for policy in ('default', 'tile16'):
                with self.subTest(shape=shape, axes=axes, options=options, policy=policy):
                    plan = reduction_plan('model', policy, shape, axes, **options)
                    stage, launch = plan['stages'][0], plan['launches'][0]
                    self.assertEqual((stage['schedule'], *(stage[k] for k in REDUCTION_FIELDS)), layout)
                    self.assertEqual((launch['block_x'], launch['grid_x'], launch['shared_bytes']), geometry)
                    validate_plan(plan, policy, 5)

    def force(self, name, policy, layout):
        """Rewrites one plan's stage, launch, counts and labels to one of the layouts written out above."""
        schedule, block, chunk, blocks, threads, per_block, shared = layout
        def change(c, s, r, k):
            plan = self.plan(c, name, policy)
            n = elements(plan['stages'][0]['output_shape'])
            fields = {'schedule': schedule, 'output_block': block, 'reduction_chunk': chunk, 'reduction_blocks': blocks}
            plan['stages'][0].update(fields)
            for launch in plan['launches']:
                launch.update(fields, block_x=threads, grid_x=-(-n // per_block), shared_bytes=shared)
            plan['reduction_stages'] = int(schedule == 'cuda_reduction' and n > 0)
            plan['stage_schedules'] = stage_text(plan['stages'][0], self.version)
            for row in s:
                if row['case'] == name and row['path'] == policy:
                    row.update(reduction_stages=str(plan['reduction_stages']), stage_schedules=plan['stage_schedules'])
        return change

    def test_reduction_policy_requires_actual_schedule(self):
        scalar, tree = r"\('scalar', 0, 0, 0\)", r"\('cuda_tree_reduction', 8, 32, 1\)"
        staged = r"\('cuda_reduction', 32, 32, 0\)"
        for name, policy, layout, gives in (
                ('suffix', 'baseline', self.TREE32, scalar), ('suffix', 'baseline', self.STAGED, scalar),
                ('suffix', 'scalar-reduction', self.TREE32, scalar), ('suffix', 'scalar-reduction', self.STAGED, scalar),
                ('suffix', 'default', self.SCALAR256, tree), ('suffix', 'default', self.STAGED, tree),
                ('suffix', 'tile16', self.STAGED, tree), ('short', 'default', self.TREE32, scalar),
                ('short', 'default', self.STAGED, scalar), ('strided', 'tile16', self.TREE32, scalar),
                ('suffix', 'staged32-reduction', self.SCALAR256, staged),
                ('suffix', 'staged32-reduction', self.TREE32, staged),
                ('short', 'staged32-reduction', self.BLOCK32, staged),
                # A stage the tile does not take keeps Default's schedule, not scalar.
                ('prefix', 'staged32-reduction', self.STAGED, tree),
                ('prefix', 'staged32-reduction', self.SCALAR256, tree),
                ('strided', 'staged32-reduction', self.STAGED, scalar)):
            with self.subTest(name=name, policy=policy, layout=layout[:4]):
                self.rejects(f'stage reduction does not match its policy: {policy} gives {gives}',
                             self.force(name, policy, layout))
        # 32-thread and 256-thread blocks report the same stage, so their launches tell them apart.
        for name, policy, layout, message in (
                ('short', 'default', self.SCALAR256, '32-thread block launch geometry'),
                ('strided', 'staged32-reduction', self.SCALAR256, '32-thread block launch geometry'),
                ('short', 'baseline', self.BLOCK32, 'scalar reduction launch geometry'),
                ('short', 'scalar-reduction', self.BLOCK32, 'scalar reduction launch geometry')):
            with self.subTest(name=name, policy=policy, launch=layout[4]):
                self.rejects(message, self.force(name, policy, layout))

    def test_staged32_takes_only_legal_stages(self):
        """The 32x32 tile takes every unfused suffix reduction of a stored operand with a nonempty output and
        domain, whatever Default gave it; any other stage keeps Default's schedule with a reason."""
        staged, tree = 'cuda_reduction32x32', 'cuda_tree_reduction8x32x1'
        for shape, axes, options, label in (
                ([33, 70], [1], {}, staged), ([33, 70], [1], {'kind': 3}, staged), ([7, 11], [1], {}, staged),
                ([64, 16], [1], {'kind': 1}, staged), ([5, 6, 7], [1, 2], {'kind': 1, 'keep': True}, staged),
                ([5, 70, 1], [1], {}, staged), ([1023, 1025], [0, 1], {}, staged),
                ([70, 33], [0], {}, tree), ([5, 70, 2], [1], {}, tree), ([3, 70, 11], [0, 2], {}, tree),
                ([33, 70], [1], {'prologue': True}, tree), ([33, 70], [1], {'epilogue': 'ADD'}, tree + '+epilogue'),
                ([64, 16], [1], {'prologue': True}, 'scalar'), ([33, 0], [1], {}, 'scalar'),
                ([0, 70], [1], {}, 'scalar(empty)')):
            with self.subTest(shape=shape, axes=axes, options=options):
                plan = reduction_plan('staged', 'staged32-reduction', shape, axes, **options)
                self.assertEqual(plan['stage_schedules'], label)
                self.assertEqual(plan['reduction_stages'], int(label == staged))
                self.assertEqual('staged32-reduction not legal' in plan['stages'][0]['reason'], label != staged)
                validate_plan(plan, 'staged32-reduction', 5)

    def test_reduction_layouts(self):
        """cuda_reduction has the 32x32 layout only, and a tree the lanes and blocks the rules give its shape."""
        for block, chunk, blocks in ((32, 0, 0), (1, 4096, 0), (32, 16, 0), (16, 32, 0), (32, 32, 1), (8, 32, 0)):
            with self.subTest(block=block, chunk=chunk, blocks=blocks):
                plan = reduction_plan('staged', 'staged32-reduction', [33, 70], [1])
                for item in plan['stages'] + plan['launches']:
                    item.update(output_block=block, reduction_chunk=chunk, reduction_blocks=blocks)
                plan['stage_schedules'] = stage_text(plan['stages'][0], 5)
                with self.assertRaisesRegex(AssertionError, r"gives \('cuda_reduction', 32, 32, 0\)"):
                    validate_plan(plan, 'staged32-reduction', 5)
        for shape, block, lanes, blocks in (([33, 70], 1, 64, 1), ([33, 70], 8, 32, 2), ([33, 70], 1, 32, 1),
                                            ([33, 70], 8, 16, 1), ([64, 8192], 1, 512, 1), ([64, 8192], 1, 1024, 2),
                                            ([64, 8192], 8, 1024, 1), ([1, 65536], 1, 1024, 4),
                                            ([1, 65536], 1, 1024, 16), ([1, 65536], 1, 1024, 3),
                                            ([1, 65536], 1, 2048, 2)):
            with self.subTest(shape=shape, block=block, lanes=lanes, blocks=blocks):
                plan = reduction_plan('tree', 'default', shape, [1])
                for item in plan['stages'] + plan['launches']:
                    item.update(output_block=block, reduction_chunk=lanes, reduction_blocks=blocks)
                plan['launches'][0].update(block_x=block * lanes, grid_x=-(-shape[0] // block) * blocks)
                plan['stage_schedules'] = stage_text(plan['stages'][0], 5)
                with self.assertRaisesRegex(AssertionError, r"default gives \('cuda_tree_reduction', "):
                    validate_plan(plan, 'default', 5)
        # No tree below 32 terms, or over other than trailing axes past 1,024 outputs.
        for shape, axes, kind in (([33, 31], [1], 0), ([33, 31], [1], 3), ([40, 2048], [0], 0), ([40, 2048], [0], 2),
                                  ([33, 0], [1], 0)):
            with self.subTest(shape=shape, axes=axes, kind=kind):
                plan = reduction_plan('tree', 'default', shape, axes, kind=kind)
                n = plan['launches'][0]['output_numel']
                for item in plan['stages'] + plan['launches']:
                    item.update(schedule='cuda_tree_reduction', output_block=8, reduction_chunk=32, reduction_blocks=1)
                plan['stages'][0]['reason'] = 'reassociated tree sum' if kind == 0 else 'exact tree min/max'
                plan['launches'][0].update(block_x=256, grid_x=-(-n // 8))
                plan['stage_schedules'] = 'cuda_tree_reduction8x32x1'
                with self.assertRaisesRegex(AssertionError, r"default gives \('scalar', 0, 0, 0\)"):
                    validate_plan(plan, 'default', 5)
        self.rejects('reduction schedule outside a REDUCE stage', lambda c, s, r, k: self.plan(c, 'small', 'default')
                     ['stages'][0].update(schedule='cuda_tree_reduction', output_block=8, reduction_chunk=32,
                                          reduction_blocks=1))

    def test_reduction_fields_and_reasons(self):
        self.rejects('stage reduction does not match', lambda c, s, r, k: self.plan(c, 'suffix', 'staged32-reduction')
                     ['stages'][0].__setitem__('reduction_chunk', 0))
        self.rejects('reduction fields do not match schedule', lambda c, s, r, k:
                     self.plan(c, 'small', 'scalar-reduction')['stages'][0].__setitem__('output_block', 32))
        for name, reason in (('prefix', 'reassociated tree sum'), ('strided', 'sum, in 32-thread blocks'),
                             ('empty', 'reduction below tree threshold')):
            with self.subTest(fallback=name):
                self.rejects('reduction fallback without a recorded reason', lambda c, s, r, k:
                             self.plan(c, name, 'staged32-reduction')['stages'][0].__setitem__('reason', reason))
        for name, policy, reason in (('suffix', 'default', 'exact tree min/max'),
                                     ('suffix', 'tile16', 'reduction below tree threshold'),
                                     ('prefix', 'staged32-reduction', 'staged32-reduction not legal: not a suffix'),
                                     ('short', 'default', 'reduction below tree threshold'),
                                     ('strided', 'tile16', 'strided reduction keeps coalesced scalar loads')):
            with self.subTest(name=name, policy=policy):
                self.rejects('Default reduction without its reason', lambda c, s, r, k:
                             self.plan(c, name, policy)['stages'][0].__setitem__('reason', reason))
        self.rejects('reduction output', lambda c, s, r, k: self.plan(c, 'suffix', 'default')
                     ['stages'][0].__setitem__('axes', [0]))

    def test_invalid_reduction_fields(self):
        stage = lambda c: self.plan(c, 'suffix', 'staged32-reduction')['stages'][0]
        for key, values, message in (
                ('output_block', (0, 16, 256, None, True, 32.0), 'reduction fields|stage reduction does not match'),
                ('reduction_chunk', (-1, 16, None, False, 0.0), 'reduction fields|stage reduction does not match'),
                ('reduction_blocks', (1, None, False), 'reduction fields|stage reduction does not match'),
                ('reduce_kind', (-1, 4, None, False, 0.0), 'reduction kind'),
                ('prologue', (None, 0, 'false'), 'invalid prologue flag'),
                ('axes', ([], [True], [1.0], [-1], [2], [1, 1]), 'reduction axes'),
                ('input_shape', ([-1, 70], [33.0, 70]), 'invalid shape')):
            for value in values:
                with self.subTest(key=key, value=value):
                    self.rejects(message, lambda c, s, r, k: stage(c).__setitem__(key, value))
        for key, message in (('output_block', 'invalid reduction fields'), ('reduction_chunk', 'invalid reduction fields'),
                             ('reduction_blocks', 'invalid reduction fields'), ('reduce_kind', 'reduction kind'),
                             ('prologue', 'invalid prologue flag'), ('input_shape', 'invalid shape'),
                             ('axes', 'reduction axes')):
            with self.subTest(missing=key):
                self.rejects(message, lambda c, s, r, k: stage(c).pop(key))

    def test_forced_scalar_all_shapes_and_fusion(self):
        for shape, options in (([33, 70], {}), ([0, 70], {}), ([33, 0], {}), ([64, 16], {}),
                               ([33, 70], {'epilogue': 'SQRT'}), ([1025, 37], {'prologue': True}),
                               ([33, 70], {'epilogue': 'ADD', 'prologue': True}), ([33, 70], {'kind': 3})):
            with self.subTest(shape=shape, options=options):
                plan = reduction_plan('scalar', 'scalar-reduction', shape, [1], **options)
                validate_plan(plan, 'scalar-reduction', 5)
                self.assertEqual(plan['reduction_stages'], 0)
                self.assertTrue(all(launch['block_x'] == 256 for launch in plan['launches']))

    def test_reduction_epilogues(self):
        tree = 'cuda_tree_reduction8x32x1+epilogue'
        for policy, expected in (('default', tree), ('tile16', tree), ('scalar-reduction', 'scalar+epilogue'),
                                 ('staged32-reduction', tree)):
            with self.subTest(policy=policy):
                plan = reduction_plan('epilogue', policy, [33, 70], [1], epilogue='SQRT')
                validate_plan(plan, policy, 5)
                self.assertEqual(plan['stage_schedules'], expected)
        with self.assertRaisesRegex(AssertionError, 'baseline schedule reports fusion'):
            validate_plan(reduction_plan('epilogue', 'baseline', [33, 70], [1], epilogue='SQRT'), 'baseline', 5)
        for value_op in ('ABS', 'TANH', 'ERF', 'POW', 'SIN', 'COS'):
            with self.subTest(value_op=value_op):
                validate_plan(reduction_plan('epilogue', 'default', [33, 70], [1], epilogue=value_op), 'default', 5)
        for value_op in ('MATMUL', 'REDUCE', 'RESHAPE', 'WHERE'):
            plan = reduction_plan('epilogue', 'default', [33, 70], [1], epilogue=value_op)
            with self.subTest(value_op=value_op), self.assertRaisesRegex(AssertionError, 'invalid fused reduction epilogue'):
                validate_plan(plan, 'default', 5)
        # The 32x32 tile takes no fused stage.
        plan = reduction_plan('epilogue', 'staged32-reduction', [33, 70], [1])
        plan['stages'][0].update(fused=True, value_op='ADD')
        with self.assertRaisesRegex(AssertionError, r"gives \('cuda_tree_reduction', 8, 32, 1\)"):
            validate_plan(plan, 'staged32-reduction', 5)

    def test_epilogue_labels_and_operations(self):
        def relabel(c, s, r, k):
            self.plan(c, 'bias', 'tile16')['stage_schedules'] = 'cuda_matmul16x16x16+bias'
            for row in s:
                if row['case'] == 'bias' and row['path'] == 'tile16':
                    row['stage_schedules'] = 'cuda_matmul16x16x16+bias'
        self.rejects('stage schedule summary', relabel)
        relu = schema5_plan('bias', 'default', [17, 31], [31, 33], [33])
        relu['stages'][0]['value_op'] = 'MAXIMUM'
        validate_plan(relu, 'default', 5)
        with self.assertRaisesRegex(AssertionError, 'invalid fused stage'):
            validate_plan(relu, 'default', 2)
        relu['stages'][0]['value_op'] = 'RESHAPE'
        with self.assertRaisesRegex(AssertionError, 'invalid fused stage'):
            validate_plan(relu, 'default', 5)

    def test_tree_reductions_follow_default(self):
        """A tree is Default's choice: the policies built on Default keep it, and no other reports one."""
        for kind, reason, other in ((0, 'reassociated tree sum', 'exact tree min/max'),
                                    (1, 'reassociated tree sum', 'exact tree min/max'),
                                    (2, 'exact tree min/max', 'reassociated tree sum'),
                                    (3, 'exact tree min/max', 'reassociated tree sum')):
            with self.subTest(kind=kind):
                plan = reduction_plan('tree', 'default', [33, 70], [1], kind=kind, epilogue='SQRT')
                self.assertEqual(plan['stage_schedules'], 'cuda_tree_reduction8x32x1+epilogue')
                for policy in ('default', 'tile16'):
                    validate_plan(plan, policy, 5)
                for policy in ('baseline', 'scalar-reduction'):
                    with self.assertRaisesRegex(AssertionError, policy + r" gives \('scalar', 0, 0, 0\), plan has "
                                                                         r"\('cuda_tree_reduction', 8, 32, 1\)"):
                        validate_plan(plan, policy, 5)
                with self.assertRaisesRegex(AssertionError, 'reduction fallback without a recorded reason'):
                    validate_plan(plan, 'staged32-reduction', 5)
                plan['stages'][0]['reason'] = f'{reason}; fused reduction epilogue; staged32-reduction not legal: fused stage'
                validate_plan(plan, 'staged32-reduction', 5)
                plan['stages'][0]['reason'] = f'{other}; staged32-reduction not legal: fused stage'
                with self.assertRaisesRegex(AssertionError, 'Default reduction without its reason: ' + reason):
                    validate_plan(plan, 'staged32-reduction', 5)

    def test_thread_block_legality(self):
        """32-thread blocks need a sum or mean of a stored operand, a nonempty domain, and at most 4,096
        outputs that 32 divides."""
        for shape, axes, options in (([33, 16], [1], {}), ([8192, 16], [1], {}), ([4128, 16], [1], {}),
                                     ([64, 16], [1], {'kind': 2}), ([64, 16], [1], {'kind': 3}),
                                     ([64, 16], [1], {'prologue': True}), ([64, 0], [1], {}),
                                     ([33, 40, 40], [1], {})):
            for policy in ('default', 'tile16'):
                with self.subTest(shape=shape, options=options, policy=policy):
                    plan = reduction_plan('blocks', policy, shape, axes, **options)
                    n = plan['launches'][0]['output_numel']
                    plan['launches'][0].update(block_x=32, grid_x=-(-n // 32))
                    with self.assertRaisesRegex(AssertionError, 'scalar reduction launch geometry: expected '
                                                                rf'\(256, {-(-n // 256)}, 0\), launched \(32, '):
                        validate_plan(plan, policy, 5)
        # A fused producer keeps the 256-thread blocks under a reason of its own.
        plan = reduction_plan('blocks', 'default', [64, 16], [1], prologue=True)
        self.assertEqual(plan['stages'][0]['reason'], 'scalar reduction of a fused producer; fused reduction prologue')
        validate_plan(plan, 'default', 5)
        plan['stages'][0]['reason'] = 'reduction below tree threshold; fused reduction prologue'
        with self.assertRaisesRegex(AssertionError, 'Default reduction without its reason: scalar reduction of a fused'):
            validate_plan(plan, 'default', 5)
        for policy in ('baseline', 'scalar-reduction'):
            plan = reduction_plan('blocks', policy, [64, 16], [1])
            plan['launches'][0].update(block_x=32, grid_x=2)
            with self.subTest(policy=policy), self.assertRaisesRegex(AssertionError, 'scalar reduction launch geometry'):
                validate_plan(plan, policy, 5)

    def test_row_group_geometry(self):
        # x - mean(x, -1, keepdims) as one row stage: one block per row, of 128 threads for 70 columns.
        plan = reduction_plan('rows', 'default', [33, 70], [1], keep=True)
        stage, launch = plan['stages'][0], plan['launches'][0]
        for key in ('reduce_kind', 'prologue', 'input_shape', 'axes'):
            del stage[key]
        row = {'schedule': 'cuda_tree_row', 'output_block': 0, 'reduction_chunk': 128, 'reduction_blocks': 0}
        stage.update(row, value_op='SUB', output_shape=[33, 70], compute_op=None, reason='row group with tree sums')
        launch.update(row, block_x=128, grid_x=33, output_numel=33 * 70)
        plan['bindings'][1].update(shape=[33, 70], bytes=33 * 70 * 4)
        plan.update(reduction_stages=0, stage_schedules='cuda_tree_row128')
        for policy in POLICIES[1:]:
            validate_plan(plan, policy, 5)
        with self.assertRaisesRegex(AssertionError, 'row group outside'):
            validate_plan(plan, 'baseline', 5)
        bad = copy.deepcopy(plan)
        for item in bad['stages'] + bad['launches']:
            item['schedule'] = 'cuda_row'
        bad['stage_schedules'] = 'cuda_row128'
        with self.assertRaisesRegex(AssertionError, 'unknown stage schedule'):
            validate_plan(bad, 'default', 5)
        for key, value in (('grid_x', 3), ('block_x', 32), ('shared_bytes', 256)):
            bad = copy.deepcopy(plan)
            bad['launches'][0][key] = value
            with self.subTest(launch=key), self.assertRaisesRegex(AssertionError, 'row launch geometry'):
                validate_plan(bad, 'default', 5)
        for key, value, message in (('reduction_chunk', 48, 'row group fields'), ('reduction_chunk', 64, 'row group fields'),
                                    ('reduction_chunk', 256, 'row group fields'), ('output_block', 1, 'row group fields'),
                                    ('reduction_blocks', 1, 'row group fields'), ('fused', True, 'row group outside'),
                                    ('compute_op', 'MATMUL', 'row group outside'),
                                    ('output_shape', [33 * 70], 'row group fields')):
            bad = copy.deepcopy(plan)
            bad['stages'][0][key] = value
            if key == 'output_shape':
                bad['bindings'][1]['shape'] = value
            with self.subTest(stage=key, value=value), self.assertRaisesRegex(AssertionError, message):
                validate_plan(bad, 'default', 5)

    def test_prologue_keeps_default_schedule(self):
        # sum(a*a, {1}) has the same binding shapes as sum(a, {1}), but the 32x32 tile cannot read
        # its unstored operand.
        plan = reduction_plan('prologue', 'default', [1025, 37], [1], prologue=True)
        self.assertEqual(plan['stage_schedules'], 'cuda_tree_reduction8x32x1')
        stage = plan['stages'][0]
        stage['reason'] += '; staged32-reduction not legal: fused prologue'
        validate_plan(plan, 'staged32-reduction', 5)
        stage['prologue'] = False
        with self.assertRaisesRegex(AssertionError, r"gives \('cuda_reduction', 32, 32, 0\)"):
            validate_plan(plan, 'staged32-reduction', 5)
        forced = reduction_plan('prologue', 'staged32-reduction', [1025, 37], [1])
        forced['stages'][0]['prologue'] = True
        with self.assertRaisesRegex(AssertionError, r"gives \('cuda_tree_reduction', 8, 32, 1\)"):
            validate_plan(forced, 'staged32-reduction', 5)
        self.rejects('prologue outside', lambda c, s, r, k: self.plan(c, 'small', 'baseline')
                     ['stages'][0].__setitem__('prologue', True))
        self.rejects('prologue outside', lambda c, s, r, k: self.plan(c, 'small', 'default')
                     ['stages'][0].__setitem__('prologue', False))
        self.rejects('invalid prologue flag', lambda c, s, r, k: self.plan(c, 'suffix', 'default')
                     ['stages'][0].__setitem__('prologue', 'true'))

    def test_reduction_launch_geometry(self):
        for name, policy, key, value, message in (
                ('suffix', 'staged32-reduction', 'shared_bytes', 0, 'staged reduction launch geometry'),
                ('suffix', 'staged32-reduction', 'block_x', 32, 'staged reduction launch geometry'),
                ('suffix', 'staged32-reduction', 'grid_x', 1, 'staged reduction launch geometry'),
                ('suffix', 'default', 'block_x', 32, 'tree reduction launch geometry'),
                ('suffix', 'default', 'grid_x', 33, 'tree reduction launch geometry'),
                ('suffix', 'tile16', 'shared_bytes', 4224, 'tree reduction launch geometry'),
                ('prefix', 'staged32-reduction', 'grid_x', 2, 'tree reduction launch geometry'),
                ('short', 'default', 'block_x', 256, '32-thread block launch geometry'),
                ('short', 'default', 'block_x', 64, '32-thread block launch geometry'),
                ('short', 'default', 'grid_x', 1, '32-thread block launch geometry'),
                ('short', 'tile16', 'grid_x', 3, '32-thread block launch geometry'),
                ('short', 'default', 'shared_bytes', 4224, '32-thread block launch geometry'),
                ('strided', 'staged32-reduction', 'grid_x', 8, '32-thread block launch geometry'),
                ('suffix', 'baseline', 'grid_x', 99, 'scalar reduction launch geometry'),
                ('suffix', 'baseline', 'block_x', 32, 'scalar reduction launch geometry'),
                ('suffix', 'scalar-reduction', 'grid_x', 99, 'scalar reduction launch geometry'),
                ('suffix', 'scalar-reduction', 'block_x', 32, 'scalar reduction launch geometry'),
                ('prefix', 'staged32-reduction', 'lhs', 1, 'launch operands outside a tile'),
                ('short', 'default', 'rhs', 1, 'launch operands outside a tile')):
            with self.subTest(name=name, policy=policy, key=key, value=value):
                self.rejects(message, lambda c, s, r, k:
                             self.plan(c, name, policy)['launches'][0].__setitem__(key, value))
        # A split tree launches every output's blocks.
        for key, value in (('block_x', 256), ('grid_x', 1), ('grid_x', 16), ('shared_bytes', 32768)):
            plan = reduction_plan('split', 'default', [4194304], [0], prologue=True)
            plan['launches'][0][key] = value
            with self.subTest(split=key, value=value), \
                 self.assertRaisesRegex(AssertionError, r'tree reduction launch geometry: expected \(1024, 32, 0\)'):
                validate_plan(plan, 'default', 5)
        self.rejects('launch differs', lambda c, s, r, k: self.plan(c, 'suffix', 'staged32-reduction')
                     ['launches'][0].__setitem__('reduction_chunk', 0))
        self.rejects('launch differs', lambda c, s, r, k: self.plan(c, 'suffix', 'default')
                     ['launches'][0].__setitem__('reduction_blocks', 2))
        for key, value in (('output_block', 32.0), ('reduction_chunk', False), ('reduction_blocks', None),
                           ('block_x', 32.0), ('grid_x', None)):
            with self.subTest(field=key):
                self.rejects('invalid launch fields', lambda c, s, r, k:
                             self.plan(c, 'suffix', 'staged32-reduction')['launches'][0].__setitem__(key, value))
        self.rejects('invalid launch fields', lambda c, s, r, k:
                     self.plan(c, 'suffix', 'default')['launches'][0].pop('reduction_blocks'))

    def test_reduction_counts(self):
        self.rejects('reduction stage count', lambda c, s, r, k:
                     self.plan(c, 'suffix', 'staged32-reduction').__setitem__('reduction_stages', 0))
        self.rejects('reduction stage count', lambda c, s, r, k:
                     self.plan(c, 'suffix', 'default').__setitem__('reduction_stages', 1))
        row = next(i for i, x in enumerate(self.summary) if x['case'] == 'suffix' and x['path'] == 'staged32-reduction')
        self.rejects('summary stage metadata', lambda c, s, r, k: s[row].__setitem__('reduction_stages', '0'))
        def unreduced(c, s, r, k):
            for row in k:
                if row['schedule'] == 'staged32-reduction':
                    row['reduction_stages'] = '0'
        self.rejects('staged32-reduction corpus reduction count', unreduced)
        for policy in ('baseline', 'default', 'tile16', 'scalar-reduction'):
            row = next(i for i, x in enumerate(self.corpus) if x['schedule'] == policy)
            self.rejects(f'{policy} corpus reduction count', lambda c, s, r, k: k[row].__setitem__('reduction_stages', '1'))

    def test_reduction_policy_keeps_default_matmul_plan(self):
        def unfused(c, s, r, k):
            case = next(x for x in c['cases'] if x['name'] == 'bias')
            plan = schema5_plan('bias', 'baseline', [17, 31], [31, 33], [33])
            plan['source_file'] = case['plans']['scalar-reduction']['source_file']
            case['plans']['scalar-reduction'] = plan
        self.rejects('changed the default partition', unfused)

    def test_schema_versions(self):
        self.rejects('invalid schedule list', lambda c, s, r, k: c.__setitem__('schema_version', 2))
        for version in (0, 3, 4, 6, '5', None):
            with self.subTest(version=version):
                self.rejects('unsupported schema version', lambda c, s, r, k: c.__setitem__('schema_version', version))
        def unknown_policy(c, s, r, k):
            c['schedules'][3] = 'scalar32-reduction'
            c['schedule'] = ','.join(c['schedules'])
        self.rejects('invalid schedule list', unknown_policy)


class CaptureArtifactTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='captures-')
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)

    def fixture(self, cpu=False, version=5):
        fixture = (CpuArtifactTests if cpu else {1: ArtifactTests, 2: ScheduleArtifactTests,
                                               5: ReductionArtifactTests}[version])()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        source = b'float out = a + b;\n' if cpu else b'float out = __fadd_rn(a, b);\n'
        for path in fixture.directory.iterdir():
            if path.suffix in ('.c', '.ll', '.cu'):
                path.write_bytes(source)
        for row in fixture.summary:
            row['source_bytes'] = str(len(source))
        counts = fixture.check()
        directory = self.directory / ('cpu' if cpu else f'cuda-v{version}') / 'results'
        shutil.copytree(fixture.directory, directory)
        self.save_manifest(directory)
        return directory, validate_cpu if cpu else validate, counts

    def save_manifest(self, directory):
        records = {}
        for path in directory.rglob('*'):
            if path.is_file():
                records[path.relative_to(directory.parent).as_posix()] = {
                    'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                    'bytes': path.stat().st_size, 'mtime_ns': path.stat().st_mtime_ns}
        manifest = {'schema_version': 1, 'returncode': 0, 'artifact_hashes': records}
        self.write_manifest(directory, manifest)
        return manifest

    def write_manifest(self, directory, manifest):
        (directory.parent / 'capture.json').write_text(json.dumps(manifest))

    def source_tamper(self, cpu):
        directory, validator, counts = self.fixture(cpu)
        self.assertEqual(validator(directory), counts)
        path = next(directory.glob('*.c' if cpu else '*.cu'))
        before = path.stat()
        original = path.read_bytes()
        old, new = (b' + ', b' - ') if cpu else (b'__fadd_rn', b'__fsub_rn')
        self.assertIn(old, original)
        path.write_bytes(original.replace(old, new, 1))
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        self.assertEqual(path.stat().st_size, before.st_size)
        self.assertEqual(path.stat().st_mtime_ns, before.st_mtime_ns)
        self.assertNotEqual(hashlib.sha256(path.read_bytes()).digest(), hashlib.sha256(original).digest())
        with self.assertRaisesRegex(AssertionError, 'artifact SHA256 mismatch'):
            validator(directory)

    def test_cpu_source_same_size_same_mtime(self):
        self.source_tamper(True)

    def test_cuda_source_same_size_same_mtime(self):
        self.source_tamper(False)

    def test_captured_cpu_and_cuda_versions(self):
        for cpu, version in ((True, 1), (False, 1), (False, 2), (False, 5)):
            with self.subTest(cpu=cpu, version=version):
                directory, validator, counts = self.fixture(cpu, version)
                self.assertEqual(validator(directory), counts)
                self.assertEqual(validator(directory, require_manifest=True), counts)
                self.assertEqual(_capture.verify_capture_artifacts(directory, require_manifest=True),
                                 sum(p.is_file() for p in directory.rglob('*')))

    def test_no_manifest_is_structural_only_unless_required(self):
        for cpu in (False, True):
            with self.subTest(cpu=cpu):
                directory, validator, counts = self.fixture(cpu)
                (directory.parent / 'capture.json').unlink()
                self.assertIsNone(_capture.verify_capture_artifacts(directory))
                self.assertEqual(validator(directory), counts)
                source = next(directory.glob('*.c' if cpu else '*.cu'))
                before = source.stat()
                content = source.read_bytes()
                source.write_bytes(content.replace(b'+', b'-', 1) if cpu else content.replace(b'add', b'sub', 1))
                os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
                # Bare results have no saved digest to detect this same-size arithmetic edit.
                self.assertEqual(validator(directory, require_manifest=False), counts)
                with self.assertRaisesRegex(AssertionError, 'missing capture manifest'):
                    validator(directory, require_manifest=True)
                bare = directory.parent / 'bare-executable-results'
                shutil.copytree(directory, bare)
                self.assertEqual(validator(bare), counts)

    def test_existing_manifest_is_never_optional(self):
        for cpu in (False, True):
            with self.subTest(cpu=cpu):
                directory, validator, _ = self.fixture(cpu)
                manifest = directory.parent / 'capture.json'
                for text in ('{', 'null', '[]', '"text"', '{}'):
                    manifest.write_text(text)
                    for required in (False, True):
                        with self.subTest(text=text, required=required), \
                             self.assertRaisesRegex(AssertionError, 'malformed capture manifest'):
                            validator(directory, require_manifest=required)
                manifest.write_bytes(b'\xff')
                with self.assertRaisesRegex(AssertionError, 'malformed capture manifest'):
                    validator(directory)
                manifest.unlink()
                manifest.mkdir()
                with self.assertRaisesRegex(AssertionError, 'invalid capture manifest file'):
                    validator(directory)

    def test_manifest_schema_and_hash_map(self):
        for cpu in (False, True):
            directory, validator, _ = self.fixture(cpu)
            manifest = json.loads((directory.parent / 'capture.json').read_text())
            for field, value in (('schema_version', None), ('schema_version', True), ('schema_version', 2),
                                 ('returncode', None), ('returncode', False), ('returncode', 1),
                                 ('artifact_hashes', None), ('artifact_hashes', []), ('artifact_hashes', {})):
                with self.subTest(cpu=cpu, field=field, value=value):
                    changed = copy.deepcopy(manifest)
                    changed[field] = value
                    self.write_manifest(directory, changed)
                    with self.assertRaisesRegex(AssertionError, 'malformed capture manifest'):
                        validator(directory)

    def test_duplicate_json_keys(self):
        for cpu in (False, True):
            directory, validator, _ = self.fixture(cpu)
            path = directory.parent / 'capture.json'
            manifest = json.loads(path.read_text())
            key, record = next(iter(manifest['artifact_hashes'].items()))
            duplicate_artifact = json.dumps(manifest).replace(
                '"artifact_hashes": {', '"artifact_hashes": {' + json.dumps(key) + ': ' + json.dumps(record) + ', ', 1)
            duplicate_digest = json.dumps(manifest).replace('"sha256": ', '"sha256": "' + '0' * 64 + '", "sha256": ', 1)
            duplicate_root = json.dumps(manifest).replace('{', '{"schema_version": 1, ', 1)
            for text in (duplicate_artifact, duplicate_digest, duplicate_root):
                with self.subTest(cpu=cpu, text=text[:70]):
                    path.write_text(text)
                    with self.assertRaisesRegex(AssertionError, 'duplicate capture manifest key'):
                        validator(directory)

    def test_artifact_record_format(self):
        for cpu in (False, True):
            directory, validator, _ = self.fixture(cpu)
            manifest = json.loads((directory.parent / 'capture.json').read_text())
            key = next(iter(manifest['artifact_hashes']))
            for record in (None, [], {}, {'sha256': '0' * 64, 'bytes': 4},
                           *({**manifest['artifact_hashes'][key], field: value} for field, values in (
                               ('sha256', [None, 123, '0' * 63, 'g' * 64]),
                               ('bytes', [None, True, -1, '4']), ('mtime_ns', [None, False, -1, '0'])) for value in values)):
                with self.subTest(cpu=cpu, record=record):
                    changed = copy.deepcopy(manifest)
                    changed['artifact_hashes'][key] = record
                    self.write_manifest(directory, changed)
                    with self.assertRaisesRegex(AssertionError, 'malformed capture artifact hash'):
                        validator(directory)

    def test_every_advertised_artifact_needs_a_hash(self):
        for cpu in (False, True):
            directory, validator, _ = self.fixture(cpu)
            manifest = json.loads((directory.parent / 'capture.json').read_text())
            for key in manifest['artifact_hashes']:
                with self.subTest(cpu=cpu, missing_hash=key):
                    changed = copy.deepcopy(manifest)
                    del changed['artifact_hashes'][key]
                    self.write_manifest(directory, changed)
                    with self.assertRaisesRegex(AssertionError, 'capture artifact coverage mismatch'):
                        validator(directory)

    def test_missing_advertised_files(self):
        for cpu in (False, True):
            directory, validator, _ = self.fixture(cpu)
            manifest = json.loads((directory.parent / 'capture.json').read_text())
            source = next(directory.glob('*.c' if cpu else '*.cu'))
            source.unlink()
            with self.subTest(cpu=cpu), self.assertRaisesRegex(AssertionError, 'missing capture artifact file'):
                validator(directory)
            source.write_bytes(b'float out = a + b;\n' if cpu else b'float out = __fadd_rn(a, b);\n')
            manifest['artifact_hashes']['results/never-written.bin'] = next(iter(manifest['artifact_hashes'].values()))
            self.write_manifest(directory, manifest)
            with self.subTest(cpu=cpu), self.assertRaisesRegex(AssertionError, 'missing capture artifact file'):
                validator(directory)

    def test_unlisted_files_and_directories(self):
        for cpu in (False, True):
            directory, validator, counts = self.fixture(cpu)
            extra = directory / 'nested' / 'unlisted.bin'
            extra.parent.mkdir()
            extra.write_bytes(b'not advertised')
            with self.subTest(cpu=cpu), self.assertRaisesRegex(AssertionError, 'capture artifact coverage mismatch'):
                validator(directory)
            self.save_manifest(directory)
            self.assertEqual(validator(directory), counts)

    def test_configuration_and_report_hashes(self):
        for cpu in (False, True):
            directory, validator, _ = self.fixture(cpu)
            reports = ['config.json', 'summary.csv', 'samples.csv', 'special.csv' if cpu else 'corpus.csv']
            for filename in reports:
                with self.subTest(cpu=cpu, filename=filename):
                    path = directory / filename
                    content, before = path.read_bytes(), path.stat()
                    path.write_bytes(bytes([content[0] ^ 1]) + content[1:])
                    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
                    with self.assertRaisesRegex(AssertionError, 'artifact SHA256 mismatch'):
                        validator(directory)
                    path.write_bytes(content)

    def test_mtime_is_not_content_identity(self):
        for cpu in (False, True):
            directory, validator, counts = self.fixture(cpu)
            for path in directory.rglob('*'):
                if path.is_file():
                    os.utime(path, ns=(1700000000000000000, 1700000000000000000))
            self.assertEqual(validator(directory, require_manifest=True), counts)
            manifest = json.loads((directory.parent / 'capture.json').read_text())
            key = next(iter(manifest['artifact_hashes']))
            manifest['artifact_hashes'][key]['bytes'] += 1
            self.write_manifest(directory, manifest)
            with self.assertRaisesRegex(AssertionError, 'artifact byte count mismatch'):
                validator(directory)

    def test_artifact_path_containment_and_aliases(self):
        for cpu in (False, True):
            directory, validator, _ = self.fixture(cpu)
            manifest = json.loads((directory.parent / 'capture.json').read_text())
            key, record = next(iter(manifest['artifact_hashes'].items()))
            filename = key.split('/')[-1]
            for bad in ('', '../outside.cu', '/results/' + filename, 'outside.cu', 'results/../outside.cu',
                        'results/./' + filename, 'results//' + filename, 'results/' + filename + '/',
                        'results\\' + filename, 'C:/results/' + filename, 'results/' + filename + ':stream',
                        'results/zero\x00.cu'):
                with self.subTest(cpu=cpu, path=bad):
                    changed = copy.deepcopy(manifest)
                    changed['artifact_hashes'][bad] = record
                    self.write_manifest(directory, changed)
                    with self.assertRaisesRegex(AssertionError, 'invalid capture artifact path'):
                        validator(directory)
            if os.name == 'nt':
                changed = copy.deepcopy(manifest)
                changed['artifact_hashes'][key.upper().replace('RESULTS/', 'results/')] = record
                self.write_manifest(directory, changed)
                with self.assertRaisesRegex(AssertionError, 'duplicate capture artifact path'):
                    validator(directory)

    def test_manifest_belongs_to_results_directory(self):
        for cpu in (False, True):
            directory, validator, _ = self.fixture(cpu)
            renamed = directory.with_name('other-results')
            directory.rename(renamed)
            with self.subTest(cpu=cpu), self.assertRaisesRegex(AssertionError, 'invalid capture results directory'):
                validator(renamed)

    def test_dangling_manifest_is_not_legacy_results(self):
        directory, validator, _ = self.fixture()
        manifest = directory.parent / 'capture.json'
        manifest.unlink()
        try:
            manifest.symlink_to(directory.parent / 'missing-manifest.json')
        except OSError:
            self.skipTest('creating symlinks is not permitted on this host')
        with self.assertRaisesRegex(AssertionError, 'invalid capture manifest file'):
            validator(directory)

    def test_symlink_escape(self):
        directory, validator, _ = self.fixture()
        target = self.directory / 'outside.cu'
        target.write_bytes(b'float out = __fadd_rn(a, b);\n')
        source = next(directory.glob('*.cu'))
        source.unlink()
        try:
            source.symlink_to(target)
        except OSError:
            self.skipTest('creating symlinks is not permitted on this host')
        with self.assertRaisesRegex(AssertionError, 'outside results or aliased'):
            validator(directory)


class FreshnessTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='freshness-')
        self.addCleanup(self.temporary.cleanup)
        self.project = Path(self.temporary.name)
        self.build = self.project / 'build'
        self.attempt = 0
        self.before = 1700000000000000000
        self.files = {
            'CMakeLists.txt': 'project(intellect)\n',
            'examples/CMakeLists.txt': 'target_compile_options(example_cuda_bench PRIVATE /fp:strict)\n',
            'examples/benchmarks/cuda_bench.cpp': 'int main() {}\n', 'examples/benchmarks/capture_cuda_bench.py': '',
            'tests/examples/test_cuda_bench.py': '', 'src/core.cpp': '', 'src/core.hpp': '',
            'tests/support/numeric_cases.cpp': '', 'tests/support/numeric_cases.hpp': '', 'tests/support/reference.hpp': '',
            'cmake/CUDA.cmake': '', 'cmake/nested/Policy.cmake': '',
            'build/build.ninja': 'flags = strict\n', 'build/CMakeFiles/rules.ninja': '',
            'compiler': 'fake compiler', 'sdk/include/cuda.h': '', 'sdk/include/nvrtc.h': '',
            'build/CMakeFiles/1.2.3/CMakeCXXCompiler.cmake':
                f'set(CMAKE_CXX_COMPILER "{(self.project / "compiler").as_posix()}")\n'
                'set(CMAKE_CXX_COMPILER_ID "GNU")\nset(CMAKE_CXX_COMPILER_VERSION "15.2.0")\n',
            'build/CMakeFiles/intellect_core.dir/core.cpp.obj': 'core object',
            'build/examples/CMakeFiles/example_cuda_bench.dir/benchmarks/cuda_bench.cpp.obj': 'benchmark object'}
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
        spec = importlib.util.spec_from_file_location('capture_bench_test', ROOT / 'examples/benchmarks/capture_cuda_bench.py')
        self.capture = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.capture)
        self.capture.ROOT = self.project
        self.capture.__file__ = str(self.project / 'examples/benchmarks/capture_cuda_bench.py')

    def write(self, name, text, timestamp):
        path = self.project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        os.utime(path, ns=(timestamp, timestamp))

    def preflight(self, complete=False, change=None, runtime_dir=None):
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
            expected_runtime = runtime_dir or self.project / 'sdk/bin'
            self.assertEqual(kwargs['env']['PATH'].split(os.pathsep)[0], str(expected_runtime))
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
             patch.object(self.capture, 'cuda_metadata', return_value={'name': 'test', 'nvrtc_version': [12, 8]}) as metadata, \
             patch.object(self.capture.shutil, 'which', return_value=None):
            try:
                self.capture.main()
            except ReachedBenchmark:
                return
            if not complete:
                self.fail('capture did not reach the benchmark')
            metadata.assert_called_once_with(self.project / 'sdk/bin', 0,
                                             runtime_dir or self.project / 'sdk/bin')
        return json.loads((self.output / 'capture.json').read_text())

    def test_fresh_build(self):
        self.preflight()

    def test_capture_uses_runtime_directory_without_changing_toolkit_headers(self):
        runtime_dir = self.project / 'sdk/bin/x64'
        cache = self.files['build/CMakeCache.txt']
        cache += f'INTELLECT_CUDA_RUNTIME_DIR:INTERNAL={runtime_dir.as_posix()}\n'
        self.write('build/CMakeCache.txt', cache, self.before)
        manifest = self.preflight(complete=True, runtime_dir=runtime_dir)
        self.assertEqual(manifest['cmake_cache']['INTELLECT_CUDA_RUNTIME_DIR'], runtime_dir.as_posix())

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

    def test_capture_requires_the_completed_manifest(self):
        with patch.object(self.capture, 'verify_capture_artifacts', wraps=self.capture.verify_capture_artifacts) as verify:
            self.preflight(complete=True)
        verify.assert_called_once_with(self.output / 'results', require_manifest=True)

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
        # The capture looks for the host's executable name in the config directory.
        self.exe = self.build / 'examples/Release' / self.exe.name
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
                     'build/examples/CMakeFiles/example_cuda_bench.dir/benchmarks/cuda_bench.cpp.obj'):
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


def fresh_cpu_exe(args):
    exe = args.cpu_exe.resolve()
    sources = [ROOT / 'examples/benchmarks/cpu_schedule_bench.cpp', ROOT / 'tests/support/numeric_cases.cpp',
               *ROOT.glob('src/**/*pp')]
    assert all(exe.stat().st_mtime_ns > p.stat().st_mtime_ns for p in sources), 'stale benchmark binary'
    return exe


def cpu_smoke_command(args, temporary, directory):
    command = ['--suite', 'smoke', '--warmups', '0', '--samples', '2', '--batch-ms', '1',
               '--work-root', str(Path(temporary) / 'jit'), '--output-dir', str(directory), '--cc', str(args.cc)]
    return command + (['--clang', str(args.clang)] if args.clang else ['--backend', 'c'])


def run_cpu_corpus(args):
    """A smoke capture with --verify-corpus, checked against expected_cpu_checks()."""
    exe = fresh_cpu_exe(args)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='cpu-corpus-', dir=args.work_dir) as temporary:
        directory = Path(temporary) / 'results'
        command = cpu_smoke_command(args, temporary, directory) + ['--verify-corpus']
        result = subprocess.run([str(exe), *command], text=True, capture_output=True, timeout=500)
        assert result.returncode == 0, result.stderr
        print(f'CPU schedule benchmark corpus passed: {validate_cpu_corpus(directory)} configurations')
    return 0


def run_cpu(args):
    """CLI controls and a finite smoke capture of cpu_schedule_bench."""
    exe = fresh_cpu_exe(args)
    assert invoke(exe, '--help').returncode == 0
    result = invoke(exe, '--self-test')
    assert result.returncode == 0 and 'schedule self-test passed' in result.stdout, result.stderr
    for inject, message in (('checker', 'self-test failed: checker injected failure: bitwise mismatch at 0, '
                                        'actual=0x3f800000, expected=0x3f800001'),
                            ('schedule', 'self-test failed: schedule self-test: odd/c/block4 selected '
                                         'cpu_output_block4 (forced strict 4-output block)')):
        result = invoke(exe, '--self-test', '--inject-failure', inject)
        assert result.returncode == 1 and message in result.stderr, (inject, result.returncode, result.stderr)
    for options in [('--samples', '0'), ('--warmups', '101'), ('--batch-ms', '0'), ('--batch-ms', '1001'),
                    ('--backend', 'asm'), ('--suite', 'other'), ('--seed', '-1'), ('--unknown',), ('--cc',),
                    ('--matmul',), ('--matmul', '1x2'), ('--matmul', '1x2x3x4'),
                    ('--matmul', '0x2x3'), ('--matmul', '-1x2x3'), ('--matmul', '1x2x3junk'),
                    ('--matmul', '50000x50000x1'), ('--matmul', '1x50000x50000'),
                    ('--matmul', '50000x1x50000'), ('--matmul', '2147483648x1x1'),
                    ('--matmul', '3x5x7', '--case', 'matmul-3x5x7'),
                    ('--self-test', '--inject-failure', 'other'), ('--require',)]:
        result = invoke(exe, *options)
        assert result.returncode == 2, (options, result.returncode, result.stderr)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='cpu-run-', dir=args.work_dir) as temporary:
        directory = Path(temporary) / 'results'
        command = cpu_smoke_command(args, temporary, directory)
        result = subprocess.run([str(exe), *command], text=True, capture_output=True, timeout=500)
        assert result.returncode == 0, result.stderr
        rows, samples = validate_cpu(directory)
        config = json.loads((directory / 'config.json').read_text())
        backends = len(config['backends'])
        assert config['suite'] == 'smoke' and (rows, samples) == (len(config['cases']) * 3 * backends,
                                                                  len(config['cases']) * 6 * backends)
        plans = [p for c in config['cases'] for b in c['plans'].values() for p in b.values()]
        # Smoke: two blockable 2D matmul stages per block schedule plus declared fallbacks.
        assert sum(p['blocked_stages'] for p in plans) == 2 * 2 * backends
        reasons = {s['reason'].split('not legal: ')[-1] for p in plans for s in p['stages'] if 'not legal' in s['reason']}
        assert reasons == {'batched or vector matmul', 'not a matmul'}, reasons
        assert invoke(exe, *command).returncode != 0, 'existing artifacts were overwritten'
        print(f'CPU schedule benchmark smoke passed: {rows} summaries, {samples} samples')
        custom_directory = Path(temporary) / 'custom'
        custom_command = command.copy()
        custom_command[custom_command.index('--output-dir') + 1] = str(custom_directory)
        custom_command += ['--matmul', '3x5x7']
        result = subprocess.run([str(exe), *custom_command], text=True, capture_output=True, timeout=500)
        assert result.returncode == 0, result.stderr
        assert validate_cpu(custom_directory) == (3 * backends, 6 * backends)
        custom = json.loads((custom_directory / 'config.json').read_text())
        assert len(custom['cases']) == 1
        case = custom['cases'][0]
        assert case['name'] == 'matmul-3x5x7'
        assert case['inputs'] == [[3, 5], [5, 7]] and case['output'] == [3, 7]
        for plans in case['plans'].values():
            assert plans['scalar']['blocked_stages'] == 0
            for width in (4, 8):
                plan = plans[f'block{width}']
                assert plan['blocked_stages'] == 1
                assert plan['stages'][0]['output_block'] == width
        print('CPU custom shape passed all three forced schedules')
    return 0


class DiagnosticsCliTests:
    @staticmethod
    def run(exe):
        with tempfile.TemporaryDirectory(prefix='cuda-diagnostics-') as temporary:
            root = Path(temporary)
            off = root / 'unpinned'
            result = invoke(exe, '--diagnostics-self-test', '--output-dir', str(off))
            assert result.returncode == 0, result.stderr
            metadata = json.loads((off / 'aa-runtime.json').read_text())
            events = [json.loads(line) for line in (off / 'aa-events.jsonl').read_text().splitlines()]
            spans = [json.loads(line) for line in (off / 'aa-case-spans.jsonl').read_text().splitlines()]
            assert metadata['status'] == 'self_test' and metadata['requested_core'] is None
            assert metadata['affinity_applied'] is False
            assert metadata['end']['monotonic_ns'] >= metadata['start']['monotonic_ns']
            assert all(metadata[phase]['utc'].endswith('Z') for phase in ('start', 'end'))
            assert [event['event'] for event in events] == ['start', 'end']
            assert all(event['case'] == 'diagnostics-self-test' and event['position'] == 'normal' for event in events)
            assert metadata['start']['monotonic_ns'] <= events[0]['monotonic_ns'] <= events[1]['monotonic_ns'] <= metadata['end']['monotonic_ns']
            assert len(spans) == 1 and spans[0]['case'] == 'diagnostics-self-test'
            assert (spans[0]['path'], spans[0]['mode'], spans[0]['position']) == ('baseline', 'reuse', 'normal')
            assert events[0]['monotonic_ns'] <= spans[0]['start']['monotonic_ns'] <= spans[0]['end']['monotonic_ns'] <= events[1]['monotonic_ns']
            load = metadata['cpu_load']
            assert load['interval_s'] > 0 and load['process_cpu_s'] >= 0
            if os.name == 'nt' or sys.platform.startswith('linux'):
                assert metadata['available_cores']
                assert 0 <= load['background_busy_cores'] <= load['logical_processors']
                assert 0 <= load['background_utilization_fraction'] <= 1
                core = metadata['available_cores'][0]
                pinned = root / 'pinned'
                result = invoke(exe, '--diagnostics-self-test', '--output-dir', str(pinned), '--cpu-core', str(core))
                assert result.returncode == 0, result.stderr
                metadata = json.loads((pinned / 'aa-runtime.json').read_text())
                events = [json.loads(line) for line in (pinned / 'aa-events.jsonl').read_text().splitlines()]
                spans = [json.loads(line) for line in (pinned / 'aa-case-spans.jsonl').read_text().splitlines()]
                assert metadata['requested_core'] == core and metadata['affinity_applied'] is True
                assert all(metadata[phase]['core'] == core for phase in ('start', 'end'))
                assert all(event['core'] == core for event in events)
                assert all(span[phase]['core'] == core for span in spans for phase in ('start', 'end'))
            invalid = root / 'invalid'
            result = invoke(exe, '--diagnostics-self-test', '--output-dir', str(invalid), '--cpu-core', '1023')
            assert result.returncode == 1 and 'affinity mask' in result.stderr, result.stderr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path)
    parser.add_argument('--cpu-exe', type=Path, help='run cpu_schedule_bench CLI controls and smoke')
    parser.add_argument('--cc', type=Path, help='C compiler for --cpu-exe')
    parser.add_argument('--clang', type=Path, help='clang for --cpu-exe LLVM schedules; omitted runs C only')
    parser.add_argument('--verify-corpus', action='store_true',
                        help='with --cpu-exe, run only a --verify-corpus smoke capture and check its inventory')
    parser.add_argument('--unit-tests', action='store_true', help='run artifact/freshness controls without an executable or GPU')
    parser.add_argument('--work-dir', type=Path, help='scratch root; --unit-tests puts every temporary directory here')
    parser.add_argument('--cli-only', action='store_true')
    parser.add_argument('--require', action='store_true')
    parser.add_argument('--gpu-timeout', type=int, default=1800,
                        help='seconds for the full-coverage GPU smoke artifact check')
    args = parser.parse_args()
    if args.gpu_timeout < 1:
        parser.error('--gpu-timeout must be positive')
    if args.unit_tests:
        if args.work_dir is None:
            parser.error('--unit-tests needs --work-dir')
        args.work_dir.mkdir(parents=True, exist_ok=True)
        tempfile.tempdir = str(args.work_dir.resolve())
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(ArtifactTests)
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(ScheduleArtifactTests))
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(ReductionArtifactTests))
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(CpuArtifactTests))
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(FreshnessTests))
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(CaptureArtifactTests))
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
    if args.cpu_exe:
        if args.work_dir is None or args.cc is None:
            parser.error('--cpu-exe needs --work-dir and --cc')
        return run_cpu_corpus(args) if args.verify_corpus else run_cpu(args)
    if args.exe is None:
        parser.error('--exe is required unless --unit-tests is selected')
    exe = args.exe.resolve()
    root = ROOT
    sources = [root / 'examples/benchmarks/cuda_bench.cpp', root / 'examples/benchmarks/aa_diagnostics.hpp', root / 'tests/support/numeric_cases.cpp',
               *root.glob('src/**/*pp')]
    assert all(exe.stat().st_mtime_ns > p.stat().st_mtime_ns for p in sources), 'stale benchmark binary'
    if args.cli_only:
        assert invoke(exe, '--help').returncode == 0
        catalog = json.loads(invoke(exe, '--list').stdout)
        smoke_catalog = json.loads(invoke(exe, '--list', '--suite', 'smoke').stdout)
        assert catalog == smoke_catalog, 'smoke silently dropped or changed workloads'
        names = [case['name'] for case in catalog]
        assert len(names) == len(set(names)) and len(names) > 8, 'incomplete or duplicate workload catalog'
        assert {'matmul-1024x1024x1024', 'mse-4194304-all', 'product-sum-64x65536-axis1'} <= set(names)
        selected = json.loads(invoke(exe, '--list', '--suite', 'smoke', '--case', names[-1]).stdout)
        assert selected == [catalog[-1]], 'selection changed case metadata or seed'
        for policy in (*POLICIES, 'all', 'reductions', ','.join(POLICIES)):
            result = invoke(exe, '--list', '--case', names[0], '--schedule', policy)
            assert result.returncode == 0 and json.loads(result.stdout) == [catalog[0]], (policy, result.stderr)
        DiagnosticsCliTests.run(exe)
        result = invoke(exe, '--self-test')
        assert result.returncode == 0 and 'schedule self-test passed' in result.stdout, result.stderr
        # A failing self-test must exit 1 with its own diagnostic, not terminate or look like a usage error.
        for inject, message in (('checker', 'self-test failed: checker injected failure: bitwise mismatch at 0, '
                                            'actual=0x3f800000, expected=0x3f800001'),
                                ('schedule', 'self-test failed: schedule self-test: bias/tile16 selected '
                                             'cuda_matmul16x16x16+epilogue (forced strict 16x16x16 tile')):
            result = invoke(exe, '--self-test', '--inject-failure', inject)
            assert result.returncode == 1 and message in result.stderr, (inject, result.returncode, result.stderr)
        for options in [('--samples', '0'), ('--samples', '1001'), ('--samples', '2x'),
                        ('--warmups', '101'), ('--warmups', '-1'), ('--samples',),
                        ('--mode', 'other'), ('--suite', 'other'), ('--seed', '4294967296'),
                        ('--device', '-1'), ('--unknown',), ('--schedule',), ('--schedule', 'fast'),
                        ('--cache-dir',), ('--cache-dir', ''),
                        ('--aa-diagnostics',), ('--diagnostics-self-test',),
                        ('--aa-diagnostics', '--list', '--output-dir', 'unused'),
                        ('--cpu-core', '0'), ('--cpu-core', '-1'), ('--cpu-core', '1024'),
                        ('--batch-launches', '0'), ('--batch-launches', '1000001'), ('--batch-launches', '10'),
                        ('--schedule', 'tile16,tile16'), ('--schedule', 'scalar-reduction,scalar-reduction'),
                        ('--schedule', 'baseline,'),
                        ('--schedule', 'reductions,tile16'), ('--schedule', 'staged32'),
                        ('--schedule', 'scalar32-reduction'), ('--schedule', 'default,scalar32-reduction'),
                        ('--self-test', '--inject-failure', 'other'), ('--self-test', '--verbose'),
                        ('--require', '--self-test')]:
            result = invoke(exe, *options)
            assert result.returncode == 2, (options, result.returncode, result.stderr)
        print('CUDA benchmark CLI and checker smoke passed')
        return 0
    assert args.work_dir is not None
    args.work_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='run-', dir=args.work_dir) as temporary:
        directory = Path(temporary) / 'results'
        command = ['--suite', 'smoke', '--warmups', '0', '--samples', '2', '--schedule', ','.join(POLICIES),
                   '--output-dir', str(directory)]
        if args.require:
            command.append('--require')
        result = invoke(exe, *command, timeout=args.gpu_timeout)
        if result.returncode == 77 and not args.require:
            print(result.stderr)
            return 77
        assert result.returncode == 0, result.stderr
        rows, samples = validate(directory)
        config = json.loads((directory / 'config.json').read_text())
        assert config['warmups'] == 0 and config['samples'] == 2
        assert config['suite'] == 'smoke' and config['mode'] == 'both'
        assert config['schema_version'] == 5 and config['schedules'] == list(POLICIES)
        expected_rows = len(config['cases']) * len(POLICIES) * 2
        assert not config['verify_corpus'] and (rows, samples) == (expected_rows, expected_rows * 2)
        assert {p['kind'] for p in config['cases']} >= {'elementwise', 'matmul', 'batched_matmul',
            'broadcast_matmul', 'composed', 'broadcast', 'reduction'}
        catalog = json.loads(invoke(exe, '--list', '--suite', 'representative').stdout)
        assert {c['name'] for c in config['cases']} == {c['name'] for c in catalog}, 'smoke coverage differs'
        # Preserve every assertion for the original eight smoke cases while
        # the artifact validator checks the complete representative catalog.
        original_smoke = {'elementwise-256', 'matmul-7x13x11', 'batched-2x5x7x3',
                          'batch-broadcast-2x3x5x7x3', 'matmul-bias-sum-7x13x11',
                          'broadcast-31x47', 'sum-17x31-axis0', 'sum-17x31-axis1'}
        assert original_smoke <= {c['name'] for c in config['cases']}
        plans = {policy: [c['plans'][policy] for c in config['cases'] if c['name'] in original_smoke]
                 for policy in POLICIES}
        assert any(len(p['launches']) > 1 for p in plans['baseline'])
        assert any(b['role'] == 'scratch' for p in plans['baseline'] for b in p['bindings'])
        # These small matmuls, batched ones included, stay scalar by default but launch the forced tile.
        assert not any(p['tiled_stages'] for p in plans['baseline'] + plans['default'])
        assert sum(p['tiled_stages'] for p in plans['tile16']) >= 4
        assert any(p['fused_stages'] for p in plans['default'])
        # Only staged32-reduction launches a cuda_reduction. Of the original smoke's reductions it takes the
        # suffix sum and the composed suffix sum after a fused matmul; the prefix sum keeps Default's schedule.
        assert sum(p['reduction_stages'] for p in plans['staged32-reduction']) == 2
        assert any('staged32-reduction not legal' in s['reason'] for p in plans['staged32-reduction']
                   for s in p['stages'])
        assert not any(p['reduction_stages'] for policy in POLICIES if policy != 'staged32-reduction'
                       for p in plans[policy])
        # Default's layouts for catalog workloads, written out by hand: trees over trailing and other axes,
        # one of them split over 32 blocks, and scalar sums in 256-thread and 32-thread blocks.
        default = {c['name']: c['plans']['default'] for c in config['cases']}
        for name, label, block_x, grid_x in (('sum-1024x1024-axis1', 'cuda_tree_reduction1x64x1', 64, 1024),
                                             ('sum-2048x512-axis0', 'cuda_tree_reduction8x32x1', 256, 64),
                                             ('max-33x65x17-axes02', 'cuda_tree_reduction1x64x1', 64, 65),
                                             ('mse-4194304-all', 'cuda_tree_reduction1x1024x32', 1024, 32),
                                             ('sum-17x31-axis1', 'scalar', 256, 1),
                                             ('sum-16x256x128-axis1', 'scalar', 32, 64)):
            launch = default[name]['launches'][-1]
            assert (default[name]['stage_schedules'], launch['block_x'], launch['grid_x']) == (label, block_x, grid_x), \
                (name, default[name]['stage_schedules'], launch)
        assert invoke(exe, *command).returncode != 0, 'existing artifacts were overwritten'
        print(f'CUDA benchmark smoke passed: {rows} summaries, {samples} samples')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
