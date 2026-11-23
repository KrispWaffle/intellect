"""sample.py OUT TREE_A TREE_B: every 2 s until OUT.stop exists, writes one
line: seconds since the start, then for each tree the tests its ctest runs
and how many of them hold a slot of per-test-lock.patch
(/tmp/intellect-gpu.lock.0 or .1), then whether any process holds
/tmp/intellect-gpu.lock exclusively, which in the whole mode of measure.sh
includes the measured runs. A run's ctest is the one whose --test-dir is the
tree, so the ctest processes some tests start of their own do not count."""
import os
import sys
import time

out, trees = sys.argv[1], sys.argv[2:4]


def inode(path):
    try:
        return str(os.stat(path).st_ino)
    except OSError:
        return None


def locks():
    slots = {inode(f'/tmp/intellect-gpu.lock.{slot}') for slot in (0, 1)} - {None}
    gpu = inode('/tmp/intellect-gpu.lock')
    holders, exclusive = set(), False
    with open('/proc/locks') as table:
        for line in table:
            words = line.split()
            if '->' in words:
                continue
            file = words[-3].split(':')[-1]
            if file in slots:
                holders.add(int(words[-4]))
            exclusive |= file == gpu and 'WRITE' in words
    return holders, exclusive


def processes():
    found = {}
    for name in os.listdir('/proc'):
        if name.isdigit():
            try:
                with open(f'/proc/{name}/stat') as stat:
                    parent = int(stat.read().rsplit(')', 1)[1].split()[1])
                with open(f'/proc/{name}/cmdline', 'rb') as cmdline:
                    found[int(name)] = (parent, cmdline.read().split(b'\0'))
            except (OSError, IndexError, ValueError):
                pass
    return found


with open(out, 'w') as log:
    start = time.time()
    while not os.path.exists(out + '.stop'):
        procs, (holders, exclusive) = processes(), locks()
        row = [f'{time.time() - start:.0f}']
        for name, tree in zip('AB', trees):
            ctests = [pid for pid, (_, args) in procs.items()
                      if args[0].endswith(b'ctest') and b'--test-dir' in args
                      and args[args.index(b'--test-dir') + 1:][:1] == [tree.encode()]]
            tests = [pid for pid, (parent, _) in procs.items() if parent in ctests]
            row.append(f'{name} tests={len(tests)} slots={sum(pid in holders for pid in tests)}')
        row.append(f'exclusive={int(exclusive)}')
        log.write(' '.join(row) + '\n')
        log.flush()
        time.sleep(2)
