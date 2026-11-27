"""List the captured kernels whose source a variant changes.

Usage: python3 affected.py EMIT_DIR -> lines "program variant kernel_id kernel"
"""
import pathlib, re, sys

def kernels(path):
    found, key, body = {}, None, []
    for line in path.read_text(errors="replace").splitlines():
        m = re.match(r"// Captured kernel (\d+): (\S+)", line)
        if m:
            if key: found[key] = "\n".join(body)
            key, body = (int(m.group(1)), m.group(2)), []
        elif key:
            body.append(line)
    if key: found[key] = "\n".join(body)
    return found

d = pathlib.Path(sys.argv[1])
for main in sorted(d.glob("*.main.emit")):
    program = main.name[: -len(".main.emit")]
    base = kernels(main)
    for variant in sorted({p.name.split(".")[1] for p in d.glob(program + ".*.emit")} - {"main"}):
        other = kernels(d / f"{program}.{variant}.emit")
        if set(other) != set(base):
            print(program, variant, "KERNEL SET DIFFERS", file=sys.stderr)
        for key in sorted(base):
            if other.get(key) != base[key]:
                print(program, variant, key[0], key[1])
