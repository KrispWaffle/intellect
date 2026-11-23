"""Names what trace.cpp recorded: every method of every segment, and every
launch descriptor's fields, from NVIDIA's headers.

    python3 decode.py trace.txt <methods.py> <qmd header> [--summary]

<methods.py> is a file of NAME = value lines for the host, compute and copy
classes, such as tinygrad's runtime/autogen/nv_570.py. <qmd header> is
clc6c0qmd.h for Ampere or clcec0qmd.h for Blackwell. A descriptor that is not
in host memory is rebuilt from the segments that wrote it, in its scenario or
an earlier one: through inline-to-memory methods (LOAD_INLINE_DATA) or as an
inline descriptor (SET_INLINE_QMD_ADDRESS, LOAD_INLINE_QMD_DATA). --summary
prints one line per descriptor with the fields that order one launch after
another.
"""
import re
import sys
from collections import defaultdict

SUMMARY_FIELDS = ("CTA_RASTER_WIDTH", "GRID_WIDTH", "CWD_MEMBAR_TYPE", "DEPENDENT_QMD0_ENABLE", "DEPENDENT_QMD0_ACTION",
                  "DEPENDENT_QMD0_POINTER", "RELEASE0_ENABLE", "RELEASE0_MEMBAR_TYPE", "RELEASE1_ENABLE",
                  "RELEASE1_MEMBAR_TYPE", "INVALIDATE_SHADER_DATA_CACHE", "INVALIDATE_TEXTURE_DATA_CACHE",
                  "INVALIDATE_SHADER_CONSTANT_CACHE", "CONSTANT_BUFFER_INVALIDATE_0", "SM_GLOBAL_CACHING_ENABLE",
                  "DISABLE_AUTO_INVALIDATE", "CWD_MEMBAR_TASK_CHASING_ENABLE", "FREE_CTA_SLOTS_EMPTY_SM")


def method_names(path):
    """Method offsets by class prefix. A name is a method when the file also
    gives it a field (NAME_FIELD = (high, low)); other hex names are values."""
    text = open(path).read()
    values = dict(re.findall(r"^(NV[0-9A-F]{4}_\w+) = \(?0x([0-9a-fA-F]+)\)?\s*$", text, re.M))
    fields = set()
    for field in re.findall(r"^(NV[0-9A-F]{4}_\w+) = \(\d+, \d+\)", text, re.M):
        parts = field.split("_")
        fields.update("_".join(parts[:i]) for i in range(2, len(parts)))
    indexed = dict(re.findall(r"^(NV[0-9A-F]{4}_\w+) = lambda i: \(0x([0-9a-fA-F]+)\+\(i\)\*4\)", text, re.M))
    names = defaultdict(dict)
    for name, value in values.items():
        if name in fields:
            names[name[2:6]].setdefault(int(value, 16), name)
    for name, value in indexed.items():
        names[name[2:6]].setdefault(int(value, 16), name + "(0)")
    return names


def qmd_fields(path):
    """Every descriptor version the header defines, newest first, as
    (version, fields, enums). An indexed field such as
    CONSTANT_BUFFER_VALID(i) becomes _0 to _7."""
    text = open(path).read()
    versions = []
    for version in sorted(set(re.findall(r"#define NV[0-9A-F]{4}_(QMDV\d\d_\d\d)_", text)), reverse=True):
        fields = {}
        for name, high, low in re.findall(rf"#define NV[0-9A-F]{{4}}_{version}_(\w+)\s+MW\((\d+):(\d+)\)", text):
            fields[name] = (int(high), int(low))
        pattern = rf"#define NV[0-9A-F]{{4}}_{version}_(\w+)\(i\)\s+MW\(\((\d+)\+\(i\)\*(\d+)\):\((\d+)\+\(i\)\*(\d+)\)\)"
        for name, high, high_stride, low, low_stride in re.findall(pattern, text):
            for i in range(8):
                fields[f"{name}_{i}"] = (int(high) + i * int(high_stride), int(low) + i * int(low_stride))
        enums = defaultdict(dict)
        for name, value in re.findall(rf"#define NV[0-9A-F]{{4}}_{version}_(\w+)\s+0x([0-9a-fA-F]+)", text):
            for field in fields:
                base = re.sub(r"_\d$", "", field)
                if name.startswith(base + "_") and name not in fields:
                    enums[field][int(value, 16)] = name[len(base) + 1:]
        versions.append((version, fields, enums))
    return versions


def version_of(words, versions):
    """The version whose major and minor fields name it, else the newest."""
    for version, fields, enums in versions:
        major, minor = int(version[4:6]), int(version[7:9])
        if "QMD_MAJOR_VERSION" in fields and "QMD_MINOR_VERSION" in fields and \
                bits(words, *fields["QMD_MAJOR_VERSION"]) == major and bits(words, *fields["QMD_MINOR_VERSION"]) == minor:
            return version, fields, enums
    return versions[0]


def bits(words, high, low):
    value = 0
    for bit in range(high, low - 1, -1):
        value = value << 1 | ((words[bit // 32] >> (bit % 32)) & 1)
    return value


def decode_qmd(words, fields, enums):
    out = {}
    for name, (high, low) in fields.items():
        if high // 32 >= len(words):
            continue
        value = bits(words, high, low)
        if value:
            out[name] = enums.get(name, {}).get(value, hex(value))
    return out


class Segment:
    def __init__(self, names):
        self.names = names
        self.classes = {}
        self.memory = {}

    def method_name(self, subchannel, method):
        if method < 0x100:
            return self.names["C56F"].get(method, f"host 0x{method:x}")
        bound = self.classes.get(subchannel)
        guess = ["C7B5", "C6B5"] if subchannel == 4 else ["C7C0", "C6C0"]
        for prefix in ([f"{bound:04X}"] if bound else guess):
            if method in self.names.get(prefix, {}):
                return self.names[prefix][method]
        if 0x320 <= method < 0x320 + 4 * 96:
            return f"LOAD_INLINE_QMD_DATA({(method - 0x320) // 4})"
        return f"0x{method:x}"

    def walk(self, words):
        k, i2m = 0, {}
        while k < len(words):
            header = words[k]
            op, count, subchannel, method = header >> 29, (header >> 16) & 0x1FFF, (header >> 13) & 7, (header & 0xFFF) << 2
            if op == 4:
                yield subchannel, method, count
                k += 1
                continue
            for j in range(count):
                m = method if op == 3 else method + 4 if op == 5 and j else method + 4 * j
                value = words[k + 1 + j]
                if m == 0 and value:
                    self.classes[subchannel] = value
                name = self.method_name(subchannel, m)
                if name.endswith("OFFSET_OUT_UPPER"):
                    i2m["upper"] = value
                elif name.endswith("OFFSET_OUT"):
                    i2m["at"] = (i2m.get("upper", 0) << 32) | value
                elif name.endswith("LOAD_INLINE_DATA"):
                    self.memory[i2m["at"]] = value
                    i2m["at"] += 4
                yield subchannel, m, value
            k += 1 + count


def main():
    trace, methods, header = sys.argv[1:4]
    summary = "--summary" in sys.argv
    names = method_names(methods)
    versions = qmd_fields(header)
    print(f"descriptor fields: {', '.join(v for v, _, _ in versions)} from {header.split('/')[-1]}")
    segment = Segment(names)

    def show_qmd(where, words):
        version, fields, enums = version_of(words, versions)
        q = decode_qmd(words, fields, enums)
        if summary:
            picked = " ".join(f"{f}={q[f]}" for f in SUMMARY_FIELDS if f in q)
            print(f"  {where}, {version}: {picked}")
        else:
            print(f"  {where}, {version}:")
            for name, value in q.items():
                print(f"    {name} = {value}")

    for line in open(trace):
        parts = line.split()
        if parts[0] == "scenario":
            print(line.rstrip())
        elif parts[0] == "segment":
            words = [int(w, 16) for w in parts[parts.index("words") + 2:]]
            print(f" segment {parts[2]} {' '.join(parts[3:parts.index('words') + 2])}")
            inline, at = [], 0

            def flush():
                for i, word in enumerate(inline):
                    segment.memory[at + 4 * i] = word
                show_qmd(f"inline descriptor, stored at 0x{at:x}", inline)

            for subchannel, method, value in segment.walk(words):
                name = segment.method_name(subchannel, method)
                if "LOAD_INLINE_QMD_DATA" in name:
                    inline.append(value)
                    continue
                if inline:
                    flush()
                    inline = []
                if name.endswith("SET_INLINE_QMD_ADDRESS_A"):
                    # Blackwell's libcuda also sets bit 30 here; addresses
                    # below 2^56 need only the low bits.
                    at = (value & 0xffff) << 40
                elif name.endswith("SET_INLINE_QMD_ADDRESS_B"):
                    at |= value << 8
                if not summary and not name.endswith("LOAD_INLINE_DATA"):
                    print(f"  {subchannel} {name} = 0x{value:x}")
            if inline:
                flush()
        elif parts[0] == "descriptor":
            address = int(parts[1], 16)
            if parts[2] == "unmapped":
                words = [segment.memory.get(address + 4 * i) for i in range(96)]
                if words[0] is None:
                    print(f" descriptor {parts[1]}: not in host memory and not written by any segment so far")
                    continue
                words = [w or 0 for w in words]
                where = f"descriptor {parts[1]}, from the segments that wrote it"
            else:
                words = [int(w, 16) for w in parts[2:]]
                where = f"descriptor {parts[1]}"
            show_qmd(where, words)


if __name__ == "__main__":
    main()
