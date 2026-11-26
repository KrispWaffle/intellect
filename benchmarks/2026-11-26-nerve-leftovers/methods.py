"""List every method in trace.cpp's dump: segment, subchannel, method and its
values, one line each. A header word's top three bits give its form: 1 counts
up, 3 repeats one method, 4 carries a value in the header, 5 counts up once.
  methods.py TRACE [METHOD...]   only the methods given, in hex, if any
"""
import sys


def walk(words):
    i = 0
    while i < len(words):
        header = words[i]
        form, count, subchannel, method = header >> 29, (header >> 16) & 0x1FFF, (header >> 13) & 7, (header & 0xFFF) << 2
        i += 1
        if form == 4:
            yield subchannel, method, [count]
            continue
        values = words[i:i + count]
        i += count
        for k, value in enumerate(values):
            step = k if form == 1 else (min(k, 1) if form == 5 else 0)
            yield subchannel, method + 4 * step, [value]


def main():
    wanted = {int(m, 16) for m in sys.argv[2:]}
    for line in open(sys.argv[1]):
        parts = line.split()
        if parts[0] == "scenario":
            print(line.rstrip())
        elif parts[0] == "segment":
            words = [int(w, 16) for w in parts[parts.index("words") + 2:]]
            for subchannel, method, values in walk(words):
                if not wanted or method in wanted:
                    print(f"{parts[2]} subchannel {subchannel} method 0x{method:04x} = {' '.join(f'0x{v:x}' for v in values)}")


if __name__ == "__main__":
    main()
