#!/usr/bin/env python3
"""List calls whose arguments draw from one random generator in more than one argument.

C++ leaves the order of a call's argument evaluations unspecified (GCC goes
right to left, clang left to right), so such a call gives each argument
different numbers on different compilers. A braced list is sequenced left to
right and is not flagged. Usage: unsequenced_draws.py FILE...
"""
import re
import sys

GENERATOR = re.compile(r"\b(?:HostRandom|std::mt19937(?:_64)?|std::minstd_rand|std::default_random_engine)\s+(\w+)")
LAMBDA = re.compile(r"\bauto\s+(\w+)\s*=\s*\[")
FUNCTION = re.compile(r"^(?:static\s+|inline\s+)*[\w:<>]+\s+(\w+)\s*\(([^)]*)\)\s*\{", re.M)


# intellect's functions and modules that draw from nn::default_generator().
LIBRARY_DRAWS = re.compile(
    r"(?:std::make_shared<\s*)?\bnn::(?:uniform|rand|normal|randn|kaiming_uniform|kaiming_normal|"
    r"xavier_uniform|xavier_normal|dropout|Linear|Conv2d|Embedding|MultiheadAttention|Dropout)\b(?:\s*>)?")
METHOD = re.compile(r"\b(?:[\w:<>]+\s+)+(\w+)\s*\([^;{)]*\)\s*(?:const\s*)?\{")


def member_draws(text):
    """Names of the methods of a struct that hold a HostRandom and draw from it."""
    names = set()
    for m in re.finditer(r"\bstruct\s+\w+\s*\{", text):
        struct = body(text, m.end() - 1)
        member = re.search(r"\bHostRandom\s+(\w+)\s*;", struct)
        if not member:
            continue
        uses = {member.group(1)}
        while True:
            before = len(names)
            for d in METHOD.finditer(struct):
                if re.search(r"\b(?:%s)\b" % "|".join(sorted(uses | names)), body(struct, d.end() - 1)):
                    names.add(d.group(1))
            if len(names) == before:
                break
    return names


def strip(text):
    text = re.sub(r"//[^\n]*", lambda m: " " * len(m.group()), text)
    text = re.sub(r"/\*.*?\*/", lambda m: re.sub(r"[^\n]", " ", m.group()), text, flags=re.S)
    text = re.sub(r'"(?:\\.|[^"\\])*"', lambda m: '"' + " " * (len(m.group()) - 2) + '"', text)
    return LIBRARY_DRAWS.sub(lambda m: "nn__draw" + " " * (len(m.group()) - 8), text)


def body(text, start):
    depth = 0
    for i in range(text.index("{", start), len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if depth == 0:
            return text[start:i]
    return text[start:]


def enclosing_end(text, offset):
    depth = 0
    for i in range(offset, len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if depth < 0:
            return i
    return len(text)


def drawing_scopes(text, generators):
    """Map each name that draws to the offset ranges where it means the drawing lambda or function."""
    scopes = {g: [(0, len(text))] for g in generators | {"host_random"}}
    while True:
        before = sum(map(len, scopes.values()))
        for m in LAMBDA.finditer(text):
            name, lambda_body = m.group(1), body(text, m.end())
            span = (m.end(), enclosing_end(text, m.start()))
            if span not in scopes.get(name, []) and any(
                    draws_at(scopes, t.group(), m.end() + t.start()) for t in re.finditer(r"\b\w+\b", lambda_body)):
                scopes.setdefault(name, []).append(span)
        for m in FUNCTION.finditer(text):
            if "HostRandom" in m.group(2) and (0, len(text)) not in scopes.get(m.group(1), []):
                scopes.setdefault(m.group(1), []).append((0, len(text)))
        if sum(map(len, scopes.values())) == before:
            return scopes


def draws_at(scopes, name, offset):
    return any(start <= offset < end for start, end in scopes.get(name, ()))


class Group:
    def __init__(self, opener, start, draws):
        self.opener, self.start, self.draws = opener, start, draws
        self.units = 0  # drawing operands between two sequenced points
        self.arg_draws = False  # the current argument or element draws
        self.args = 0  # a call's arguments that draw
        self.flag = False

    def close_operands(self):
        self.flag |= self.units >= 2
        self.arg_draws |= self.units > 0
        self.units = 0

    def close_arg(self):
        self.close_operands()
        self.args += self.arg_draws
        self.draws |= self.arg_draws
        self.arg_draws = False


# Operators of lower precedence than arithmetic whose left operand C++17 sequences before
# the right. (<< and [] sequence theirs too, but bind tighter than operators that do not.)
SEQUENCED = {"&&", "||", "?", ":", "="} | {op + "=" for op in "+-*/%&|^"}
CONTROL = {"if", "while", "for", "switch", "return"}
BLOCK_BEFORE = {")", "]", "mutable", ";", "{", "}", ":", "else", "do", "try", ""}
TOKEN = re.compile(r"&&|\|\||<<|>>|==|!=|<=|>=|[-+*/%&|^]=|[(){},;]|\b\w+\b|[^\s\w]")


def calls(text, scopes):
    """Yield (offset, text) of each group whose draws C++ leaves unsequenced.

    A call's arguments are unsequenced with each other, and so are the operands
    of an operator within one argument or statement. Statements, a braced list's
    elements, the operands of the operators in SEQUENCED, and a lambda's body
    (which runs later) are not.
    """
    stack = [Group("{", 0, False)]
    stack[0].block, stack[0].control = True, False
    previous = ""
    for m in TOKEN.finditer(text):
        t = m.group()
        if t in "({":
            group = Group(t, m.start(), t == "(" and draws_at(scopes, previous, m.start() - 1))
            group.block = t == "{" and (previous in BLOCK_BEFORE and not (previous == "{" and not stack[-1].block))
            group.control = t == "(" and previous in CONTROL
            stack.append(group)
        elif t in ")}" and len(stack) > 1:
            group = stack.pop()
            group.close_arg()
            if group.opener == "(" and group.args >= 2 and not group.control:
                group.flag = True
            if group.flag:
                yield group.start, text[group.start:m.end()]
            if group.block or group.control:
                stack[-1].close_arg()
            elif group.draws:
                stack[-1].units += 1
        elif t in (",", ";"):
            stack[-1].close_arg()
        elif t in SEQUENCED:
            stack[-1].close_operands()
        elif re.match(r"\w", t) and draws_at(scopes, t, m.start()) and not text[m.end():].lstrip().startswith("("):
            stack[-1].units += 1
        previous = t


def main(paths):
    found = 0
    methods = set().union(*(member_draws(strip(open(path).read())) for path in paths))
    for path in paths:
        text = strip(open(path).read())
        if methods:
            calls_through = re.compile(r"(?<=\.|>)(?:%s)\b(?=\s*\()" % "|".join(sorted(methods)))
            text = calls_through.sub(lambda m: "nn__draw".ljust(len(m.group())) if len(m.group()) >= 8
                                     else "nn__draw", text)
        generators = set(GENERATOR.findall(text)) | {"nn__draw"}
        scopes = drawing_scopes(text, generators)
        seen = set()
        for start, call in calls(text, scopes):
            line = text.count("\n", 0, start) + 1
            if line in seen:
                continue
            seen.add(line)
            found += 1
            print(f"{path}:{line}: {' '.join(call.split())[:140]}")
    return found


if __name__ == "__main__":
    print(f"{main(sys.argv[1:])} calls", file=sys.stderr)
