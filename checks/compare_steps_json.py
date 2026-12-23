"""
R15: a later analysis of the same runs has to hold everything the analysis of 23 Dec 2026 (steps.json) holds,
unchanged. Reads two JSON files and writes nothing.

  python checks/compare_steps_json.py results/eval/r15/steps.json results/eval/r15/steps_look.json
  python checks/compare_steps_json.py --selftest

It walks the FIRST file. Every key of it has to be in the second file at the same place, with the same value:
texts, true/false and "no value" exactly; whole numbers (counts) exactly; other numbers to 1e-9 of their size (the
same code on the same files gives the same digits; the allowance is only for sums taken in another order; numbers
that differ by less than 1e-15 are taken as the same, which in steps.json only concerns uncertainties of about
1e-17). A value that is not a number or is infinite on one side only is different. Lists have to have the same
length.
What the second file holds in addition is counted and named, not judged: a later analysis is allowed to give more.
Exit code 0 if nothing is missing and nothing differs, 1 otherwise.
"""
import json
import math
import sys

REL = 1e-9
ABS = 1e-15


def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def walk(a, b, path, found):
    """a: the value of the first file, b: of the second. found: dict of lists 'missing', 'different', 'added',
    and the counters 'values', 'identical', 'largest' (largest difference of two numbers relative to their size)."""
    if isinstance(a, dict):
        if not isinstance(b, dict):
            found["different"].append((path, "a table in the first file, not in the second")); return
        for k, v in a.items():
            if k not in b:
                found["missing"].append(f"{path}/{k}")
            else:
                walk(v, b[k], f"{path}/{k}", found)
        for k in b:
            if k not in a:
                found["added"].append(f"{path}/{k}")
    elif isinstance(a, list):
        if not isinstance(b, list) or len(a) != len(b):
            found["different"].append((path, f"a list of {len(a)} in the first file, {'a list of ' + str(len(b)) if isinstance(b, list) else 'no list'} in the second")); return
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", found)
    else:
        found["values"] += 1
        if is_number(a) and is_number(b):
            if a == b:
                found["identical"] += 1; return
            if isinstance(a, int) and isinstance(b, int):      # counts: exactly, whatever their size
                found["different"].append((path, f"{a!r} in the first file, {b!r} in the second")); return
            if not (math.isfinite(a) and math.isfinite(b)):    # not-a-number or infinite on either side (equal infinities were taken above)
                found["different"].append((path, f"{a!r} in the first file, {b!r} in the second")); return
            rel = abs(a - b) / max(abs(a), abs(b))
            found["largest"] = max(found["largest"], rel)
            if not (abs(a - b) <= ABS or rel <= REL):
                found["different"].append((path, f"{a!r} in the first file, {b!r} in the second"))
        elif type(a) is type(b) and a == b:
            found["identical"] += 1
        else:
            found["different"].append((path, f"{a!r} in the first file, {b!r} in the second"))


def compare(a, b):
    found = {"missing": [], "different": [], "added": [], "values": 0, "identical": 0, "largest": 0.0}
    walk(a, b, "", found)
    return found


def report(found, first, second, show=20):
    lines = [f"{first} against {second}: {found['values']} values of the first file looked at, {found['identical']} identical to the last digit, "
             f"largest difference between two numbers {found['largest']:.1e} of their size (allowed {REL:.0e})"]
    for name, text in (("missing", "in the first file and not in the second"), ("different", "different")):
        items = found[name]
        lines.append(f"{len(items)} {text}" + (":" if items else ""))
        for it in items[:show]:
            lines.append("    " + (it if isinstance(it, str) else f"{it[0]}: {it[1]}"))
        if len(items) > show:
            lines.append(f"    ... and {len(items) - show} more")
    lines.append(f"{len(found['added'])} places only in the second file (allowed)" + (":" if found["added"] else ""))
    kinds = {}
    for p in found["added"]:                                   # name each kind of added place once: the last part of its path
        kinds.setdefault(p.rsplit("/", 1)[-1], []).append(p)
    for k, ps in list(kinds.items())[:show]:
        lines.append(f"    '{k}' in {len(ps)} places, for example {ps[0]}")
    ok = not found["missing"] and not found["different"]
    lines.append("RESULT: everything the first file holds is in the second unchanged" if ok else "RESULT: the second file does NOT hold everything of the first unchanged")
    return lines, ok


def selftest():
    def check(text, cond):
        print(("PASS  " if cond else "FAIL  ") + text); return bool(cond)
    base = {"a": 1.5, "b": {"c": [1, 2.0, None, "x"], "d": True, "e": {"f": 3}}, "g": "held"}
    import copy
    ok = True
    same = compare(base, copy.deepcopy(base))
    ok &= check("two equal files: nothing missing, nothing different, all 8 values identical", report(same, "1", "2")[1] and same["values"] == 8 and same["identical"] == 8 and not same["added"])
    more = copy.deepcopy(base); more["b"]["new"] = {"x": 1}; more["look"] = [1, 2]
    f = compare(base, more)
    ok &= check("the second file holds more: allowed, and the two added places are named", report(f, "1", "2")[1] and f["added"] == ["/b/new", "/look"])
    ok &= check("the other way round (the first file holds more): the two places are missing", not report(compare(more, base), "1", "2")[1] and compare(more, base)["missing"] == ["/b/new", "/look"])
    for text, change in (("a number changed in its sixth digit", lambda d: d.__setitem__("a", 1.50001)),
                         ("a number in a list changed", lambda d: d["b"]["c"].__setitem__(1, 2.1)),
                         ("a number became 'no value'", lambda d: d.__setitem__("a", None)),
                         ("'no value' became a number", lambda d: d["b"]["c"].__setitem__(2, 0.0)),
                         ("a reading changed from held to undecided", lambda d: d.__setitem__("g", "undecided")),
                         ("true became false", lambda d: d["b"].__setitem__("d", False)),
                         ("true became the number 1", lambda d: d["b"].__setitem__("d", 1)),
                         ("a list lost its last value", lambda d: d["b"]["c"].pop()),
                         ("a table became a number", lambda d: d["b"].__setitem__("e", 3)),
                         ("a number deep inside changed", lambda d: d["b"]["e"].__setitem__("f", 4))):
        other = copy.deepcopy(base); change(other)
        f = compare(base, other)
        ok &= check(f"{text}: found ({len(f['different'])} different)", not report(f, "1", "2")[1] and len(f["different"]) == 1 and not f["missing"])
    for text, first, second in (("not-a-number in the second file against a number", {"a": 1.5}, {"a": float("nan")}),
                                ("not-a-number in the first file against a number", {"a": float("nan")}, {"a": 1.5}),
                                ("infinite against a number", {"a": 1.5}, {"a": float("inf")}),
                                ("a count of 3,000,000,000 against 3,000,000,001", {"a": 3000000000}, {"a": 3000000001}),
                                ("a longer list in the second file", {"a": [1, 2]}, {"a": [1, 2, 3]}),
                                ("a table inside a list with one number changed", {"a": [{"x": 1.0, "y": [2.0, {"z": 3.0}]}]}, {"a": [{"x": 1.0, "y": [2.0, {"z": 3.5}]}]}),
                                ("a table inside a list with a key missing", {"a": [{"x": 1.0, "y": 2.0}]}, {"a": [{"x": 1.0}]}),
                                ("zero against 1e-12", {"a": 0.0}, {"a": 1e-12}),
                                ("a number against the same number as a text", {"a": 1.5}, {"a": "1.5"})):
        f = compare(first, second)
        ok &= check(f"{text}: found", not report(f, "1", "2")[1] and len(f["different"]) + len(f["missing"]) == 1)
    ok &= check("a table inside a list with a key added in the second file: allowed and named", report(compare({"a": [{"x": 1.0}]}, {"a": [{"x": 1.0, "new": 2}]}), "1", "2")[1]
                and compare({"a": [{"x": 1.0}]}, {"a": [{"x": 1.0, "new": 2}]})["added"] == ["/a[0]/new"])
    ok &= check("two numbers that differ by less than 1e-15 (1e-17 against 3e-17) are taken as the same; 1e-12 against 2e-12 is different",
                report(compare({"a": 1e-17}, {"a": 3e-17}), "1", "2")[1] and not report(compare({"a": 1e-12}, {"a": 2e-12}), "1", "2")[1])
    tiny = copy.deepcopy(base); tiny["a"] = 1.5 * (1 + 1e-12)
    f = compare(base, tiny)
    ok &= check(f"a number that differs by 1e-12 of its size passes and is reported as the largest difference ({f['largest']:.1e}), not as identical", report(f, "1", "2")[1] and 5e-13 < f["largest"] < 2e-12 and f["identical"] == 7)
    whole = copy.deepcopy(base); whole["a"] = 1; whole["b"]["e"]["f"] = 3.0
    ok &= check("1.5 against 1 is different; 3 against 3.0 is the same number", len(compare(base, whole)["different"]) == 1 and compare({"f": 3}, {"f": 3.0})["identical"] == 1)
    lines, _ = report(compare(base, more), "first.json", "second.json")
    ok &= check("the report names the files, the counts and the result", "first.json against second.json" in lines[0] and lines[-1].startswith("RESULT: everything") and any("'new' in 1 places" in line for line in lines))
    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        return selftest()
    if len(sys.argv) != 3:
        print(__doc__); return 1
    first, second = sys.argv[1], sys.argv[2]
    with open(first) as f:
        a = json.load(f)
    with open(second) as f:
        b = json.load(f)
    lines, ok = report(compare(a, b), first, second)
    for line in lines:
        print(line)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
