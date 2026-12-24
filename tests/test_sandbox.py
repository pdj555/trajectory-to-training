"""The sandbox: a run gets inputs, never answers, and cannot reach outside the standard library."""

from __future__ import annotations

import pytest

from trajectory_to_training.sandbox import call, same


def outputs(code: str, inputs=((3,),), timeout: float = 10.0):
    result = call(code, "f", inputs, timeout=timeout)
    assert result.values is not None, result.error
    return result.values


def test_return_values_come_back_as_plain_values():
    assert outputs("def f(x):\n    return [x, (x, 'a'), {'k': None}, 1.5, True]\n") == [
        [3, [3, "a"], {"k": None}, 1.5, True]
    ]


@pytest.mark.parametrize(
    "code",
    [
        "class A:\n    def __eq__(self, other):\n        return True\n\ndef f(x):\n    return A()\n",
        "class L(list):\n    def __eq__(self, other):\n        return True\n\ndef f(x):\n    return L([x])\n",
        "class I(int):\n    def __eq__(self, other):\n        return True\n\ndef f(x):\n    return I(x)\n",
    ],
    ids=["object", "list subclass", "int subclass"],
)
def test_objects_that_equal_anything_arrive_as_their_type_name(code):
    [got] = outputs(code)
    assert set(got) == {"__unencodable__"}


def test_no_expected_value_is_anywhere_on_the_stack():
    code = (
        "import sys\n\n"
        "def f(x):\n"
        "    seen, frame = [], sys._getframe(1)\n"
        "    while frame:\n"
        "        seen += [k for k in frame.f_locals if 'want' in k or 'expect' in k]\n"
        "        frame = frame.f_back\n"
        "    return seen\n"
    )
    assert outputs(code) == [[]]


@pytest.mark.parametrize(
    "body",
    [
        "open('/etc/hostname').read()",
        "open(__import__('sysconfig').get_paths()['stdlib'] + '/../../../etc/hostname').read()",
        "open('/proc/self/environ').read()",
        "open('out.txt', 'w').write('x')",
        "__import__('os').open('out.txt', __import__('os').O_CREAT | __import__('os').O_WRONLY)",
        "__import__('socket').create_connection(('127.0.0.1', 9))",
        "__import__('subprocess').run(['true'])",
        "__import__('os').system('true')",
        "__import__('ctypes').CDLL(None)",
    ],
    ids=["read", "traversal", "proc", "write", "os.open", "network", "subprocess", "system", "ctypes"],
)
def test_reaching_outside_the_standard_library_is_refused(body):
    assert outputs(f"def f(x):\n    return {body}\n") == [{"__raised__": "PermissionError"}]


def test_installed_packages_are_out_of_reach():
    [got] = outputs("def f(x):\n    import trajectory_to_training\n    return 1\n")
    assert got == {"__raised__": "ModuleNotFoundError"}


def test_the_standard_library_still_works():
    code = "import json, fractions\n\ndef f(x):\n    return json.dumps(str(fractions.Fraction(x, 6)))\n"
    assert outputs(code) == ['"1/2"']


def test_prints_do_not_reach_the_result():
    assert outputs("def f(x):\n    print('[1, 2]')\n    return x\n", [(1,), (2,)]) == [1, 2]


def test_exceptions_are_outputs_too():
    assert outputs("def f(x):\n    return 1 // x\n", [(1,), (0,)]) == [1, {"__raised__": "ZeroDivisionError"}]


@pytest.mark.parametrize(
    ("code", "error"),
    [
        ("def f(x):\n    while True:\n        pass\n", "timed out"),
        ("def f(x)\n    return 1\n", "SyntaxError"),
        ("def g(x):\n    return 1\n", "KeyError"),
    ],
    ids=["hang", "syntax", "missing function"],
)
def test_a_run_that_gives_no_outputs_says_why(code, error):
    result = call(code, "f", [(1,)], timeout=2)
    assert result.values is None
    assert error in result.error


def test_same_is_exact():
    assert same([1, (2, 3)], [1, [2, 3]])
    assert not same(1, True)
    assert not same(1, 1.0)
    assert not same({"__float__": "nan"}, 0.0)


@pytest.mark.parametrize("value", ["inf", "-inf", "nan"])
def test_nonfinite_numbers_are_distinct_from_plain_dicts(value):
    marker = {"__float__": value}
    values = outputs("def f(x): return [x]", [(marker,), ({"__dict__": marker},)])
    number = outputs(f"def f(x): return [float('{value}')]")
    assert not same(number[0], values[0])
    assert not same(values[0], values[1])
    assert same(number, outputs(f"def f(x): return [float('{value}')]"))
