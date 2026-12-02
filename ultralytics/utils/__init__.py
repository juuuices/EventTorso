# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
"""Local configuration and shared utilities for pose training and validation."""
from __future__ import annotations
import json
import logging
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace
import torch

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CFG_PATH = ROOT / "cfg/default.yaml"
NUM_THREADS = min(8, max(1, (os.cpu_count() or 1) - 1))
LOCAL_RANK = -1
TORCH_VERSION = str(torch.__version__)
VERBOSE = True
LOGGER = logging.getLogger("ultralytics")
LOGGER.setLevel(logging.INFO)
LOGGER.propagate = False
if not LOGGER.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    LOGGER.addHandler(handler)
from ultralytics.utils.tqdm import TQDM


class IterableSimpleNamespace(SimpleNamespace):
    def __iter__(self):
        return iter(vars(self).items())

    def __str__(self):
        return "\n".join((f"{key}={value}" for (key, value) in vars(self).items()))

    def get(self, key, default=None):
        return getattr(self, key, default)


class SimpleClass:
    def __str__(self):
        attr = []
        for a in dir(self):
            v = getattr(self, a)
            if not callable(v) and (not a.startswith("_")):
                if isinstance(v, SimpleClass):
                    s = f"{a}: {v.__module__}.{v.__class__.__name__} object"
                else:
                    s = f"{a}: {v!r}"
                attr.append(s)
        return f"{self.__module__}.{self.__class__.__name__} object with attributes:\n\n" + "\n".join(attr)

    def __repr__(self):
        return self.__str__()


class YAML:
    _CONST = {
        **dict.fromkeys(("", "~", "null", "Null", "NULL", "None")),
        **dict.fromkeys(("true", "True", "TRUE"), True),
        **dict.fromkeys(("false", "False", "FALSE"), False),
        **dict.fromkeys((".inf", ".Inf", ".INF", "+.inf", "+.Inf", "+.INF"), float("inf")),
        **dict.fromkeys(("-.inf", "-.Inf", "-.INF"), float("-inf")),
        **dict.fromkeys((".nan", ".NaN", ".NAN"), float("nan")),
    }
    _ESC = dict(zip('0abt\tnvfre "/\\N_LP', '\x00\x07\x08\t\t\n\x0b\x0c\r\x1b "/\\\x85\xa0\u2028\u2029'))
    _YAML11 = {"y", "n", "yes", "no", "on", "off"}
    _COMMENT = re.compile("[ \\t]#")
    _QUOTED = re.compile("\"(?:[^\"\\\\]|\\\\[\\s\\S])*\"|'(?:[^']|'')*'(?!')")
    _FLOW = re.compile(
        f"\\s*(?:({_QUOTED.pattern})|([\\[\\]{{}},:])|(#.*)|([^\\s,\\[\\]{{}}#](?:[^,\\[\\]{{}}:#]|:(?=[^\\s,\\[\\]{{}}])|(?<=\\S)#)*))"
    )
    _FOLD = "[ \\t]*\\n((?:[ \\t]*\\n)*)[ \\t]*"
    _DQ = re.compile(f"\\\\(x[0-9A-Fa-f]{{2}}|u[0-9A-Fa-f]{{4}}|U[0-9A-Fa-f]{{8}}|\\n[ \\t]*|[\\s\\S])|{_FOLD}")
    _PLAIN = re.compile(
        "(?:\\.\\.?/|[^\\s\\d+.\\-?:,\\[\\]{}#&*!|>'\\\"%@`<=])(?:[^\\n\\r\\t:#]|:(?! |$)|(?<! )#)*(?<! )"
    )

    def __init__(self, text: str):
        self.lines = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").split("\n")
        self.i = 0

    @classmethod
    def save(cls, file="data.yaml", data=None, header=""):
        if data is None:
            data = {}
        file = Path(file)
        file.parent.mkdir(parents=True, exist_ok=True)
        valid_types = (int, float, str, bool, list, tuple, dict, type(None))
        for k, v in data.items():
            if not isinstance(v, valid_types):
                data[k] = str(v)
        with open(file, "w", errors="ignore", encoding="utf-8") as f:
            f.write(header + cls._dump(data))

    @classmethod
    def load(cls, file="data.yaml", append_filename=False):
        assert str(file).lower().endswith((".yaml", ".yml")), f"Not a YAML file: {file}"
        with open(file, errors="ignore", encoding="utf-8") as f:
            s = f.read()
        try:
            data = cls(s).parse()
        except Exception as e:
            raise ValueError(
                f"YAML syntax error in '{file}': {e}\nVerify YAML with https://ray.run/tools/yaml-formatter"
            ) from None
        if data is None:
            data = {}
        elif not isinstance(data, dict):
            raise ValueError(
                f"'{file}' is not a valid YAML mapping. Verify YAML with https://ray.run/tools/yaml-formatter"
            )
        if append_filename:
            data["yaml_file"] = str(file)
        return data

    @classmethod
    def _dump(cls, v, indent: str = "") -> str:
        out = []
        for k, x in v.items() if isinstance(v, dict) else enumerate(v):
            head = f"{indent}{cls._repr(k)}:" if isinstance(v, dict) else f"{indent}-"
            if isinstance(x, (dict, list, tuple)) and x:
                if isinstance(v, dict):
                    out.append(f"{head}\n{cls._dump(x, indent + '  ' if isinstance(x, dict) else indent)}")
                else:
                    out.append(f"{head} {cls._dump(x, indent + '  ')[len(indent) + 2:]}")
            else:
                out.append(f"{head} {cls._repr(x)}\n")
        return "".join(out)

    @classmethod
    def _repr(cls, v) -> str:
        if v is None or v is True or v is False:
            return {None: "null", True: "true", False: "false"}[v]
        if isinstance(v, int):
            return str(v)
        if isinstance(v, float):
            s = {"nan": ".nan", "inf": ".inf", "-inf": "-.inf"}.get((r := repr(float(v))), r)
            return s.replace("e", ".0e") if "e" in s and "." not in s else s
        if isinstance(v, (dict, list, tuple)):
            return "{}" if isinstance(v, dict) else "[]"
        v = str(v)
        if v.isprintable() and cls._PLAIN.fullmatch(v) and (cls._scalar(v) is v) and (v.lower() not in cls._YAML11):
            return v
        return re.sub("[\\x7f-\\x9f]", lambda m: f"\\x{ord(m[0]):02x}", json.dumps(v, ensure_ascii=False))

    @classmethod
    def _scalar(cls, s: str):
        if s in cls._CONST:
            return cls._CONST[s]
        if s[0] in "0123456789+-." and s[-1] in "0123456789.":
            for f in (int, float):
                try:
                    return f(s)
                except ValueError:
                    pass
        return s

    @classmethod
    def _unquote(cls, s: str) -> str:
        (q, s) = (s[0], s[1:-1])
        if q == "'":
            return (re.sub(cls._FOLD, cls._fold, s) if "\n" in s else s).replace("''", "'")
        return cls._DQ.sub(cls._escape, s) if "\\" in s or "\n" in s else s

    @classmethod
    def _escape(cls, m) -> str:
        e = m[1]
        if e is None:
            return cls._fold(m, 2)
        if e[0] == "\n" or len(e) > 1:
            return "" if e[0] == "\n" else chr(int(e[1:], 16))
        if e not in cls._ESC:
            raise ValueError(f"unknown escape '\\{e}' in a double-quoted string, use single quotes for Windows paths")
        return cls._ESC[e]

    @staticmethod
    def _fold(m, group: int = 1) -> str:
        return "\n" * m[group].count("\n") or " "

    def parse(self):
        (n, c) = self._peek()
        while c[:1] == "%" or c == "---" or c.startswith("--- "):
            self.lines[self.i] = "" if c[0] == "%" else c[4:]
            (n, c) = self._peek()
        v = None if n < 0 else self._node(n, c, -1)
        if (m := self._peek())[0] >= 0:
            self._error(f"unexpected {m[1]!r}")
        return v

    def _error(self, msg):
        raise ValueError(f"line {self.i + 1}: {msg}")

    def _peek(self):
        while self.i < len(self.lines):
            line = self.lines[self.i]
            c = line.strip(" \t")
            if c and c[0] != "#":
                n = len(line) - len(line.lstrip(" "))
                if line[n] == "\t":
                    self._error("tab indentation")
                return (n, c)
            self.i += 1
        return (-1, "")

    @classmethod
    def _key(cls, c):
        if c[0] in "\"'":
            m = cls._QUOTED.match(c)
            tail = c[m.end() :].lstrip(" \t") if m else ""
            return (cls._unquote(m[0]), tail[1:].strip(" \t")) if tail[:1] == ":" and tail[1:2] in {"", " "} else None
        j = c.find(": ")
        j = len(c) - 1 if j < 0 and c[-1] == ":" else j
        k = c[:j].rstrip(" \t")
        if j <= 0 or not k or c[0] in "[{&*!" or (c[:2] == "- ") or cls._COMMENT.search(k):
            return None
        return (cls._scalar(k), c[j + 1 :].strip(" \t"))

    def _node(self, n, c, p):
        if c == "-" or c.startswith("- "):
            return self._seq(n)
        if self._key(c):
            return self._map(n)
        self.i += 1
        return self._value(c, p)

    def _map(self, n):
        d = {}
        while True:
            (m, c) = self._peek()
            if m < n:
                return d
            kv = self._key(c) if m == n else None
            if kv is None:
                self._error(f"expected 'key: value' at indent {n}, got {c!r}")
            self.i += 1
            d[kv[0]] = self._value(kv[1], n)

    def _seq(self, n):
        out = []
        while True:
            (m, c) = self._peek()
            if m != n or not (c == "-" or c.startswith("- ")):
                if m > n:
                    self._error(f"bad indentation of {c!r}")
                return out
            rest = c[1:].lstrip(" ")
            if not rest or rest[0] == "#":
                self.i += 1
                (m, c) = self._peek()
                out.append(self._node(m, c, n) if m > n else None)
            elif rest == "-" or rest.startswith("- ") or self._key(rest):
                k = n + len(c) - len(rest)
                self.lines[self.i] = " " * k + rest
                out.append(self._node(k, rest, n))
            else:
                self.i += 1
                out.append(self._value(rest, n))

    def _value(self, rest, n):
        if not rest or rest[0] == "#":
            (m, c) = self._peek()
            return self._node(m, c, n) if m > n or (m == n and (c == "-" or c.startswith("- "))) else None
        if rest[0] in "[{\"'":
            (flow, i, k) = (rest[0] in "[{", self.i, 0)
            while True:
                text = "\n".join([rest, *self.lines[i : i + k]])
                end = self._flow_end(text) if flow else m.end() if (m := self._QUOTED.match(text)) else -1
                if end >= 0:
                    break
                if i + k >= len(self.lines):
                    self._error("unterminated flow collection or quoted scalar")
                k = 2 * k or 1
            self.i = i + text.count("\n", 0, end)
            tail = text[end:].split("\n", 1)[0].strip(" \t")
            if tail[:1] not in {"", "#"}:
                self._error(f"unexpected {tail!r}")
            return self._flow(text[:end]) if flow else self._unquote(text[:end])
        if rest[0] in "|>":
            return self._block_scalar(rest, n)
        if rest[0] in "&*!":
            self._error("anchors, aliases and tags are not supported")
        (s, j) = (self._COMMENT.split(rest, maxsplit=1)[0].rstrip(" \t") if "#" in rest else rest, self.i)
        while (m := self._peek())[0] > n:
            s += ("\n" * (self.i - j) or " ") + (
                self._COMMENT.split(m[1], maxsplit=1)[0].rstrip(" \t") if "#" in m[1] else m[1]
            )
            self.i = j = self.i + 1
        if ": " in s or s.endswith(":"):
            self._error(f"mapping inside plain scalar {s!r}")
        return self._scalar(s)

    def _block_scalar(self, header, n):
        h = header.split("#", 1)[0].strip(" \t")
        if not re.fullmatch("[|>]([1-9]?[+-]?|[+-][1-9])", h):
            self._error(f"invalid block scalar header {header!r}, quote values that start with '|' or '>'")
        (lines, ind) = ([], n + int(d[0]) if (d := re.search("\\d", h)) else None)
        while self.i < len(self.lines):
            raw = self.lines[self.i]
            if raw.strip(" \t"):
                m = len(raw) - len(raw.lstrip(" "))
                if m <= n or (ind is not None and m < ind):
                    break
                ind = m if ind is None else ind
            lines.append(raw)
            self.i += 1
        ind = max(map(len, lines), default=0) if ind is None else ind
        (lines, trailing) = ([x[ind:] for x in lines], -(self.i == len(self.lines)))
        while lines and (not lines[-1]):
            lines.pop()
            trailing += 1
        text = "\n".join(lines)
        if h[0] == ">":
            text = re.sub("(?m)^([^ \\n].*)\\n(\\n*)(?=[^ \\n])", lambda m: m[1] + (m[2] or " "), text)
        if "-" in h or trailing < 0:
            return text
        return (text + "\n" if text else "") + "\n" * (trailing if "+" in h else 0)

    @classmethod
    def _flow_end(cls, text):
        depth = 0
        for m in cls._FLOW.finditer(text):
            depth += (m[2] in {"[", "{"}) - (m[2] in {"]", "}"})
            if not depth:
                return m.end()
        return -1

    def _flow(self, text):
        toks = [(m[1], m[2], m[4]) for m in self._FLOW.finditer(text) if not m[3]]
        pos = 0

        def node():
            nonlocal pos
            (q, ind, plain) = toks[pos]
            pos += 1
            if plain and plain[0] in "&*!":
                self._error("anchors, aliases and tags are not supported")
            if q or plain:
                return self._unquote(q) if q else self._scalar(re.sub(self._FOLD, self._fold, plain.rstrip(" \t\n")))
            if ind not in {"[", "{"}:
                self._error(f"unexpected {ind!r} in {text!r}")
            (close, out) = ("]", []) if ind == "[" else ("}", {})
            while toks[pos][1] != close:
                k = node()
                if ind == "[":
                    out.append(k)
                elif toks[pos][1] == ":":
                    pos += 1
                    out[k] = None if toks[pos][1] in {",", "}"} else node()
                else:
                    out[k] = None
                if toks[pos][1] == ",":
                    pos += 1
                elif toks[pos][1] != close:
                    self._error(f"expected ',' or '{close}' in {text!r}")
            pos += 1
            return out

        try:
            return node()
        except IndexError:
            self._error(f"unterminated flow collection {text!r}")


def is_dir_writeable(dir_path: str | Path) -> bool:
    return os.access(str(dir_path), os.W_OK)


def colorstr(*input):
    (*args, string) = input if len(input) > 1 else ("blue", "bold", input[0])
    colors = {
        "black": "\x1b[30m",
        "red": "\x1b[31m",
        "green": "\x1b[32m",
        "yellow": "\x1b[33m",
        "blue": "\x1b[34m",
        "magenta": "\x1b[35m",
        "cyan": "\x1b[36m",
        "white": "\x1b[37m",
        "bright_black": "\x1b[90m",
        "bright_red": "\x1b[91m",
        "bright_green": "\x1b[92m",
        "bright_yellow": "\x1b[93m",
        "bright_blue": "\x1b[94m",
        "bright_magenta": "\x1b[95m",
        "bright_cyan": "\x1b[96m",
        "bright_white": "\x1b[97m",
        "end": "\x1b[0m",
        "bold": "\x1b[1m",
        "underline": "\x1b[4m",
    }
    return "".join((colors[x] for x in args)) + f"{string}" + colors["end"]


DEFAULT_CFG_DICT = YAML.load(DEFAULT_CFG_PATH)
DEFAULT_CFG_KEYS = DEFAULT_CFG_DICT.keys()
DEFAULT_CFG = IterableSimpleNamespace(**DEFAULT_CFG_DICT)
