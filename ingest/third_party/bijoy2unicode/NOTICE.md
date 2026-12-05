Vendored from PyPI `bijoy2unicode` 0.1.1 (MIT License, Rajib Biswas, http://github.com/mad-fox/bijoy2unicode).
Source reviewed 2026-11-07: pure string mapping; no I/O, network, or dynamic code execution.
One patch: util.mbCharAt returns "" out of range (JavaScript charAt semantics) instead of raising / wrapping.
