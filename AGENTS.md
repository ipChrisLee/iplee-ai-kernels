# AGENTS


## kernel code style

- Keep backend implementations separate from the uniform public API.
- Prefer functional APIs and explicit backend selection over module wrappers.
- Use `out=None` to allocate an output and write into a supplied `out` tensor
  when one is provided.
- Put backend-independent dispatch, validation, and testing in the operation's
  main API file.
- Keep each backend implementation self-contained in its own subfile.
- Use snake_case for files and functions; use `Backend` string enum values for
  backend selection.

## kernel organization

Each kernel operation should live under its category directory, with a
dedicated operation directory when it has multiple implementations. The
operation directory should contain:

- one backend implementation file per backend;
- one common API file that dispatches through `Backend`;
- one `__init__.py` exporting only the common public API;
- tester and benchmark helpers alongside the common API.

For example, a `{kernel}` operation follows this convention under
`iplee_ai_kernels/<category>/{kernel}/`:

- `{kernel}_torch.py`: Torch reference implementation,
  `{kernel}_torch`.
- `{kernel}_tilelang.py`: TileLang implementation,
  `{kernel}_tilelang` and `_{kernel}_tilelang`.
- `{kernel}_triton.py`: Triton implementation,
  `{kernel}_triton` and `_{kernel}_triton_kernel`.
- `{kernel}.py`: uniform `{kernel}` dispatcher and `{Kernel}Tester`.
- `__init__.py`: exports only the uniform `{kernel}` function.

Backends are defined centrally by the string enum `Backend` in `backend.py`:
`TORCH`, `TILELANG`, and `TRITON`. The global default is controlled by
`GLOBAL_BACKEND`; use `get_default_backend()` to read it. The uniform API uses
`backend=None` and resolves that value at call time.

The uniform signature is:

```python
{kernel}(x, weight, eps=1e-5, out=None, backend=None)
```

`{Kernel}Tester` requires a backend in its constructor and provides
`benchmark_{kernel}` and `check_{kernel}` for performance and correctness
validation.
