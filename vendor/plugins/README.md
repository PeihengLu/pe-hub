# Shipped plugin models

All shipped vendor models live here, one directory per model (`deepprime`, `oped`, `pridict2`, `optiprime`, `pe_uncert`). Each bundle adapts an untouched upstream repository under `vendor/models/<name>/` (or bundles its own source) via `manifest.yaml`, `convert.py`, `adapter.py`, and `wrapper.py`. `plugins/` is only the local upload workspace.

Move an active local plugin here with **Make vendor** on Add Model, or:

```bash
peen plugins promote <name>
```

Commit the resulting `vendor/plugins/<name>/` directory in a pull request.
