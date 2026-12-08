# Shipped plugin models

All shipped vendor models live here, one directory per model (`deepprime`, `oped`, `pridict2`, `optiprime`, `pe_uncert`). Each bundle adapts an untouched upstream repository under `vendor/models/<name>/` (or bundles its own source) via `manifest.yaml`, `convert.py`, `adapter.py`, and `wrapper.py`. `plugins/` is only the local upload workspace.

Move an active local plugin here with **Make vendor** on Add Model, or:

```bash
peen plugins promote <name>
```

That writes `vendor/plugins/<name>/` and a zip at `vendor/plugins/_packages/<name>-vendor-plugin.zip`. Unzip the archive at the repository root, or attach it to the GitHub submission page the app opens. The website accepts the zip, so the `gh` command is not required. In a repository checkout you can also commit the directory in a pull request.
