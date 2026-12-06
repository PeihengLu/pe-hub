# Shipped plugin models

Vendor models that started as plugins live here, one directory per model. `plugins/` is only the local upload workspace. `vendor/models/` is the upstream checkout for deepprime, oped, pridict2, and optiprime, and is not where these bundles go.

Move an active local plugin here with **Make vendor** on Add Model, or:

```bash
peen plugins promote <name>
```

Commit the resulting `vendor/plugins/<name>/` directory in a pull request.
