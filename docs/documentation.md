# Working on the docs

The documentation site uses [Zensical](https://zensical.org/docs/). Pages live in
`docs/` as Markdown, and `zensical.toml` defines their navigation and appearance.
The documentation build is independent of CMake and needs no C++ compiler or CUDA.

Edit documentation in the
[intellect compiler repository](https://github.com/KrispWaffle/intellect).
The `main` branch is the source of truth. Its documentation is automatically
mirrored into [intellect-docs](https://github.com/KrispWaffle/intellect-docs),
which Vercel builds and hosts.

Preview and documentation-build commands below work from either repository's
root. Compiler build, test, and benchmark commands elsewhere in the documentation
run from the intellect compiler repository.

## Preview locally

Use Python **3.11 or newer**. From the repository root, create an isolated
environment and install the pinned documentation dependency.

On Windows, in PowerShell:

```powershell
python -m venv build/docs-venv
build/docs-venv/Scripts/python -m pip install -r requirements-docs.txt
build/docs-venv/Scripts/python -m zensical serve
```

On Linux or macOS:

```sh
python3 -m venv build/docs-venv
build/docs-venv/bin/python -m pip install -r requirements-docs.txt
build/docs-venv/bin/python -m zensical serve
```

Open [localhost:8000](http://127.0.0.1:8000/). The preview reloads as you edit;
press Ctrl+C to stop it. If another program uses port 8000, pass
`--dev-addr 127.0.0.1:8001` to `serve`.

## Build and check

Use Python from the environment above:

```powershell
# Windows
build/docs-venv/Scripts/python -m zensical build --clean --strict
```

```sh
# Linux / macOS
build/docs-venv/bin/python -m zensical build --clean --strict
```

The static site is written to `build/docs/`. Strict mode fails on broken
internal links and anchors; `--clean` avoids stale cached output. Serve the
output over HTTP to check it, for example with
`python -m http.server 8000 --bind 127.0.0.1 --directory build/docs`.

## Edit a page

- Edit the Markdown page in the compiler repository. The site's **Edit this
  page** link goes there. Changes made to mirrored files in `intellect-docs`
  will be overwritten by the next sync.
- Add new pages to `nav` in `zensical.toml` and link them from an appropriate
  guide or the [overview](index.md).
- Use relative `.md` links between documentation pages, such as
  `[Execution](api.md#execution)`. Keep headings stable when other pages link to
  them.
- Link to source code or benchmark files with a full GitHub URL, such as
  `https://github.com/KrispWaffle/intellect/blob/main/examples/basics/simple.cpp`.
  Paths outside `docs/` are not copied into the site.
- Give fenced code blocks a language (`cpp`, `cmake`, `sh`, or `powershell`) for
  syntax highlighting and a copy button.
- Draw diagrams in ` ```mermaid ` fences; they render both in the site and on
  GitHub. Add one only when it explains a flow better than prose.
- Run the strict build before submitting changes, then check navigation, search,
  tables, and code blocks in the preview. Documentation-only changes do not need
  a C++ build or the compiler test suite.

Update `requirements-docs.txt` deliberately when upgrading Zensical, and rebuild
with `--clean --strict` after installing the new version.

## Automatic synchronization

The **Sync documentation** workflow in the compiler repository runs when a push
to `main` changes `docs/`, `zensical.toml`, `requirements-docs.txt`, or the workflow
itself. It checks out current `main` and runs a clean, strict Zensical build.
A build or link error stops publication.

After validation, it mirrors `docs/` (including additions and deletions),
`zensical.toml`, and `requirements-docs.txt` into `intellect-docs/main`. The target
repository's `README.md`, `.gitignore`, and `vercel.json` remain independently
maintained there. An unchanged mirror creates no commit. Each sync commit records
the source revision and preserves its author; the committer is GitHub Actions.
Vercel deploys the resulting push through its existing Git integration.

Choose **Actions > Sync documentation > Run workflow** on `main` to retry a
failed sync or publish after repairing the target repository. Runs are serialized
and always read current `main`. The workflow uses normal pushes, so a concurrent
target edit can cause a rejected push; rerun after resolving any conflicting edit.

Cross-repository access uses a dedicated writable deploy key on `intellect-docs`.
Its private half is the compiler repository's Actions secret
`DOCS_SYNC_SSH_KEY`. The key is scoped to the docs repository; no personal token
is required. If the key is revoked, replace the target deploy key and source
secret together, then rerun the workflow.

## Deploy on Vercel

1. In Vercel, choose **Add New > Project** and import
   **KrispWaffle/intellect-docs**. If it is not listed, grant the Vercel GitHub
   integration access to this repository.
2. Keep the root directory at the repository root and the framework preset at
   **Other**. `vercel.json` supplies the install command, strict build command,
   and `build/docs` output directory. No environment variables are required.
3. Click **Deploy**, then open the deployment URL when the build succeeds.

The install command uses Python 3.12 from Vercel's build image to create an
isolated environment and install `requirements-docs.txt`. The build runs
`python -m zensical build --clean --strict`; only the generated static site is
served. Later pushes to the connected branch trigger new deployments. If a build
fails on an internal link or anchor, fix the Markdown and verify the strict
build locally before pushing again.

The production URL is configured as `site_url` in the compiler repository's
`zensical.toml`. Update it there if you change domains; the next sync carries
the change to Vercel.

See [Vercel's project import guide](https://vercel.com/docs/getting-started-with-vercel/import)
for connecting the repository and configuring a deployment.
