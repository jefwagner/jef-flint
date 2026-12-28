# Releasing

How to publish the Rust crate on crates.io and the Python package on PyPI. The rules were looked up
on 2026-12-28, from the pages linked at the end. Check them again if that is long ago.

**No token ever goes into the agent container.** The Python package is published by `release.yml` on GitHub,
without a token. The crate's first version needs one, so jef publishes it from the host.

- **`release.yml` started by hand on `main`** publishes to TestPyPI, with a version like `0.1.0.dev5`. The number is
  that of the run, so it can be repeated.
- **A tag `v*` on a commit of `main`** publishes to PyPI. The tag has to match the version in `Cargo.toml`, and jef has
  to approve the upload on GitHub.

Both build and test everything first, and upload only if all of it passes.

## What can't be undone

- **crates.io:** a version can never be overwritten. Yanking keeps new projects from using it, but it
  can still be downloaded. Deleting the whole crate is possible within 72 hours. After that it is
  only possible with a single owner, few downloads and no other crate that depends on it. The name
  is then blocked for 24 hours, and after that anyone can take it.
- **PyPI:** a file name can't be used a second time, even after deleting the file, so a broken 0.1.0
  can only be replaced by 0.1.1. A yanked release is ignored by installers, unless someone asks for
  exactly that version.
- **Pickles** made by 0.1.0 have to load in all later versions (`notes/nd-arrays.md`).

## Set up once

Done by jef on 2026-12-28:

- **Environments on GitHub:** `testpypi`, only for the branch `main`; and `pypi`, only for tags `v*`, with jef as required
  reviewer. That approval matters: the token in the agent container can push tags. "Prevent self-review"
  has to be off, because jef pushes the tag and also approves it.
- **"Pending" trusted publishers** on TestPyPI and PyPI, for the project `jef-flint`: owner `jefwagner`, repository
  `jef-flint`, workflow `release.yml`, and the environment `testpypi` or `pypi`. **They don't reserve the name.**

Still to do: **GitHub Pages,** for the documentation site:

1. In the repo's Settings → Pages, choose "GitHub Actions" as the source.
2. In Settings → Environments → `github-pages`, add the branch `main` under "Deployment branches and tags". GitHub creates
   this environment by itself, normally for the default branch only. That is `dev` here, and the site is published from
   `main`. If the environment isn't there yet, create it with that name.

And **crates.io.** Log in with GitHub, and verify an email address in the account settings. That address is for
the account, and isn't in the package.

## Release day

1. **Check that both names are still free:** <https://pypi.org/simple/jef-flint/> and
   <https://crates.io/api/v1/crates/jef-flint> give 404. Don't use PyPI's project page for this: scripts
   get the same answer for every name there.
2. **CI is green on `dev`,** for all platforms and with the newest nightly.
3. **Merge the PR from `dev` to `main`.** The links in both READMEs point to `main`, and both ways of
   publishing need the commit there. This also publishes the documentation site. Look at
   <https://jefwagner.github.io/jef-flint/> once the workflow "Docs" is done: both the README and PyPI's sidebar link to it.
4. **Try it on TestPyPI:** on GitHub, Actions → Release → Run workflow, with the branch `main`. Then install that version in
   a clean venv. numpy comes from the real PyPI, so install it first:

   ```sh
   pip install numpy
   pip install --no-deps -i https://test.pypi.org/simple/ jef-flint==0.1.0.dev5    # the number of the run
   python -c "from jef_flint import flint; print(flint(0.2)*3 == flint(0.6))"
   ```

   Look at <https://test.pypi.org/project/jef-flint/> too.
5. **Check out `main` on the host** and do the dry run:

   ```sh
   git switch main && git pull && git status      # clean
   cargo publish --dry-run -p jef-flint
   ```

6. **Create a crates.io token** with only the `publish-new` right, for the crate `jef-flint`, that expires
   soon. The first version of a crate needs a token.
7. **Publish the crate:**

   ```sh
   cargo login                    # paste the token
   cargo publish -p jef-flint
   cargo logout                   # and revoke the token on crates.io
   ```

8. **Push the tag** right after it, from the same commit:

   ```sh
   git tag -a v0.1.0 -m "jef-flint 0.1.0"
   git push origin v0.1.0
   ```

9. **Approve the upload** when the builds are done: the run waits at "Upload to PyPI", under Review deployments.
10. **Make a GitHub release** from the tag, with the text of the changelog.

## Afterwards

- Install both from outside the repo: `pip install jef-flint`, and `cargo add jef-flint` in a new project
  with the nightly from `rust-toolchain.toml`.
- Look at both pages, and at <https://docs.rs/jef-flint>.
- On crates.io, add a trusted publisher for the crate. That is only possible once it exists. Later
  versions then need no token either.

## If something fails

- **The trial on TestPyPI fails:** nothing is public yet. Fix it on `dev`, merge that into `main`, and start a new run.
- **The crate fails:** still nothing is public. Fix it, and start again from step 2.
- **The crate is out, and the release run fails before the upload:** if it was only GitHub, choose "Re-run failed jobs". If
  the tag is wrong or on the wrong commit, delete it and push the right one, as long as nothing is on PyPI. If the
  code needs a change, publish 0.1.1 of both.
- **The upload stops halfway:** choose "Re-run failed jobs". That uploads the same files again, and PyPI accepts a file that it
  already has if it is identical. Don't run all jobs again: newly built files can differ, and are refused.
- **A published version is broken:** publish a new one first, and then yank the broken one.

## docs.rs

It builds the documentation with its own nightly, which was from 2026-12-27 when this was written. Ours
is `nightly-2026-06-26`, and docs.rs has no setting for that. So if a newer nightly can't compile the
crate, its page has no documentation. That is one reason why CI builds with the newest nightly.

## Sources

- [Publishing on crates.io](https://doc.rust-lang.org/cargo/reference/publishing.html),
  [its policies](https://crates.io/policies),
  [the rights of tokens](https://rust-lang.github.io/rfcs/2947-crates-io-token-scopes.html) and
  [trusted publishing](https://crates.io/docs/trusted-publishing)
- [PyPI's pending publishers](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/),
  [yanking](https://docs.pypi.org/project-management/yanking/) and
  [TestPyPI](https://packaging.python.org/en/latest/guides/using-testpypi/). That file names can't be used
  again is from
  [PyPI's source code](https://github.com/pypi/warehouse/blob/main/warehouse/forklift/legacy.py).
- [docs.rs builds](https://docs.rs/about/builds)
