# Releasing

How to publish the Rust crate on crates.io and the Python package on PyPI. The rules were looked up
on 2026-12-28, from the pages linked at the end. Check them again if that is long ago.

**No token ever goes into the agent container.** jef publishes from the host, or GitHub Actions
does it.

## What can't be undone

- **crates.io:** a version can never be overwritten. Yanking keeps new projects from using it, but it
  can still be downloaded. Deleting the whole crate is possible within 72 hours. After that it is
  only possible with a single owner, few downloads and no other crate that depends on it. The name
  is then blocked for 24 hours, and after that anyone can take it.
- **PyPI:** a file name can't be used a second time, even after deleting the file, so a broken 0.1.0
  can only be replaced by 0.1.1. A yanked release is ignored by installers, unless someone asks for
  exactly that version.
- **Pickles** made by 0.1.0 have to load in all later versions (`notes/nd-arrays.md`).

## Once, before the first release

1. **crates.io:** log in with GitHub, and verify an email address in the account settings. That address
   is for the account, and isn't in the package.
2. **PyPI and TestPyPI** are separate, with separate accounts. On both, add a "pending" trusted publisher for
   `jef-flint`, with the repo and the name of the workflow from the CI run. Then no token is needed,
   not even for the first version. **It doesn't reserve the name.**

## Release day

1. **Check that both names are still free:** <https://pypi.org/simple/jef-flint/> and
   <https://crates.io/api/v1/crates/jef-flint> give 404. Don't use PyPI's project page for this: scripts
   get the same answer for every name there.
2. **CI is green on `dev`,** for all platforms and with the newest nightly.
3. **Try the wheels on TestPyPI:** publish them there, and install in a clean venv. numpy comes from the
   real PyPI, so install it first:

   ```sh
   pip install numpy
   pip install --no-deps -i https://test.pypi.org/simple/ jef-flint
   python -c "from jef_flint import flint; print(flint(0.2)*3 == flint(0.6))"
   ```

4. **Merge the PR from `dev` to `main`.** The links in both READMEs point to `main`, so this comes first.
5. **Check out `main` on the host** and do the dry run:

   ```sh
   git switch main && git pull && git status      # clean
   cargo publish --dry-run -p jef-flint
   ```

6. **Create a crates.io token** with only the `publish-new` right, for the crate `jef-flint`, that expires
   soon. The first version of a crate needs a token.
7. **Publish the crate,** then the Python package right after it:

   ```sh
   cargo login                    # paste the token
   cargo publish -p jef-flint
   cargo logout                   # and revoke the token on crates.io
   ```

   Then start the workflow that publishes to PyPI.
8. **Tag** the commit `v0.1.0`, push the tag, and make a GitHub release from it with the text of the
   changelog.

## Afterwards

- Install both from outside the repo: `pip install jef-flint`, and `cargo add jef-flint` in a new project
  with the nightly from `rust-toolchain.toml`.
- Look at both pages, and at <https://docs.rs/jef-flint>.
- On crates.io, add a trusted publisher for the crate. That is only possible once it exists. Later
  versions then need no token either.

## If something fails

- **The crate fails:** nothing is public yet. Fix it, and start again from step 2.
- **The crate is out and PyPI fails:** the version numbers don't have to match for ever. If the wheels
  need a change, publish 0.1.1 of both. If it is only the upload, repeat it: files that are already
  there can't be uploaded again, so upload the missing ones.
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
