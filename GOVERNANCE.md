# Governance

Oxfuse has one maintainer today, [@pzverkov](https://github.com/pzverkov), who owns design, releases and merges. This page says how decisions get made, how that changes with more people and what happens if the maintainer stops.

## How a change lands

Every change is a pull request with one commit that passes `just ci` and the full CI gate. The maintainer reviews and merges. A new operator, a numeric contract change or a public claim needs its row in `docs/contract.json` or `docs/claims.md` in the same pull request, so the evidence travels with the change. The decisions of record are the pull request, the [changelog](CHANGELOG.md) and the pages under `docs/`.

## Compatibility

`Op` is exhaustive on purpose, so a new operator is a minor release. A breaking change to a public type waits for a minor release and `cargo semver-checks` runs on every release branch. Security fixes go into the latest release and `main` ([SECURITY.md](SECURITY.md)).

## Review

The ruleset requires a pull request, the `required` CI job and code owner review ([CODEOWNERS](.github/CODEOWNERS)). With one maintainer, an admin merge records no approving review. A second reviewer would end that. The project wants one.

## Adding maintainers

A contributor who lands several non-trivial changes and reviews others' work gets an invitation to review, then to merge, then to release. Write access and the crates.io team follow the same path. Contributions come under the Developer Certificate of Origin ([CONTRIBUTING.md](CONTRIBUTING.md)).

## If the maintainer stops

The code is Apache-2.0, so anyone may fork it. The repository belongs to the `sara-star-quant` organization. The maintainer and the `github:sara-star-quant:oxfuse` team both own the five crates on crates.io (`oxfuse`, `oxfuse-core`, `oxfuse-runtime`, `oxfuse-onnx`, `oxfuse-wgpu`), so a member of that team can publish. Every release carries signed binaries, checksums and an evidence archive that others can check without the maintainer.

## Conduct and security

[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) covers behavior. [SECURITY.md](SECURITY.md) covers vulnerabilities and has the private channel.
