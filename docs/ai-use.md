# How AI tools are used here

AI tools write most of the code in this repository, under one maintainer's direction and review. Commits carry no AI trailer, so this page is the record.

## History

The first code was mostly hand-written, about 60 percent. The AI share grew from there. It now covers most of the code, tests, scripts and documentation drafts.

## Tools

- **Claude Code** (Anthropic) writes and edits code, tests, scripts and documentation. It runs in agent loops with project skills and hooks.
- **presence** ([sara-star-quant/presence](https://github.com/sara-star-quant/presence), public, same organization) keeps notes between sessions and checks that a success claim comes with test evidence.
- AI tools also review changes and suggest edge cases for tests. The maintainer decides what lands and merges every change.

## What checks the code

The same gate applies whoever wrote a change. Each claim has a test and a row in [claims.md](claims.md).

- Tests come first and fail first ([CONTRIBUTING.md](../CONTRIBUTING.md)).
- Mutation testing ([mutation-testing.md](mutation-testing.md)) and fuzzing ([audit.md](audit.md)).
- Comparisons with NumPy float64 and onnxruntime, which no AI tool controls.
- Kani proofs, CodeQL, `cargo deny` and a weekly licence scan.
- Each function in the math and kernel files names the source it follows ([provenance.md](provenance.md)).

## Limits

- The maintainer is the only reviewer. [analysis.md](analysis.md) has no independent numerical review yet.
- The snippet scan for copied code did not run for the last three releases, because the scanning service reports a suspension ([licensing.md](licensing.md)).
- The law on copyright in machine-written code has not settled. [licensing.md](licensing.md) records what we read. No lawyer has reviewed it.
- A passing test shows what it covers and nothing else.

## Contributors

Say in the pull request when AI wrote a substantial part of your change. You still sign off under the Developer Certificate of Origin, which means you have the right to submit it.
