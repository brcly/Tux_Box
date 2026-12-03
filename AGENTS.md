# Instructions for AI coding agents

TuxBox is a compatibility layer that runs Xbox Series X|S games on Linux and Windows. Read [CONTRIBUTING](CONTRIBUTING.md) before changing anything; its rules apply to you. The [source map](README.md#find-the-implementation) lists the main entry points.

## Ask the person first

- Commit, push, open or merge a pull request, or post a comment only when they ask.
- Ask before deleting files, changing their system settings, or replacing a Wine prefix, cache or save.
- A game launch can take many minutes and take over the screen. Say so before starting one.

## Safety and privacy

- Launch guests with an offline requirement only through `tuxbox.py run` so the launcher can enforce network isolation.
- Never commit retail game files, dumps, captures, shader bytecode from a title, logs or Wine prefixes.
- Keep usernames, home paths and other personal details out of commits, issues, comments and evidence.
- Don't copy code from projects under licences that don't fit [Apache 2.0](LICENSE), such as the GPL. Reimplement an idea from your own understanding and credit it.

## Finding a bug

- Find the cause before changing code. Don't skip, hide or work around a fault unless the person agrees.
- Say what you measured and what you are guessing. A theory is not a finding until a test could have disproved it and didn't.
- Compare against a build that worked, under the same conditions: same caches, settings and input. Check the host too (audio, drivers, disk, memory).
- Keep temporary tracing out of the commit that fixes the bug.

## Writing code

- Reproduce the behaviour in a test or a [Lanes self-test](examples/lanes/README.md#self-test) first. The test should fail without your change.
- Choose paths by what the driver can do, not by GPU vendor.
- A patch to a title's own code applies only when the bytes match the exact build, and the comment explains the fault it fixes.
- Rust files stay under 1,200 lines, and tests go in the crate's `src/tests/`.
- Match the code around you. Don't reformat or refactor what your change doesn't need.
- For Rust, follow the [rust-skills](https://github.com/leonardomso/rust-skills) rules (MIT). Install them with `npx skills add leonardomso/rust-skills`, or clone the repository into your agent's skills folder as its README describes; the maintainers' agents use the same set. Where a rule conflicts with this file, this file wins: match the code around you, keep the 1,200-line limit, and don't refactor code your change doesn't need.

## Checking your work

```sh
python tuxbox.py check --no-gpu   # while you work
python tuxbox.py check            # the full check, on a real GPU
```

- Before a pull request, run the [checks relevant to the change](CONTRIBUTING.md#test-what-your-change-touches). Run the full check when you can't tell what it affects.
- Report failures as they are, with the output. Never describe a skipped or failed check as passing.
- Shared code needs a run on an AMD card and an NVIDIA card. Say which one is still missing.
- Compiling is not proof that translated shaders are correct. Compare their output with a reference on the GPU.
- Generate local reports from `evidence/` with `tuxbox.py status`. Only write evidence for checks that ran.
