# Working on VRAMFlow

Start with the [checklist](docs/checklist.md) and [design notes](docs/decisions.md). Stick to the current milestone.

## Visual identity

Use the portfolio's [VRAMFlow artwork][landscape] as the reference for the website, demo and interface. Keep the [three-path mark][mark] in its original proportions with flat ends.

- Use [Scoth Brace Regular](https://www.myfonts.com/collections/scoth-brace-font-heinzel-std) for the VRAMFlow name and headings, replacing the lettering in the portfolio mockups. Check that the intended use is covered before embedding the font.
- Pair lime `#D1FC52` with ink `#151821`, warm off-white type and generous margins.
- Crop the large curves at the edges as in the [lime][lime] and [slate][slate] posters. Keep decorative curves outside charts so every plotted line represents data.
- Use short transitions to show changes in memory placement. Compare desktop and mobile views with the [landscape][landscape] and [portrait][portrait] artwork before shipping.

[mark]: https://github.com/cnehm006/portfolio/blob/bb4bbcb85032e248c557cc52e564a24c35721adb/projects/vramflow.webp
[landscape]: https://github.com/cnehm006/portfolio/blob/bb4bbcb85032e248c557cc52e564a24c35721adb/projects/vramflow/soon.webp
[portrait]: https://github.com/cnehm006/portfolio/blob/bb4bbcb85032e248c557cc52e564a24c35721adb/projects/vramflow/poster3.webp
[lime]: https://github.com/cnehm006/portfolio/blob/bb4bbcb85032e248c557cc52e564a24c35721adb/projects/vramflow/poster.webp
[slate]: https://github.com/cnehm006/portfolio/blob/bb4bbcb85032e248c557cc52e564a24c35721adb/projects/vramflow/poster2.webp

## Commits and pushes

Keep each commit small enough to review on its own. A fix belongs with the test that catches the bug. Give unrelated work its own commit.

Use a short subject that names the change, like `Reject duplicate transfer samples`. Put the reason in the body when the diff doesn't explain it. Use the same plain language in pull requests and docs.

Review the staged diff, run the relevant checks, then push the change while it's still fresh. Don't hold finished work for a milestone batch. If a check fails, fix it or flag what's blocked.

## Review and experiments

- Split independent research, implementation and review tasks across separate files or worktrees. The lead owns the design, integration and interpretation of results.
- Have the reviewer work out the expected behavior from the spec and look for a counterexample before reading the author's conclusions. Settle disagreements with a test or document the remaining uncertainty.
- Run one GPU experiment at a time. Save the commit, command, raw samples, GPU, driver, power conditions, units and failures. Identify estimates, skipped tests and missing measurements.
- Keep downloaded dependencies and model weights out of Git. Check logs for prompts, private paths, credentials and machine identifiers before publishing.
- Leave a short handoff with the change, supporting evidence, open questions and next step. Link the relevant issue or PR when available.
- At each milestone, review the benchmark or reference comparison with the maintainer and ask them to explain the result before moving on.
