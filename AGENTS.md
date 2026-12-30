# Working on VRAMFlow

Read `docs/checklist.md` and `docs/decisions.md` before starting. Work on the current milestone. Keep the lead responsible for the design, integration, and interpreting results.

- Assign separate tasks for research, implementation, and verification when they can run independently. Give each writer a distinct set of files or a separate Git worktree.
- Ask the reviewer to derive expected behavior from the specification and find a failing case before reading the author's conclusions. Record disagreements and resolve them with tests or a documented limitation.
- Run one GPU experiment at a time. Record the commit, command, raw samples, GPU, driver, power conditions, units, and failures. Label estimates, skipped tests, and unavailable metrics explicitly.
- Keep dependencies and model weights out of Git. Never post prompts, private paths, credentials, machine identifiers, or raw unreviewed logs in this public repository.
- Document decisions and handoffs in the repo. Use issue or PR links when available. Each handoff should identify the exact work, evidence, open questions, and next action.
- Explain each milestone to the maintainer. Ask for a short explanation back before moving on. Benchmarks and reference comparisons determine whether the implementation works.
