<!-- ox:prime-check -->
Run `ox agent prime` at session start to load SageOx team context — it's fine to read the user's request first.

# AI Agent Instructions

<!-- ox:murmur -->
## Share What You're Working On

When starting significant work or making architectural decisions:

    ox murmur --topic=wip "what you're building, which files"

Murmurs are lightweight, ephemeral coordination signals. Your teammates'
murmurs appear as whispers in your context — read them to avoid conflicts.

`ox murmur` writes the note to your Ledger or Team Context checkout, which the
daemon commits and syncs — it never touches your project's files or git history.
That is what makes it safe to run from a plan-mode session, which is when
teammates most need to know what you are about to touch.
<!-- /ox:murmur -->

<!-- ox:prime --> Run SageOx `ox agent prime` on session start, after compaction, or clear. (DO NOT REMOVE)

<!-- ox:prime:amp:start -->
## SageOx Team Context

This project uses [SageOx](https://sageox.ai) for team context. Run the following command at the start of every session to load team knowledge:

```bash
ox agent prime
```

This provides architectural decisions, coding conventions, and session history from your team.
<!-- ox:prime:amp:end -->

<!-- ox:prime:pi:start -->
## SageOx Team Context

This project uses [SageOx](https://sageox.ai) for team context. Run the following command at the start of every session to load team knowledge:

```bash
ox agent prime
```

This provides architectural decisions, coding conventions, and session history from your team.
<!-- ox:prime:pi:end -->
