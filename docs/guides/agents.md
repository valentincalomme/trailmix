# Work with coding agents

An agent such as Claude Code, Codex or Cursor can set up your training with trailmix, but it may not know the package. So the package comes with instructions: how to describe a run, what to leave out of the loader, and when to ask you first.

## Give them to your agent

They are an [Agent Skill](https://agentskills.io) inside the installed package, where [Library Skills](https://library-skills.io) looks. Run this in your project, with trailmix installed:

```sh
uvx library-skills
```

It makes links to the skills of all packages that your project uses. They always describe the version that you have, also after an update.

You can also copy the text below to `.agents/skills/trailmix/SKILL.md`, or for Claude Code to `.claude/skills/trailmix/SKILL.md`. Copy it again after an update.

## What the agent is told

This is the whole text. The tests run its examples:

````markdown title="SKILL.md"
--8<-- "src/trailmix/.agents/skills/trailmix/SKILL.md"
````

An agent can overlook instructions. To check its work, compare a few batches of your loader with `run.batch`. They have to be the same.
