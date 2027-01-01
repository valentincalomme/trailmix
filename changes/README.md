# Changes for the next release

Each file here is one line of the next changelog. If people who use trailmix will notice your change, add a file in the same pull request:

```bash
just change added 12
```

Or write `12.added.md` by hand, which needs no tools. It holds one line of at most 250 characters, which ends with a period. An added change starts with "Add", a fixed or security one with "Fix", and so on. `just lint` checks this.

12 is the number of the pull request. The other word is `added`, `changed`, `deprecated`, `removed`, `fixed` or `security`. If you don't know the number yet, leave it out of the command, or start the name of the file with a plus and any word, such as `+numpy.added.md`.

Say what changed for the people who use trailmix, not what you did in the code. `just changes` shows what the changelog will look like.

`just release` moves all of it into `CHANGELOG.md` and removes the files.
