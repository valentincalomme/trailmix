# Security

## Report a vulnerability

Please don't open an issue for it, because everyone can read those. [Report it privately](https://github.com/valentincalomme/trailmix/security/advisories/new) instead. You need a GitHub account, and only you and the maintainers can see what you send.

Describe what someone could do with it, how to repeat it, and which version of trailmix you use.

## Which versions get fixes

Only the newest one. Fixes come in a new version.

## What counts

trailmix reads saved states, which may come from someone else. Loading a state should never run code or read other files.

The order of the items is not a secret, and the seed is not a key. trailmix makes an order that looks random, but it is not encryption. So it isn't a vulnerability that someone can predict the order or find the seed.
