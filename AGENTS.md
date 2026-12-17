# Working on Ian McKellen

- Read README.md and docs/film.md. The portrait can be built independently. Keep scene revisions pinned in tools/sets.py and update the corresponding credits if they change.
- Work from the repository root. Generated .blend files, render caches, raw references, local paths, secrets and external checkouts do not belong in Git.
- The film uses 1-based inclusive shots at 30 fps. Subtitle endpoints are 0-based and exclusive. Preserve 1,600 stereo sample frames per picture at 48 kHz.
- Check changed inputs with run.py check. Test an affected shot or portrait before starting a full render. Review both sound and picture if editing a cut.
- Keep attribution in THIRD_PARTY.md and respect the noncommercial terms in LICENSE.
